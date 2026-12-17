import time
import numpy as np
import torch
from tqdm import tqdm
from timm.utils import AverageMeter

from openstl.models import PredFormer_Model
from openstl.utils import reduce_tensor
from openstl.utils.lube_loss import LUBELoss
from .base_method import Base_method


class PredFormer(Base_method):
    def __init__(self, args, device, steps_per_epoch):
        Base_method.__init__(self, args, device, steps_per_epoch)
        self.model = self._build_model(self.config)
        self.model_optim, self.scheduler, self.by_epoch = self._init_optimizer(steps_per_epoch)
        self.criterion = LUBELoss(
            delta=getattr(args, 'lube_delta', 0.1),
            gamma=getattr(args, 'lube_gamma', 0.3),
            beta=getattr(args, 'lube_beta', 100.0),
        ).to(self.device)
        self.alpha = getattr(args, 'lube_delta', 0.1)

    def _build_model(self, args):
        return PredFormer_Model(**args).to(self.device)

    def _predict(self, batch_x, batch_y=None, cond=None, **kwargs):
        if self.args.aft_seq_length == self.args.pre_seq_length:
            pred_y = self.model(batch_x, cond=cond)
        elif self.args.aft_seq_length < self.args.pre_seq_length:
            pred_y = self.model(batch_x, cond=cond)
            if pred_y.shape[1] > self.args.aft_seq_length:
                pred_y = pred_y[:, -self.args.aft_seq_length:]
        else:
            pred_y = []
            d = self.args.aft_seq_length // self.args.pre_seq_length
            m = self.args.aft_seq_length % self.args.pre_seq_length
            cur_seq = batch_x.clone()
            cur_cond = cond.clone() if cond is not None else None
            for _ in range(d):
                cur_pred = self.model(cur_seq, cond=cur_cond)
                pred_y.append(cur_pred)
                cur_seq = cur_pred[:, -self.args.pre_seq_length:]
                if cur_cond is not None:
                    cur_cond = cur_cond[:, -cur_seq.size(1):]
            if m != 0:
                cur_pred = self.model(cur_seq, cond=cur_cond)
                pred_y.append(cur_pred[:, -m:])
            pred_y = torch.cat(pred_y, dim=1)
        return pred_y

    def _denorm(self, tensor, mean, std):
        if mean is None or std is None:
            return tensor
        mean_t = torch.as_tensor(mean, device=tensor.device, dtype=tensor.dtype)
        std_t = torch.as_tensor(std, device=tensor.device, dtype=tensor.dtype)
        return tensor * std_t + mean_t

    def _as_torch(self, value):
        if isinstance(value, torch.Tensor):
            return value
        return torch.as_tensor(value)

    def _interval_metrics(self, pred_y, batch_y):
        pred_y = self._as_torch(pred_y)
        batch_y = self._as_torch(batch_y)
        if pred_y.dim() != 5 or pred_y.size(2) != 2:
            return None
        lower = pred_y[:, :, 0]
        upper = pred_y[:, :, 1]
        true = batch_y.squeeze(2) if batch_y.dim() == 5 else batch_y
        inside = (true >= lower) & (true <= upper)
        picp = inside.float().mean()
        width = upper - lower
        mpiw = width.mean()
        score = picp / mpiw.clamp_min(1e-6)
        below = (true < lower).float()
        above = (true > upper).float()
        winkler = width + (2.0 / self.alpha) * (lower - true) * below + (2.0 / self.alpha) * (true - upper) * above
        return {
            'picp': picp.item(),
            'mpiw': mpiw.item(),
            'score': score.item(),
            'winkler': winkler.mean().item(),
        }

    def train_one_epoch(self, runner, train_loader, epoch, num_updates, eta=None, **kwargs):
        data_time_m = AverageMeter()
        losses_m = AverageMeter()
        self.model.train()
        if self.by_epoch:
            self.scheduler.step(epoch)
        train_pbar = tqdm(train_loader) if self.rank == 0 else train_loader
        end = time.time()
        for batch in train_pbar:
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                batch_x, batch_y, batch_cond = batch
            else:
                batch_x, batch_y = batch
                batch_cond = None
            data_time_m.update(time.time() - end)
            self.model_optim.zero_grad()
            if not self.args.use_prefetcher:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                if batch_cond is not None:
                    batch_cond = batch_cond.to(self.device)
            runner.call_hook('before_train_iter')
            with self.amp_autocast():
                pred_y = self._predict(batch_x, cond=batch_cond)
                loss = self.criterion(pred_y, batch_y)
            if not self.dist:
                losses_m.update(loss.item(), batch_x.size(0))
            if self.loss_scaler is not None:
                if torch.any(torch.isnan(loss)) or torch.any(torch.isinf(loss)):
                    raise ValueError('Inf or nan loss value. Please use fp32 training!')
                self.loss_scaler(
                    loss, self.model_optim,
                    clip_grad=self.args.clip_grad, clip_mode=self.args.clip_mode,
                    parameters=self.model.parameters())
            else:
                loss.backward()
                self.clip_grads(self.model.parameters())
                self.model_optim.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            num_updates += 1
            if self.dist:
                losses_m.update(reduce_tensor(loss), batch_x.size(0))
            if not self.by_epoch:
                self.scheduler.step()
            runner.call_hook('after_train_iter')
            runner._iter += 1
            if self.rank == 0:
                log_buffer = 'train loss: {:.4f}'.format(loss.item())
                log_buffer += ' | data time: {:.4f}'.format(data_time_m.avg)
                train_pbar.set_description(log_buffer)
            end = time.time()
        if hasattr(self.model_optim, 'sync_lookahead'):
            self.model_optim.sync_lookahead()
        return num_updates, losses_m, eta

    def _accumulate_interval(self, loader):
        buckets = {k: [] for k in ('picp', 'mpiw', 'score', 'winkler')}
        mean = loader.dataset.mean
        std = loader.dataset.std
        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    batch_x, batch_y, batch_cond = batch
                else:
                    batch_x, batch_y = batch
                    batch_cond = None
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                if batch_cond is not None:
                    batch_cond = batch_cond.to(self.device)
                pred_y = self._predict(batch_x, batch_y, cond=batch_cond)
                pred_y = self._denorm(pred_y, mean, std)
                batch_y = self._denorm(batch_y, mean, std)
                stats = self._interval_metrics(pred_y, batch_y)
                if stats is None:
                    continue
                for key, value in stats.items():
                    buckets[key].append(value)
        out = {}
        for key, values in buckets.items():
            if values:
                out[key] = np.array([float(np.mean(values))])
        return out

    def vali_one_epoch(self, runner, vali_loader, **kwargs):
        self.model.eval()
        if self.dist and self.world_size > 1:
            results = self._dist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=False)
        else:
            results = self._nondist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=False)
        results.update(self._accumulate_interval(vali_loader))
        eval_log = ''
        for k, v in results.items():
            v_mean = v.mean()
            if k != 'loss':
                eval_str = f'{k}:{v_mean}' if len(eval_log) == 0 else f', {k}:{v_mean}'
                eval_log += eval_str
        return results, eval_log

    def test_one_epoch(self, runner, test_loader, **kwargs):
        self.model.eval()
        if self.dist and self.world_size > 1:
            results = self._dist_forward_collect(test_loader, gather_data=True)
        else:
            results = self._nondist_forward_collect(test_loader, gather_data=True)
        if 'preds' in results and 'trues' in results:
            stats = self._interval_metrics(results['preds'], results['trues'])
            if stats is not None:
                for key, value in stats.items():
                    results[key] = value
                if self.rank == 0:
                    print('PICP: {:.4f}'.format(stats['picp']))
                    print('MPIW: {:.4f}'.format(stats['mpiw']))
                    print('Score: {:.4f}'.format(stats['score']))
                    print('Winkler: {:.4f}'.format(stats['winkler']))
        return results
