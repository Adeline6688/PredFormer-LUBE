import os
import os.path as osp
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from openstl.datasets.utils import create_loader


class TECDataset(Dataset):
    def __init__(self, data_root, train_time, pre_seq_length, aft_seq_length,
                 step=1, mean=None, std=None, use_augment=False, stride=1,
                 use_aux_vars=False, aux_csv=None, aux_date_col='Date',
                 aux_kp_col='KP', aux_f107_col='F10.7', aux_dst_col='Dst', aux_imf_col='Bz',
                 target_height=75, target_width=75, frames_per_day=12,
                 aux_mean=None, aux_std=None, **kwargs):
        self.data_root = data_root
        self.train_time = train_time
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.step = step
        self.mean = mean
        self.std = std
        self.use_augment = use_augment
        self.stride = stride
        self.use_aux_vars = use_aux_vars
        self.aux_csv = aux_csv
        self.aux_date_col = aux_date_col
        self.aux_kp_col = aux_kp_col
        self.aux_f107_col = aux_f107_col
        self.aux_dst_col = aux_dst_col
        self.aux_imf_col = aux_imf_col
        self.target_height = target_height
        self.target_width = target_width
        self.frames_per_day = frames_per_day
        self.aux_mean = None if aux_mean is None else np.asarray(aux_mean, dtype=np.float32)
        self.aux_std = None if aux_std is None else np.asarray(aux_std, dtype=np.float32)
        self.lon_grid = np.arange(-165, 180.1, 5)
        self.lat_grid = np.arange(87.5, -85.1, -2.5)
        self.file_list = self._load_file_list()[::self.step]
        self.index_keys = [osp.splitext(f)[0] for f in self.file_list]
        self.data = self._load_all_data()
        if self.use_aux_vars and self.aux_csv is not None:
            self.aux = self._load_aux_series()
        else:
            self.aux = None
        self.group_indices = self._build_groups()
        self.samples = self._build_samples()

    def _load_file_list(self):
        all_files = sorted([f for f in os.listdir(self.data_root) if f.endswith('.csv')])
        filtered_files = []
        for name in all_files:
            date_part = name.split('_')[0]
            if len(date_part) == 8 and self.train_time[0] <= date_part <= self.train_time[1]:
                filtered_files.append(name)
        if not filtered_files:
            raise ValueError('no csv files in %s for %s' % (self.data_root, self.train_time))
        return filtered_files

    def _resolve_col(self, df, preferred, aliases):
        lookup = {str(c).strip().lower(): c for c in df.columns}
        for name in [preferred, *aliases]:
            key = str(name).strip().lower()
            if key in lookup:
                return lookup[key]
        raise ValueError('missing column %s, available %s' % (preferred, list(df.columns)))

    def _load_aux_series(self):
        df = pd.read_csv(self.aux_csv)
        date_col = self._resolve_col(df, self.aux_date_col, ['date', 'time', 'datetime'])
        f107_col = self._resolve_col(df, self.aux_f107_col, ['f10.7', 'f107', 'f10_7'])
        kp_col = self._resolve_col(df, self.aux_kp_col, ['kp', 'kp_index'])
        dst_col = self._resolve_col(df, self.aux_dst_col, ['dst', 'dst_index'])
        imf_col = self._resolve_col(df, self.aux_imf_col, ['bz', 'imf_bz', 'imf bz', 'bz_gsm', 'imf_bz_gsm'])
        df = df[[date_col, f107_col, kp_col, dst_col, imf_col]].copy()
        df[date_col] = df[date_col].astype(str).str.strip()
        key_to_row = {}
        for i, key in enumerate(df[date_col].tolist()):
            key_to_row[key] = i
        rows = []
        prev = np.zeros(4, dtype=np.float32)
        for key in self.index_keys:
            if key in key_to_row:
                row = df.iloc[key_to_row[key]]
                prev = np.array([
                    float(row[f107_col]),
                    float(row[kp_col]),
                    float(row[dst_col]),
                    float(row[imf_col]),
                ], dtype=np.float32)
            rows.append(prev.copy())
        aux = np.stack(rows, axis=0)
        if self.aux_mean is None or self.aux_std is None:
            self.aux_mean = aux.mean(axis=0).astype(np.float32)
            self.aux_std = aux.std(axis=0).astype(np.float32)
            self.aux_std[self.aux_std == 0] = 1.0
        return (aux - self.aux_mean) / self.aux_std

    def _load_single_file(self, file_path):
        df = pd.read_csv(file_path, index_col=0)
        df.columns = df.columns.astype(float)
        df.index = df.index.astype(float)
        df = df.loc[self.lat_grid, self.lon_grid]
        return df.values[np.newaxis, np.newaxis, :, :]

    def _pad_to_target(self, data):
        _, _, height, width = data.shape
        if height == self.target_height and width == self.target_width:
            return data
        if height > self.target_height or width > self.target_width:
            raise ValueError('grid %s is larger than target %s' % ((height, width), (self.target_height, self.target_width)))
        out = np.zeros((data.shape[0], data.shape[1], self.target_height, self.target_width), dtype=data.dtype)
        out[:, :, :height, :width] = data
        return out

    def _load_all_data(self):
        data = [self._load_single_file(os.path.join(self.data_root, name)) for name in self.file_list]
        data = np.concatenate(data, axis=0)
        data = self._pad_to_target(data)
        if self.mean is None:
            self.mean = data.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
            self.std = data.std(axis=(0, 2, 3), keepdims=True).astype(np.float32)
            self.std[self.std == 0] = 1.0
        return (data - self.mean) / self.std

    def _build_groups(self):
        if any('_UT' in key for key in self.index_keys):
            groups = {}
            order = []
            for i, key in enumerate(self.index_keys):
                ut = key.split('_UT', 1)[1] if '_UT' in key else 'all'
                if ut not in groups:
                    groups[ut] = []
                    order.append(ut)
                groups[ut].append(i)
            return [groups[ut] for ut in order]
        groups = []
        for offset in range(self.frames_per_day):
            idx = list(range(offset, len(self.index_keys), self.frames_per_day))
            if idx:
                groups.append(idx)
        return groups

    def _build_samples(self):
        samples = []
        need = self.pre_seq_length + self.aft_seq_length
        for group_id, idxs in enumerate(self.group_indices):
            limit = len(idxs) - need + 1
            for start in range(0, max(limit, 0), self.stride):
                samples.append((group_id, start))
        if not samples:
            raise ValueError('no samples for pre_seq=%d aft_seq=%d' % (self.pre_seq_length, self.aft_seq_length))
        return samples

    def _augment_seq(self, seqs, crop_scale=0.96):
        _, _, height, width = seqs.shape
        seqs = F.interpolate(seqs, scale_factor=1 / crop_scale, mode='bilinear')
        x = np.random.randint(0, seqs.shape[2] - height)
        y = np.random.randint(0, seqs.shape[3] - width)
        seqs = seqs[:, :, x:x + height, y:y + width]
        if random.randint(0, 1):
            seqs = torch.flip(seqs, dims=(3,))
        return seqs

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        group_id, start = self.samples[index]
        idxs = self.group_indices[group_id]
        sel_in = idxs[start:start + self.pre_seq_length]
        sel_out = idxs[start + self.pre_seq_length:start + self.pre_seq_length + self.aft_seq_length]
        data = torch.tensor(self.data[sel_in]).float()
        labels = torch.tensor(self.data[sel_out]).float()
        if self.use_augment:
            seqs = self._augment_seq(torch.cat([data, labels], dim=0))
            data = seqs[:self.pre_seq_length]
            labels = seqs[self.pre_seq_length:]
        if self.aux is not None:
            cond = torch.tensor(self.aux[sel_in]).float()
            return data, labels, cond
        return data, labels


def load_tec_data(batch_size, val_batch_size, data_root,
                  train_time=('20140101', '20191231'),
                  val_time=('20200101', '20201231'),
                  test_time=('20210101', '20211231'),
                  pre_seq_length=27, aft_seq_length=1,
                  step=1, num_workers=4, distributed=False,
                  use_augment=False, use_prefetcher=False, stride=1,
                  use_aux_vars=False, aux_csv=None, aux_date_col='Date',
                  aux_kp_col='KP', aux_f107_col='F10.7', aux_dst_col='Dst', aux_imf_col='Bz',
                  target_height=75, target_width=75, frames_per_day=12, **kwargs):
    aux_args = dict(
        use_aux_vars=use_aux_vars,
        aux_csv=aux_csv,
        aux_date_col=aux_date_col,
        aux_kp_col=aux_kp_col,
        aux_f107_col=aux_f107_col,
        aux_dst_col=aux_dst_col,
        aux_imf_col=aux_imf_col,
        target_height=target_height,
        target_width=target_width,
        frames_per_day=frames_per_day,
    )
    train_set = TECDataset(
        data_root, train_time, pre_seq_length, aft_seq_length, step,
        use_augment=use_augment, stride=stride, **aux_args
    )
    val_set = TECDataset(
        data_root, val_time, pre_seq_length, aft_seq_length, step,
        mean=train_set.mean, std=train_set.std, stride=stride,
        aux_mean=train_set.aux_mean, aux_std=train_set.aux_std, **aux_args
    )
    test_set = TECDataset(
        data_root, test_time, pre_seq_length, aft_seq_length, step,
        mean=train_set.mean, std=train_set.std, stride=stride,
        aux_mean=train_set.aux_mean, aux_std=train_set.aux_std, **aux_args
    )
    dataloader_train = create_loader(
        train_set, batch_size=batch_size, shuffle=True, is_training=True,
        pin_memory=True, drop_last=True, num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_vali = create_loader(
        val_set, batch_size=val_batch_size, shuffle=False, is_training=False,
        pin_memory=True, drop_last=False, num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_test = create_loader(
        test_set, batch_size=val_batch_size, shuffle=False, is_training=False,
        pin_memory=True, drop_last=False, num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)
    return dataloader_train, dataloader_vali, dataloader_test
