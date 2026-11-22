import os
import os.path as osp
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from openstl.datasets.utils import create_loader
import random


class TECDataset(Dataset):
    def __init__(self, data_root, train_time,
                 pre_seq_length, aft_seq_length,
                 step=1, mean=None, std=None,
                 use_augment=False, stride=12,
                 use_aux_vars=False, aux_csv=None, aux_date_col='Date', aux_kp_col='KP', aux_f107_col='F10.7', **kwargs):
        """
        完整修正版TECDataset

        Args:
            data_root (str): CSV文件目录路径
            training_time (list): 时间范围 ['起始日期', '结束日期']
            pre_seq_length (int): 输入序列长度（如12）
            aft_seq_length (int): 输出序列长度（如6）
            step (int): 时间步长采样间隔
            mean/std (np.array): 预计算的标准化参数
            use_augment (bool): 是否启用数据增强
            stride (int): 步长
            ​**kwargs: 接收其他可能传入的参数（保持兼容性）
        """
        # 参数转换
        idx_in = list(range(-pre_seq_length + 1, 1))  # pre_seq_length=4 → [-3,-2,-1,0]
        idx_out = list(range(1, aft_seq_length + 1))  # aft_seq_length=3 → [1,2,3]

        # 转换为numpy数组
        self.idx_in = np.array(idx_in)
        self.idx_out = np.array(idx_out)

        # 初始化基础参数
        self.data_root = data_root
        self.train_time = train_time
        self.step = step
        self.mean = mean
        self.std = std
        self.use_augment = use_augment
        self.stride = stride
        # 辅助变量（KP、F10.7）
        self.use_aux_vars = use_aux_vars
        self.aux_csv = aux_csv
        self.aux_date_col = aux_date_col
        self.aux_kp_col = aux_kp_col
        self.aux_f107_col = aux_f107_col

        # 初始化网格系统
        self.lon_grid = np.arange(-165, 180.1, 5)  # 经度55-175°，步长5°
        self.lat_grid = np.arange(87.5, -85.1, -2.5)  # 87.5 到 -85（包含-85）
        self.shape = (len(self.lat_grid), len(self.lon_grid))

        # 加载数据
        self.file_list = self._load_file_list()
        self.index_keys = [osp.splitext(f)[0] for f in self.file_list]

        # 若启用辅助变量，先加载并对齐 KP/F10.7，供随后数据拼接使用
        if self.use_aux_vars and self.aux_csv is not None:
            self.kp_series, self.f107_series = self._load_aux_series()
        else:
            self.kp_series, self.f107_series = None, None

        # 加载栅格数据，并在需要时与辅助变量拼接通道
        self.data = self._load_all_data()

        # 计算有效索引范围
        self.valid_idx = np.array(
            range(-self.idx_in[0], len(self.data) - self.idx_out[-1] - 1, self.stride)
        )

        #print("所有窗口起点索引 self.valid_idx:", self.valid_idx)
        #print("窗口起点数量:", len(self.valid_idx))

    def _load_file_list(self):
        """加载符合时间范围的CSV文件列表（适配 20100101_UT00 格式）"""
        all_files = sorted([f for f in os.listdir(self.data_root) if f.endswith('.csv')])

        filtered_files = []
        for f in all_files:
            try:
                # 提取文件名中的日期部分（例如：20100101）
                date_part = f.split('_')[0]  # 提取 '20100101'
                if len(date_part) == 8 and self.train_time[0] <= date_part <= self.train_time[1]:
                    filtered_files.append(f)
            except Exception as e:
                print(f"跳过文件 {f} (解析错误: {str(e)})")
                continue

        if not filtered_files:
            raise ValueError(f"在 {self.data_root} 中没有找到 {self.train_time} 范围内的CSV文件")
        return filtered_files

    def _load_aux_series(self):
        """加载辅助变量CSV，并与 file_list 通过 Date 键对齐。
        期望 Date 列格式与文件基名一致（如 20100101_UT00）。
        返回与 self.data 时间维一致的 [T] 张量序列（float32）。
        """
        df = pd.read_csv(self.aux_csv)
        # 统一列名
        assert self.aux_date_col in df.columns, f"aux csv缺少日期列 {self.aux_date_col}"
        assert self.aux_kp_col in df.columns, f"aux csv缺少KP列 {self.aux_kp_col}"
        assert self.aux_f107_col in df.columns, f"aux csv缺少F10.7列 {self.aux_f107_col}"
        df = df[[self.aux_date_col, self.aux_kp_col, self.aux_f107_col]].copy()
        # 转字符串键，去除空白
        df[self.aux_date_col] = df[self.aux_date_col].astype(str).str.strip()
        # 用文件基名顺序对齐
        key_to_row = {k: i for i, k in enumerate(df[self.aux_date_col].tolist())}
        aligned_kp, aligned_f = [], []
        missing = 0
        for key in self.index_keys[::self.step]:
            if key in key_to_row:
                row = df.iloc[key_to_row[key]]
                # 检查是否为二值化数据
                kp_val = row[self.aux_kp_col]
                f107_val = row[self.aux_f107_col]
                
                # 如果是二值化数据（只包含0和1），进行验证
                if kp_val in [0, 1] and f107_val in [0, 1]:
                    aligned_kp.append(int(kp_val))
                    aligned_f.append(int(f107_val))
                else:
                    # 原始连续值处理
                    aligned_kp.append(float(kp_val))
                    aligned_f.append(float(f107_val))
            else:
                # 若缺失，填充为前值或0
                prev_kp = aligned_kp[-1] if aligned_kp else 0.0
                prev_f = aligned_f[-1] if aligned_f else 0.0
                aligned_kp.append(prev_kp)
                aligned_f.append(prev_f)
                missing += 1
        if missing > 0:
            print(f"[TECDataset] 辅助变量对齐缺失 {missing} 条，使用前值填充。")
        
        kp = torch.tensor(aligned_kp, dtype=torch.float32)  # [T]
        f107 = torch.tensor(aligned_f, dtype=torch.float32)  # [T]
        
        # 检查是否为二值化数据并输出统计信息
        unique_kp = torch.unique(kp)
        unique_f107 = torch.unique(f107)
        if torch.all(torch.isin(unique_kp, torch.tensor([0.0, 1.0]))) and torch.all(torch.isin(unique_f107, torch.tensor([0.0, 1.0]))):
            print(f"[TECDataset] 检测到二值化数据:")
            print(f"  KP=1 (扰动)的数据点: {kp.sum().item()} ({kp.mean().item()*100:.2f}%)")
            print(f"  F10.7=1 (异常)的数据点: {f107.sum().item()} ({f107.mean().item()*100:.2f}%)")
            print(f"  同时满足KP=1和F10.7=1的数据点: {(kp * f107).sum().item()}")
        
        return kp, f107

    def _load_single_file(self, file_path):
        """加载单个CSV文件"""
        df = pd.read_csv(file_path, index_col=0)
        df.columns = df.columns.astype(float)
        df.index = df.index.astype(float)
        # 确保数据顺序与网格定义一致
        df = df.loc[self.lat_grid, self.lon_grid]
        return df.values[np.newaxis, np.newaxis, :, :]  # [1, 1, H, W]

    def _load_all_data(self):
        """加载所有数据并标准化"""
        data = []
        for f in self.file_list[::self.step]:  # 按步长采样
            file_path = os.path.join(self.data_root, f)
            data.append(self._load_single_file(file_path))

        data = np.concatenate(data, axis=0)  # [T, 1, H, W]

        # 不再将辅助变量拼接到图像通道，保持影像通道不变 [T, 1, H, W]

        # 计算均值和标准差（如果未提供）: 按通道
        if self.mean is None:
            self.mean = data.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)  # [1,C,1,1]
            self.std = data.std(axis=(0, 2, 3), keepdims=True).astype(np.float32)    # [1,C,1,1]
            # 防止除零
            self.std[self.std == 0] = 1.0

        return (data - self.mean) / self.std

    def _augment_seq(self, seqs, crop_scale=0.96):
        """数据增强：随机裁剪+翻转"""
        _, _, h, w = seqs.shape
        seqs = F.interpolate(seqs, scale_factor=1 / crop_scale, mode='bilinear')
        x = np.random.randint(0, seqs.shape[2] - h)
        y = np.random.randint(0, seqs.shape[3] - w)
        seqs = seqs[:, :, x:x + h, y:y + w]
        if random.randint(0, 1):
            seqs = torch.flip(seqs, dims=(3,))
        return seqs

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, index):
        index = self.valid_idx[index]
        data = torch.tensor(self.data[index + self.idx_in]).float()  # [in_len, C, H, W]
        labels = torch.tensor(self.data[index + self.idx_out]).float()  # [out_len, 1, H, W]

        if self.use_augment:
            len_data = len(self.idx_in)
            seqs = self._augment_seq(torch.cat([data, labels], dim=0))
            data = seqs[:len_data]
            labels = seqs[len_data:]

        # 返回每个时间步的条件向量 [in_len, 2]（KP, F10.7），不进行图像通道拼接
        if self.use_aux_vars and (self.kp_series is not None) and (self.f107_series is not None):
            cond_kp = self.kp_series[index + self.idx_in]
            cond_f = self.f107_series[index + self.idx_in]
            cond = torch.stack([cond_kp, cond_f], dim=-1).float()  # [in_len, 2]
            return data, labels, cond

        return data, labels


def load_tec_data(batch_size, val_batch_size, data_root,
                  train_time=['20100101', '20111231'],
                  val_time=['20120101', '20121231'],
                  test_time=['20130101', '20131231'],
                  #idx_in=list(range(-11, 1)), idx_out=list(range(1, 13)),        #过去12步预测未来12步
                  #idx_in=list(range(-23, 1)), idx_out=list(range(1, 13)),        #过去24步预测未来12步
                  idx_in=list(range(-35, 1)), idx_out=list(range(1, 13)),        #过去36步预测未来1步
                  step=1, num_workers=4, distributed=False,
                  use_augment=False, use_prefetcher=False, stride=1, **kwargs):
    """
    创建TEC数据加载器（接口与WeatherBench保持一致）
    """
    # 透传辅助变量参数
    aux_args = dict(
        use_aux_vars=kwargs.get('use_aux_vars', False),
        aux_csv=kwargs.get('aux_csv', None),
        aux_date_col=kwargs.get('aux_date_col', 'Date'),
        aux_kp_col=kwargs.get('aux_kp_col', 'KP'),
        aux_f107_col=kwargs.get('aux_f107_col', 'F10.7'),
    )

    train_set = TECDataset(
        data_root, train_time, len(idx_in), len(idx_out), step,
        use_augment=use_augment, stride=stride, **aux_args
    )
    val_set = TECDataset(
        data_root, val_time, len(idx_in), len(idx_out), step,
        mean=train_set.mean, std=train_set.std, stride=stride, **aux_args
    )
    test_set = TECDataset(
        data_root, test_time, len(idx_in), len(idx_out), step,
        mean=train_set.mean, std=train_set.std, stride=stride, **aux_args
    )

    dataloader_train = create_loader(train_set,
                                     batch_size=batch_size,
                                     shuffle=True, is_training=True,
                                     pin_memory=True, drop_last=True,
                                     num_workers=num_workers,
                                     distributed=distributed,
                                     use_prefetcher=use_prefetcher)
    dataloader_vali = create_loader(val_set,
                                    batch_size=val_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=False,
                                    num_workers=num_workers,
                                    distributed=distributed,
                                    use_prefetcher=use_prefetcher)
    dataloader_test = create_loader(test_set,
                                    batch_size=val_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=False,
                                    num_workers=num_workers,
                                    distributed=distributed,
                                    use_prefetcher=use_prefetcher)

    return dataloader_train, dataloader_vali, dataloader_test


# 使用示例
if __name__ == '__main__':
    dataloader_train, dataloader_vali, dataloader_test = load_tec_data(
        batch_size=16,
        val_batch_size=16,
        data_root='/media/scw4750/liuxiuhan/jingxilong/lele-data/2010-2017',
        # train_time=['20100101', '20101031'],
        # val_time=['20101101', '20101231'],
        # test_time=['20210410', '20210716'],
        train_time=['20100101', '20111231'],
        val_time=['20120101', '20121231'],
        test_time=['20130101', '20131231'],
        # idx_in=list(range(-11, 1)),
        # idx_out=list(range(1, 2)),
        # stride=3,                                                      # 12预测1滑动步长为3
        # idx_in=list(range(-23, 1)),
        # idx_out=list(range(1, 2)),
        # stride=3,                                                      # 24预测1滑动步长为3
        idx_in=list(range(-35, 1)),
        idx_out=list(range(1, 13)),
        stride=12,                                                       #36预测3滑动步长3

    )

    # 检查数据形状
    for data, labels in dataloader_train:
        print("Train batch:", data.shape, labels.shape)  # [16, 4, 1, 49, 25]
        break