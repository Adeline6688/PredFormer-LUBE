# -*- coding: utf-8 -*-
method = 'PredFormer_GeographicMask'

model_config = {
    'height': 70,   # 匹配纬度格式  （纬度一共有几个格子）
    'width': 70,    # 匹配经度格式  （经度一共有几个格子）
    'in_channels': 1,   # TEC + 二值化KP + 二值化F10.7
    'out_channels': 1,  # 仅预测 TEC
    'pre_seq': 36,  # 用过去的36步
    'aft_seq': 12,   # 预测未来12步
    'patch_size': 5,
    'dim': 256,
    'heads': 8,
    'dim_head': 32,
    'dropout': 0.1,
    'attn_dropout': 0.1,
    'drop_path': 0.25,
    'scale_dim': 2,
    'depth': 1,
    'Ndepth': 2,
    # 地理空间掩码相关参数
    'mask_type': 'basic',  # 'basic', 'adaptive', 'regional'
    'mask_strength': 0.5,  # 掩码强度，0-1之间
}

# 明确输入形状 (T, C, H, W)，用于 FLOPs 统计的 dummy 输入
in_shape = [36, 1, 70, 70]

dataset = dict(
    name='tec',
    data_root="E:\时间序列预测复杂模型\data/2020xizang",
    input_length=36,
    output_length=12,
    batch_size=4,  # 改16改成了4
    num_workers=4,
    # 多变量输入（二值化KP、F10.7）
    use_aux_vars=False,
    aux_csv="E:\华为杯比赛\dst_binary.csv",  # kp f10.7
    aux_date_col='Date',
    aux_kp_col='KP',
    aux_f107_col='F10.7',
    # 时间范围配置
    train_time=['20180101', '20191031'],
    val_time=['20191101', '20191231'],
    test_time=['20200601', '20200901'],
)

# 训练配置
trainer = dict(
    type='BaseTrainer',
    max_epochs=100,
    save_freq=10,
    log_freq=100,
    val_freq=1,
    use_amp=True,
    clip_grad=1.0,
    clip_mode='norm',
    use_distributed=False,
    device='cuda',
)

# 优化器配置
optimizer = dict(
    type='AdamW',
    lr=1e-4,
    weight_decay=1e-4,
    betas=(0.9, 0.999),
)

# 学习率调度器
scheduler = dict(
    type='CosineAnnealingLR',
    T_max=100,
    eta_min=1e-6,
)

# 损失函数
criterion = dict(
    type='MSELoss',
)

# 评估指标
metrics = ['mse', 'mae', 'rmse']

# 其他配置
use_prefetcher = False
use_augment = False
stride = 12
