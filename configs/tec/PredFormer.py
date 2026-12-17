method = 'PredFormer'

model_config = {
    'height': 75,
    'width': 75,
    'in_channels': 1,
    'out_channels': 2,
    'pre_seq': 27,
    'aft_seq': 1,
    'patch_size': 5,
    'dim': 256,
    'heads': 8,
    'dim_head': 32,
    'dropout': 0.0,
    'attn_dropout': 0.0,
    'drop_path': 0.0,
    'scale_dim': 4,
    'depth': 1,
    'cond_dim': 4,
}

in_shape = [27, 1, 75, 75]
pre_seq_length = 27
aft_seq_length = 1
total_length = 28
batch_size = 4
val_batch_size = 4
num_workers = 4
stride = 1
epoch = 100
opt = 'adamw'
lr = 3e-4
weight_decay = 1e-4
opt_betas = (0.9, 0.999)
sched = 'cosine'
min_lr = 1e-6
warmup_epoch = 0
lube_delta = 0.1
lube_gamma = 0.3
lube_beta = 100.0
data_root = "/media/scw4750/liuxiuhan/jingxilong/lele-data/2010-2017"

dataset = dict(
    name='tec',
    data_root="/media/scw4750/liuxiuhan/jingxilong/lele-data/2010-2017",
    input_length=27,
    output_length=1,
    batch_size=4,
    num_workers=4,
    use_aux_vars=True,
    aux_csv="/media/scw4750/liuxiuhan/jingxilong/lele-data/2010-2017-2021.csv",
    aux_date_col='Date',
    aux_f107_col='F10.7',
    aux_kp_col='KP',
    aux_dst_col='Dst',
    aux_imf_col='Bz',
    frames_per_day=12,
    train_time=['20140101', '20191231'],
    val_time=['20200101', '20201231'],
    test_time=['20210101', '20211231'],
)

use_prefetcher = False
use_augment = False
