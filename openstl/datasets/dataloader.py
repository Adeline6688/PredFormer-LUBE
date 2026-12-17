from .dataloader_tec import TECDataset
def _merge_dataset_kwargs(kwargs):
    ds = kwargs.get('dataset')
    if isinstance(ds, dict):
        for k, v in ds.items():
            if k not in kwargs:
                kwargs[k] = v
    return kwargs
def load_data(dataname, batch_size, val_batch_size, num_workers, data_root, dist=False, **kwargs):
    kwargs = _merge_dataset_kwargs(kwargs)
    cfg_dataloader = dict(
        pre_seq_length=kwargs.get('pre_seq_length', 36),
        aft_seq_length=kwargs.get('aft_seq_length', 12),
        in_shape=kwargs.get('in_shape', None),
        distributed=dist,
        use_augment=kwargs.get('use_augment', False),
        use_prefetcher=kwargs.get('use_prefetcher', False),
        drop_last=kwargs.get('drop_last', False),
    )

    if dataname == 'bair':
        from .dataloader_bair import load_data
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif dataname == 'human':
        from .dataloader_human import load_data
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif dataname == 'kitticaltech':
        from .dataloader_kitticaltech import load_data
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif 'kth' in dataname:
        from .dataloader_kth import load_data
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif dataname in ['mmnist', 'mfmnist', 'mmnist_cifar']:
        from .dataloader_moving_mnist import load_data
        cfg_dataloader['data_name'] = kwargs.get('data_name', 'mnist')
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif 'noisymmnist' in dataname:
        from .dataloader_noisy_moving_mnist import load_data
        cfg_dataloader['noise_type'] = kwargs.get('noise_type', 'perceptual')
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif 'kinetics' in dataname:
        from .dataloader_kinetics import load_data
        cfg_dataloader['data_name'] = kwargs.get('data_name', 'kinetics400')
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif dataname == 'taxibj':
        from .dataloader_taxibj import load_data
        return load_data(batch_size, val_batch_size, data_root, num_workers, **cfg_dataloader)
    elif 'weather' in dataname:
        from .dataloader_weather import load_data
        data_split_pool = ['5_625', '2_8125', '1_40625']
        data_split = '5_625'
        for k in data_split_pool:
            if dataname.find(k) != -1:
                data_split = k
        return load_data(batch_size, val_batch_size, data_root, num_workers,
                         distributed=dist, data_split=data_split, **kwargs)
    elif dataname == 'tec':
        from .dataloader_tec import load_tec_data
        train_time = kwargs.get('train_time', None)
        val_time = kwargs.get('val_time', None)
        test_time = kwargs.get('test_time', None)
        if train_time is None or val_time is None or test_time is None:
            raise ValueError('train_time, val_time, test_time must be provided for tec dataset')
        model_config = kwargs.get('model_config') or {}
        return load_tec_data(
            batch_size, val_batch_size, data_root,
            train_time=train_time,
            val_time=val_time,
            test_time=test_time,
            pre_seq_length=cfg_dataloader['pre_seq_length'],
            aft_seq_length=cfg_dataloader['aft_seq_length'],
            step=cfg_dataloader.get('step', 1),
            num_workers=num_workers,
            distributed=dist,
            use_augment=cfg_dataloader.get('use_augment', False),
            use_prefetcher=cfg_dataloader.get('use_prefetcher', False),
            stride=kwargs.get('stride', 1),
            use_aux_vars=kwargs.get('use_aux_vars', False),
            aux_csv=kwargs.get('aux_csv', None),
            aux_date_col=kwargs.get('aux_date_col', 'Date'),
            aux_kp_col=kwargs.get('aux_kp_col', 'KP'),
            aux_f107_col=kwargs.get('aux_f107_col', 'F10.7'),
            aux_dst_col=kwargs.get('aux_dst_col', 'Dst'),
            aux_imf_col=kwargs.get('aux_imf_col', 'Bz'),
            target_height=model_config.get('height', kwargs.get('target_height', 75)),
            target_width=model_config.get('width', kwargs.get('target_width', 75)),
            frames_per_day=kwargs.get('frames_per_day', 12),
        )
    elif dataname == 'tec_binary':
        from .dataloader_tec_binary import load_tec_data_binary
        train_time = kwargs.get('train_time', None)
        val_time = kwargs.get('val_time', None)
        test_time = kwargs.get('test_time', None)
        if train_time is None or val_time is None or test_time is None:
            raise ValueError('train_time, val_time, test_time must be provided for tec_binary dataset')
        return load_tec_data_binary(
            batch_size, val_batch_size, data_root,
            train_time=train_time,
            val_time=val_time,
            test_time=test_time,
            pre_seq_length=cfg_dataloader['pre_seq_length'],
            aft_seq_length=cfg_dataloader['aft_seq_length'],
            step=cfg_dataloader.get('step', 1),
            num_workers=num_workers,
            distributed=dist,
            use_augment=cfg_dataloader.get('use_augment', False),
            use_prefetcher=cfg_dataloader.get('use_prefetcher', False),
            stride=kwargs.get('stride', 12),
            use_aux_vars=kwargs.get('use_aux_vars', False),
            aux_csv=kwargs.get('aux_csv', None),
            aux_date_col=kwargs.get('aux_date_col', 'Date'),
            aux_kp_col=kwargs.get('aux_kp_col', 'KP'),
            aux_f107_col=kwargs.get('aux_f107_col', 'F10.7')
        )
    else:
        raise ValueError(f'Dataname {dataname} is unsupported')

DATASET_REGISTRY = {
    'tec': TECDataset,
}
