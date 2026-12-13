import torch.nn as nn


class config:
    # dataset
    train_data_dir = ["/data/bohnsix/datasets/DIV2K_train_HR"]
    test_data_dir = ["/data/bohnsix/datasets/kodak"]

    batch_size = 8
    num_workers = 8

    # training
    print_step = 50
    logger = None

    image_dims = (3, 256, 256)
    lr = 1e-4
    aux_lr = 1e-3
    distortion_metric = "MSE"

    use_side_info = False
    use_latent_refine = False
    latent_refine_hidden = 64
    latent_refine_blocks = 2
    latent_refine_loss_weight = 0.01
    latent_refine_gate_min = 0.10
    latent_refine_gate_max = 1.00
    latent_refine_residual_scale = 1.0
    latent_refine_zero_init = True
    train_lambda = 16
    eta = 0.2

    # SNR-aware training
    snr_aware = True
    snr_list = [0, 5, 10, 15, 20]

    # target channel bandwidth ratio
    cbr_choices = [1 / 50, 1 / 32, 1 / 25, 1 / 20, 1 / 16]

    my_priority_greedy_fill = True
    clip_max_norm = 1.0

    # channel
    channel = {
        "type": "awgn",
        "chan_param": 10,
    }

    multiple_rate = [
        16,
        32,
        48,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        208,
        224,
        240,
        256,
    ]

    ga_kwargs = dict(
        img_size=(image_dims[1], image_dims[2]),
        embed_dims=[256, 256, 256, 256],
        depths=[1, 1, 2, 4],
        num_heads=[8, 8, 8, 8],
        window_size=8,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
    )

    gs_kwargs = dict(
        img_size=(image_dims[1], image_dims[2]),
        embed_dims=[256, 256, 256, 256],
        depths=[4, 2, 1, 1],
        num_heads=[8, 8, 8, 8],
        window_size=8,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
    )

    fe_kwargs = dict(
        input_resolution=(image_dims[1] // 16, image_dims[2] // 16),
        embed_dim=256,
        depths=[4],
        num_heads=[8],
        window_size=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        rate_choice=multiple_rate,
    )

    fd_kwargs = dict(
        input_resolution=(image_dims[1] // 16, image_dims[2] // 16),
        embed_dim=256,
        depths=[4],
        num_heads=[8],
        window_size=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        rate_choice=multiple_rate,
    )
