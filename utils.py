import numpy as np
import torch
import torchvision
import os
import logging


def logger_configuration(filename, phase, save_log=True):
    logger = logging.getLogger("Nonlinear Transform Source-Channel Coding")
    workdir = "./history/{}".format(filename)
    if phase == "test":
        workdir += "_test"
    log = workdir + "/Log_{}.log".format(filename)
    samples = workdir + "/samples"
    models = workdir + "/models"
    makedirs(workdir)
    makedirs(samples)
    makedirs(models)

    formatter = logging.Formatter(
        "%(asctime)s;%(levelname)s;%(message)s", "%Y-%m-%d %H:%M:%S"
    )
    stdhandler = logging.StreamHandler()
    stdhandler.setLevel(logging.INFO)
    stdhandler.setFormatter(formatter)
    logger.addHandler(stdhandler)
    if save_log:
        filehandler = logging.FileHandler(log)
        filehandler.setLevel(logging.INFO)
        filehandler.setFormatter(formatter)
        logger.addHandler(filehandler)
    logger.setLevel(logging.INFO)
    return workdir, logger


def single_plot(epoch, global_step, real, gen, config):
    images = [real, gen]
    filename = "{}/NTSCCModel_{}_epoch{}_step{}.png".format(
        config.samples, config.trainset, epoch, global_step
    )
    torchvision.utils.save_image(images, filename)


def makedirs(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def save_model(model, save_path):
    torch.save(model.state_dict(), save_path)


def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def bpp_snr_to_kdivn(bpp, SNR):
    snr = 10 ** (SNR / 10)
    kdivn = bpp / 3 / np.log2(1 + snr)
    return kdivn


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def clear(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0


def BLN2BCHW(x, H, W):
    B, L, N = x.shape
    return x.reshape(B, H, W, N).permute(0, 3, 1, 2)


def BCHW2BLN(x):
    return x.flatten(2).permute(0, 2, 1)


def CalcuPSNR_int(img1, img2, max_val=255.0):
    float_type = "float64"
    img1 = np.round(torch.clamp(img1, 0, 1).detach().cpu().numpy() * 255)
    img2 = np.round(torch.clamp(img2, 0, 1).detach().cpu().numpy() * 255)

    img1 = img1.astype(float_type)
    img2 = img2.astype(float_type)
    mse = np.mean(np.square(img1 - img2), axis=(1, 2, 3))
    psnr = 20 * np.log10(max_val) - 10 * np.log10(mse)
    return psnr


def load_weights(net, model_path):
    pretrained = torch.load(model_path)  # ['state_dict']
    model_state = net.state_dict()
    result_dict = {}
    skipped = []
    for key, weight in pretrained.items():
        result_key = key
        legacy_latref_prefix = "latent_refine.low_snr_delta."
        current_latref_prefix = "latent_refine.noise_residual_gate."
        if result_key.startswith(legacy_latref_prefix):
            result_key = current_latref_prefix + result_key[len(legacy_latref_prefix):]
        if "attn_mask" in key or "rate_adaption.mask" in key:
            continue
        if result_key in model_state and model_state[result_key].shape != weight.shape:
            skipped.append((result_key, tuple(weight.shape), tuple(model_state[result_key].shape)))
            continue
        result_dict[result_key] = weight
    print(net.load_state_dict(result_dict, strict=False))
    if skipped:
        print("Skipped mismatched checkpoint tensors:", skipped)
    del result_dict, pretrained, model_state


import torch.nn.functional as F


def pad_to_multiple(x, multiple=16, mode="reflect"):
    """
    x: BCHW tensor
    return:
        x_pad: padded tensor
        padding: (left, right, top, bottom)
    """
    B, C, H, W = x.shape

    pad_h = (multiple - H % multiple) % multiple
    pad_w = (multiple - W % multiple) % multiple

    pad_top = 0
    pad_bottom = pad_h
    pad_left = 0
    pad_right = pad_w

    if pad_h == 0 and pad_w == 0:
        return x, (0, 0, 0, 0)

    x_pad = F.pad(
        x,
        (pad_left, pad_right, pad_top, pad_bottom),
        mode=mode,
    )

    return x_pad, (pad_left, pad_right, pad_top, pad_bottom)


def crop_to_original(x, original_h, original_w):
    return x[..., :original_h, :original_w]
