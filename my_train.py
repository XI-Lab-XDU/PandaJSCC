import os
import sys
import time
import random
import argparse
import csv
import json
from glob import glob
from datetime import datetime

import torch
import torch.optim as optim
import torch.nn.functional as F

import numpy as np
from PIL import Image

from torchvision import transforms
from torch.utils.data.dataset import Dataset

from config import config
from net.my_impl import NTSCC_Hyperprior_SNR
from loss.distortion import SSIM
from utils import *


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
QUALITY4_CHECKPOINT = os.path.join(
    REPO_ROOT,
    "pretrained_non_channel.pth",
)


def resolve_checkpoint_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(REPO_ROOT, path))


def is_quality4_checkpoint(path):
    resolved = resolve_checkpoint_path(path)
    return resolved == os.path.abspath(QUALITY4_CHECKPOINT)


class Datasets(Dataset):
    def __init__(self, config, train=False):
        if train:
            self.data_dir = config.train_data_dir
            _, self.im_height, self.im_width = config.image_dims
            self.transforms_list = transforms.Compose(
                [
                    transforms.RandomCrop((self.im_height, self.im_width)),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.data_dir = config.test_data_dir
            self.transforms_list = transforms.Compose([transforms.ToTensor()])

        self.imgs = []

        for data_dir in self.data_dir:
            self.imgs += glob(os.path.join(data_dir, "*.png"))
            self.imgs += glob(os.path.join(data_dir, "*.jpg"))
            self.imgs += glob(os.path.join(data_dir, "*.jpeg"))

        self.imgs.sort()

        if len(self.imgs) == 0:
            raise RuntimeError(f"No images found in {self.data_dir}")

    def __getitem__(self, index):
        img = Image.open(self.imgs[index]).convert("RGB")
        return self.transforms_list(img)

    def __len__(self):
        return len(self.imgs)


def get_loader(config):
    train_dataset = Datasets(config, train=True)
    test_dataset = Datasets(config, train=False)

    def worker_init_fn_seed(worker_id):
        seed = 10 + worker_id
        np.random.seed(seed)
        random.seed(seed)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        num_workers=config.num_workers,
        pin_memory=True,
        batch_size=config.batch_size,
        worker_init_fn=worker_init_fn_seed,
        shuffle=True,
    )

    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
    )

    return train_loader, test_loader


def get_test_loader(config):
    test_dataset = Datasets(config, train=False)

    return torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
    )


def set_requires_grad(module, flag: bool):
    for p in module.parameters():
        p.requires_grad = flag


def set_train_stage(net, stage: int, logger=None):
    """
    Stage 1:
        Freeze NTC/hyperprior backbone.
        Train:
            - fe
            - fd
            - transmission_score_head
            - hyperprior_refinement if exists

    Stage 2:
        Unfreeze all modules.
    """

    # 先全部冻结
    for p in net.parameters():
        p.requires_grad = False

    if stage == 1:
        train_names = [
            "fe",
            "fd",
            "transmission_score_head",
            "hyperprior_refinement",
            "latent_refine",
        ]

        for name in train_names:
            module = getattr(net, name, None)
            if module is not None:
                set_requires_grad(module, True)

        # Stage 1 不训练 entropy bottleneck quantiles
        if logger is not None:
            logger.info(
                "[Stage 1] Freeze ga/gs/ha/hs/entropy models; "
                "train fe/fd + transmission_score_head + latent_refine."
            )

    elif stage == 2:
        for p in net.parameters():
            p.requires_grad = True

        if logger is not None:
            logger.info("[Stage 2] Unfreeze all modules for end-to-end finetuning.")

    else:
        raise ValueError(f"Unknown training stage: {stage}")

    if logger is not None:
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        total = sum(p.numel() for p in net.parameters())
        logger.info(
            f"Trainable parameters: {trainable / 1e6:.3f}M / {total / 1e6:.3f}M"
        )


def build_optimizers(net, config, lr=None):
    G_params = [
        p
        for n, p in net.named_parameters()
        if p.requires_grad and not n.endswith(".quantiles")
    ]

    aux_params = [
        p
        for n, p in net.named_parameters()
        if p.requires_grad and n.endswith(".quantiles")
    ]

    optimizer_G = optim.Adam(G_params, lr=config.lr if lr is None else lr)

    optimizer_aux = None
    if len(aux_params) > 0:
        optimizer_aux = optim.Adam(aux_params, lr=config.aux_lr)

    return optimizer_G, optimizer_aux


def train_one_epoch(
    epoch,
    net,
    train_loader,
    optimizer_G,
    optimizer_aux,
    device,
    logger,
):
    global global_step
    global best_psnr

    net.train()

    elapsed, losses, psnrs, bpp_ys, bpp_zs, psnr_jsccs, cbrs = [
        AverageMeter() for _ in range(7)
    ]

    metrics = [
        elapsed,
        losses,
        psnrs,
        bpp_ys,
        bpp_zs,
        psnr_jsccs,
        cbrs,
    ]

    for batch_idx, input_images in enumerate(train_loader):
        optimizer_G.zero_grad()

        if optimizer_aux is not None:
            optimizer_aux.zero_grad()

        start_time = time.time()

        input_images = input_images.to(device)
        global_step += 1

        if getattr(config, "snr_aware", False):
            if hasattr(config, "train_snr_list") and len(config.train_snr_list) > 0:
                snr_value = random.choice(config.train_snr_list)
            else:
                snr_value = random.randint(config.snr_min, config.snr_max)
            snr = torch.full(
                (input_images.size(0),),
                float(snr_value),
                device=device,
                dtype=input_images.dtype,
            )
        else:
            snr_value = None
            snr = None

        if hasattr(config, "cbr_choices"):
            target_cbr = random.choice(config.cbr_choices)
        else:
            target_cbr = getattr(config, "target_cbr", 1 / 16)

        outputs = net(
            input_images,
            snr=snr,
            target_cbr=target_cbr,
        )

        mse_loss_ntc = outputs[0]
        bpp_y = outputs[1]
        bpp_z = outputs[2]
        mse_loss_ntscc = outputs[3]
        cbr_total = outputs[4]
        x_hat_ntc = outputs[5]
        x_hat_ntscc = outputs[6]

        transmission_score = outputs[7] if len(outputs) > 7 else None
        symbol_cont_map = outputs[10] if len(outputs) > 10 else None
        symbol_discrete_map = outputs[11] if len(outputs) > 11 else None
        entropy_map = outputs[14] if len(outputs) > 14 else None
        sensitivity_map = outputs[15] if len(outputs) > 15 else None
        fragility_map = outputs[16] if len(outputs) > 16 else None
        alpha = outputs[17] if len(outputs) > 17 else None
        beta = outputs[18] if len(outputs) > 18 else None
        latent_refine_loss = outputs[22] if len(outputs) > 22 else None
        latent_refine_delta = outputs[23] if len(outputs) > 23 else None
        latent_refine_gate = outputs[24] if len(outputs) > 24 else None
        cbr_y = outputs[25] if len(outputs) > 25 else cbr_total
        cbr_z = outputs[26] if len(outputs) > 26 else torch.zeros_like(cbr_total)

        hyper_z_loss_weight = float(getattr(config, "hyper_z_loss_weight", 1.0))
        ntc_loss = mse_loss_ntc + config.train_lambda * (bpp_y + hyper_z_loss_weight * bpp_z)
        snr_loss_weight = get_snr_loss_weight(snr_value)
        cbr_loss_weight = get_cbr_loss_weight(target_cbr)
        loss = ntc_loss + float(snr_loss_weight) * float(cbr_loss_weight) * mse_loss_ntscc
        if (
            getattr(config, "use_latent_refine", False)
            and torch.is_tensor(latent_refine_loss)
        ):
            loss = loss + float(getattr(config, "latent_refine_loss_weight", 0.0)) * latent_refine_loss

        loss.backward()
        if getattr(config, "clip_max_norm", 0.0) > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), config.clip_max_norm)

        if optimizer_aux is not None:
            aux_loss = net.aux_loss()
            if torch.is_tensor(aux_loss) and aux_loss.requires_grad:
                aux_loss.backward()

        optimizer_G.step()

        if optimizer_aux is not None:
            optimizer_aux.step()

        elapsed.update(time.time() - start_time)
        losses.update(loss.item())
        bpp_ys.update(bpp_y.item())
        bpp_zs.update(bpp_z.item())
        cbrs.update(cbr_total.item() if torch.is_tensor(cbr_total) else cbr_total)

        # Keep your original PSNR formula.
        psnr_jscc = 10 * (torch.log(255.0 * 255 / mse_loss_ntscc) / np.log(10))
        psnr_jsccs.update(psnr_jscc.item())

        psnr = 10 * (torch.log(255.0 * 255 / mse_loss_ntc) / np.log(10))
        psnrs.update(psnr.item())

        if alpha is not None:
            alpha_val = alpha.mean().item()
        else:
            alpha_val = 0.0

        if beta is not None:
            beta_val = beta.mean().item()
        else:
            beta_val = 0.0

        if symbol_discrete_map is not None:
            avg_rate = symbol_discrete_map.float().mean().item()
        else:
            avg_rate = 0.0

        verbose_diagnostics = bool(getattr(config, "verbose_diagnostics", False))
        if verbose_diagnostics and transmission_score is not None:
            score_mean = transmission_score.float().mean().item()
            score_std = transmission_score.float().std().item()
        else:
            score_mean = 0.0
            score_std = 0.0

        latent_refine_loss_val = (
            latent_refine_loss.detach().float().mean().item()
            if torch.is_tensor(latent_refine_loss)
            else 0.0
        )
        latent_refine_gate_mean = (
            latent_refine_gate.float().mean().item()
            if torch.is_tensor(latent_refine_gate)
            else 0.0
        )
        latent_refine_delta_l1 = (
            latent_refine_delta.float().abs().mean().item()
            if torch.is_tensor(latent_refine_delta)
            else 0.0
        )

        cbr_total_val = cbr_total.item() if torch.is_tensor(cbr_total) else float(cbr_total)
        cbr_y_val = cbr_y.item() if torch.is_tensor(cbr_y) else float(cbr_y)
        cbr_z_val = cbr_z.item() if torch.is_tensor(cbr_z) else float(cbr_z)
        if global_step % config.print_step == 0:
            log_items = [
                f"Stage {getattr(config, 'current_stage', 0)}",
                f"Epoch {epoch:3d}",
                f"Step {global_step:6d}",
                f"Loss {losses.val:.3f} ({losses.avg:.3f})",
                f"Time {elapsed.avg:.2f}",
                f"PSNR_JSCC {psnr_jsccs.val:.2f} ({psnr_jsccs.avg:.2f})",
                f"TotalCBR {cbr_total_val:.4f} ({cbrs.avg:.4f})",
                f"CBRy/z {cbr_y_val:.4f}/{cbr_z_val:.4f}",
                f"TargetCBR {float(target_cbr):.4f}",
                f"PSNR_NTC {psnrs.val:.2f} ({psnrs.avg:.2f})",
                f"SNRLossW {float(snr_loss_weight):.2f}",
                f"CBRLossW {float(cbr_loss_weight):.2f}",
            ]
            if verbose_diagnostics:
                log_items.extend(
                    [
                        f"Alpha {alpha_val:.3f}",
                        f"Beta {beta_val:.3f}",
                        f"LatRef {latent_refine_loss_val:.4f}/{latent_refine_gate_mean:.4f}/{latent_refine_delta_l1:.4f}",
                        f"AvgRate {avg_rate:.2f}",
                        f"Score {score_mean:.2f}/{score_std:.2f}",
                    ]
                )
            logger.info(" | ".join(log_items))

            for meter in metrics:
                meter.clear()


def _safe_float(value, default=0.0):
    if value is None:
        return default
    if torch.is_tensor(value):
        value = value.detach().float().mean().item()
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_mean_std(tensor):
    if tensor is None:
        return 0.0, 0.0
    tensor = tensor.detach().float()
    if tensor.numel() == 0:
        return 0.0, 0.0
    return float(tensor.mean().item()), float(tensor.std().item())


def _format_artifact_path(path):
    if not path:
        return ""
    root = os.path.dirname(os.path.abspath(__file__))
    try:
        return os.path.relpath(path, root)
    except ValueError:
        return path


def _mean_or_zero(values):
    return float(sum(values) / len(values)) if len(values) > 0 else 0.0


def _std_or_zero(values):
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64)))


def _min_or_zero(values):
    return float(min(values)) if len(values) > 0 else 0.0


def _max_or_zero(values):
    return float(max(values)) if len(values) > 0 else 0.0


SUPPORTED_QUALITY_METRICS = {"psnr", "ssim", "fid"}


def parse_metrics(value):
    if value is None or str(value).strip() == "":
        return ["psnr"]
    metrics = []
    for item in str(value).split(","):
        metric = item.strip().lower()
        if not metric:
            continue
        if metric not in SUPPORTED_QUALITY_METRICS:
            raise ValueError(
                f"Unsupported metric '{item}'. Supported metrics: "
                + ",".join(sorted(SUPPORTED_QUALITY_METRICS))
            )
        if metric not in metrics:
            metrics.append(metric)
    return metrics or ["psnr"]


def _metric_enabled(selected_metrics, name):
    return name.lower() in set(selected_metrics or ["psnr"])


def _to_uint8_images(images):
    return images.detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)


def _build_fid_metric(device):
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except Exception as exc:
        raise RuntimeError(
            "FID metric requires torchmetrics image dependencies. "
            "Install torchmetrics (and its image/FID dependencies, e.g. torch-fidelity) "
            "or omit 'fid' from --metrics."
        ) from exc
    return FrechetInceptionDistance(feature=2048, normalize=False).to(device)


def _build_quality_metric_state(selected_metrics, device):
    selected_metrics = selected_metrics or ["psnr"]
    state = {"selected_metrics": selected_metrics}
    if _metric_enabled(selected_metrics, "ssim"):
        state["ssim"] = SSIM(data_range=1.0, channel=3).to(device)
        state["ssim_ntscc"] = AverageMeter()
        state["ssim_ntc"] = AverageMeter()
    if _metric_enabled(selected_metrics, "fid"):
        state["fid_ntscc"] = _build_fid_metric(device)
        state["fid_ntc"] = _build_fid_metric(device)
    return state


def _update_quality_metrics(state, input_images, x_hat_ntscc, x_hat_ntc):
    values = {}
    selected_metrics = state.get("selected_metrics", ["psnr"])
    if _metric_enabled(selected_metrics, "ssim"):
        ssim_metric = state["ssim"]
        ssim_ntscc = ssim_metric(input_images, x_hat_ntscc).mean()
        ssim_ntc = ssim_metric(input_images, x_hat_ntc).mean()
        ssim_ntscc_val = float(ssim_ntscc.item())
        ssim_ntc_val = float(ssim_ntc.item())
        state["ssim_ntscc"].update(ssim_ntscc_val)
        state["ssim_ntc"].update(ssim_ntc_val)
        values["ssim_ntscc"] = ssim_ntscc_val
        values["ssim_ntc"] = ssim_ntc_val
    if _metric_enabled(selected_metrics, "fid"):
        real_images = _to_uint8_images(input_images)
        state["fid_ntscc"].update(real_images, real=True)
        state["fid_ntscc"].update(_to_uint8_images(x_hat_ntscc), real=False)
        state["fid_ntc"].update(real_images, real=True)
        state["fid_ntc"].update(_to_uint8_images(x_hat_ntc), real=False)
    return values


def _finalize_quality_metrics(state):
    values = {}
    selected_metrics = state.get("selected_metrics", ["psnr"])
    if _metric_enabled(selected_metrics, "ssim"):
        values["ssim_ntscc"] = float(state["ssim_ntscc"].avg)
        values["ssim_ntc"] = float(state["ssim_ntc"].avg)
    if _metric_enabled(selected_metrics, "fid"):
        values["fid_ntscc"] = float(state["fid_ntscc"].compute().item())
        values["fid_ntc"] = float(state["fid_ntc"].compute().item())
    return values


def _format_optional_quality_metrics(metrics):
    parts = []
    if "ssim_ntscc" in metrics:
        parts.append(f"SSIM={metrics['ssim_ntscc']:.4f}")
        parts.append(f"SSIM_NTC={metrics['ssim_ntc']:.4f}")
    if "fid_ntscc" in metrics:
        parts.append(f"FID={metrics['fid_ntscc']:.4f}")
        parts.append(f"FID_NTC={metrics['fid_ntc']:.4f}")
    return parts


def _safe_corr(a, b):
    if a is None or b is None:
        return None
    a_flat = a.detach().float().flatten()
    b_flat = b.detach().float().flatten()
    if a_flat.numel() == 0 or b_flat.numel() == 0 or a_flat.numel() != b_flat.numel():
        return None
    a_std = a_flat.std()
    b_std = b_flat.std()
    if a_std.item() < 1e-6 or b_std.item() < 1e-6:
        return None
    corr = ((a_flat - a_flat.mean()) * (b_flat - b_flat.mean())).mean()
    return float((corr / (a_std * b_std)).item())


def _rankdata_1d(tensor):
    flat = tensor.detach().float().flatten()
    if flat.numel() == 0:
        return flat
    order = torch.argsort(flat, stable=True)
    ranks = torch.empty_like(flat)
    ranks[order] = torch.arange(flat.numel(), device=flat.device, dtype=flat.dtype)
    return ranks


def _safe_spearman(a, b):
    if a is None or b is None:
        return None
    a_flat = a.detach().float().flatten()
    b_flat = b.detach().float().flatten()
    if a_flat.numel() == 0 or a_flat.numel() != b_flat.numel():
        return None
    return _safe_corr(_rankdata_1d(a_flat), _rankdata_1d(b_flat))


def _topk_jaccard(a, b, pct=0.10):
    if a is None or b is None:
        return None
    a_flat = a.detach().float().flatten()
    b_flat = b.detach().float().flatten()
    if a_flat.numel() == 0 or a_flat.numel() != b_flat.numel():
        return None
    k = max(1, int(round(float(a_flat.numel()) * float(pct))))
    a_idx = set(torch.topk(a_flat, k=k, largest=True).indices.detach().cpu().tolist())
    b_idx = set(torch.topk(b_flat, k=k, largest=True).indices.detach().cpu().tolist())
    union = len(a_idx | b_idx)
    if union == 0:
        return None
    return float(len(a_idx & b_idx) / union)


def _tensor_delta_l1(a, b):
    if a is None or b is None:
        return None
    return float((a.detach().float() - b.detach().float()).abs().mean().item())


def _tensor_delta_l2(a, b):
    if a is None or b is None:
        return None
    return float(torch.sqrt((a.detach().float() - b.detach().float()).pow(2).mean()).item())


def _tensor_cosine(a, b):
    if a is None or b is None:
        return None
    a_flat = a.detach().float().flatten()
    b_flat = b.detach().float().flatten()
    if a_flat.numel() == 0 or a_flat.numel() != b_flat.numel():
        return None
    denom = a_flat.norm() * b_flat.norm()
    if denom.item() <= 1e-12:
        return None
    return float(torch.dot(a_flat, b_flat).div(denom).item())


def _per_rate_power_stats(s_masked, indexes, mask_BCHW):
    if s_masked is None or indexes is None or mask_BCHW is None:
        return {}, {}
    power_means = {}
    power_stds = {}
    active = mask_BCHW.bool()
    for rate_index in torch.unique(indexes.detach()).cpu().tolist():
        token_mask = (indexes == int(rate_index)).unsqueeze(1).expand_as(active) & active
        if not bool(token_mask.any()):
            continue
        values = s_masked.detach().float().masked_select(token_mask).pow(2)
        power_means[str(int(rate_index))] = float(values.mean().item())
        power_stds[str(int(rate_index))] = float(values.std().item()) if values.numel() > 1 else 0.0
    return power_means, power_stds


def _top_budget_ratio(score, allocation, pct=0.10):
    if score is None or allocation is None:
        return None
    score_flat = score.detach().float().flatten()
    allocation_flat = allocation.detach().float().flatten()
    if score_flat.numel() == 0 or score_flat.numel() != allocation_flat.numel():
        return None
    total_budget = allocation_flat.sum()
    if total_budget.item() <= 1e-6:
        return None
    k = max(1, int(round(float(score_flat.numel()) * float(pct))))
    top_idx = torch.topk(score_flat, k=k, largest=True).indices
    return float((allocation_flat[top_idx].sum() / total_budget).item())


def _format_token_diagnostics(
    transmission_score,
    entropy_map,
    sensitivity_map,
    fragility_map,
    symbol_cont_map,
    symbol_discrete_map,
    indexes,
    topk,
):
    if (
        transmission_score is None
        or entropy_map is None
        or sensitivity_map is None
        or fragility_map is None
        or symbol_cont_map is None
        or symbol_discrete_map is None
        or indexes is None
        or topk <= 0
    ):
        return ""

    def _first_map(tensor, height=None, width=None):
        value = tensor.detach().float()
        if value.dim() == 4:
            return value[0, 0]
        if value.dim() == 3:
            return value[0]
        if value.dim() == 2:
            return value[0].view(height, width) if height is not None and width is not None else value
        if value.dim() == 1 and height is not None and width is not None:
            return value.view(height, width)
        return value

    score = _first_map(transmission_score)
    H, W = score.shape
    entropy = _first_map(entropy_map, H, W)
    sensitivity = _first_map(sensitivity_map, H, W)
    fragility = _first_map(fragility_map, H, W)
    symbol_cont = _first_map(symbol_cont_map, H, W)
    symbol_discrete = _first_map(symbol_discrete_map, H, W)
    index_map = _first_map(indexes.long(), H, W).long()

    flat_score = score.flatten()
    k = min(int(topk), 20, flat_score.numel())
    if k <= 0:
        return ""

    rows = [
        "Token diagnostics for first test image:",
        "  kind rank y x score entropy sensitivity fragility symbol_cont symbol_discrete index",
    ]

    H, W = score.shape
    for kind, selected in (
        ("top", torch.topk(flat_score, k=k, largest=True).indices),
        ("bottom", torch.topk(flat_score, k=k, largest=False).indices),
    ):
        for rank, flat_idx in enumerate(selected.tolist(), start=1):
            y = int(flat_idx // W)
            x = int(flat_idx % W)
            rows.append(
                f"  {kind} {rank:02d} {y:03d} {x:03d} "
                f"{score[y, x].item():.4f} "
                f"{entropy[y, x].item():.4f} "
                f"{sensitivity[y, x].item():.4f} "
                f"{fragility[y, x].item():.4f} "
                f"{symbol_cont[y, x].item():.4f} "
                f"{symbol_discrete[y, x].item():.4f} "
                f"{int(index_map[y, x].item())}"
            )

    return "\n".join(rows)


def test(
    net,
    test_loader,
    logger,
    device,
    test_snr=None,
    test_cbr=None,
    diagnose_topk=0,
    collect_per_image_stats=False,
):
    with torch.no_grad():
        net.eval()

        elapsed, losses, psnrs, bpp_ys, bpp_zs, psnr_jsccs, cbrs = [
            AverageMeter() for _ in range(7)
        ]
        quality_metric_state = _build_quality_metric_state(
            getattr(config, "eval_metrics", ["psnr"]),
            device,
        )
        cbr_values = []
        cbr_y_values = []
        cbr_z_values = []
        score_means, score_stds = [], []
        entropy_means, entropy_stds = [], []
        sensitivity_means, sensitivity_stds = [], []
        fragility_means, fragility_stds = [], []
        alpha_means, alpha_mins, alpha_maxs = [], [], []
        beta_means, beta_mins, beta_maxs = [], [], []
        symbol_cont_sums, symbol_discrete_sums, budget_gaps = [], [], []
        utility_mod_means, utility_mod_stds = [], []
        channel_latent_power_means, channel_latent_active_ratios = [], []
        score_entropy_corrs, score_rate_corrs = [], []
        score_sensitivity_corrs, score_fragility_corrs = [], []
        entropy_rate_corrs, sensitivity_rate_corrs, fragility_rate_corrs = [], [], []
        allocation_cvs, top10pct_budget_ratios = [], []
        latent_refine_losses, latent_refine_gate_means = [], []
        latent_refine_gate_stds, latent_refine_delta_l1s = [], []
        snr_allocation_fingerprints = []
        per_image_stats = []
        avg_indexes = []
        index_histogram = None
        target_budget = 0
        eval_snr = None
        eval_cbr = None

        for batch_index, input_images in enumerate(test_loader):
            start_time = time.time()

            input_images = input_images.to(device)
            B, C, H, W = input_images.shape

            input_pad, padding = pad_to_multiple(
                input_images,
                multiple=64,
                mode="replicate",
            )
            _, _, Hp, Wp = input_pad.shape

            if test_snr is not None:
                eval_snr = float(test_snr)
            elif getattr(config, "snr_aware", False):
                eval_snr = float(config.test_snr)
            else:
                eval_snr = None

            if eval_snr is not None:
                snr = torch.full(
                    (input_images.size(0),),
                    eval_snr,
                    device=input_images.device,
                    dtype=input_images.dtype,
                )
            else:
                snr = None

            if test_cbr is None:
                eval_cbr = getattr(config, "target_cbr", 1 / 16)
            else:
                eval_cbr = test_cbr

            eval_cbr = float(eval_cbr)
            target_budget = int(round(2.0 * eval_cbr * float(Hp * Wp * 3)))
            target_budget = max(1, target_budget)

            outputs = net(input_pad, snr=snr, target_cbr=eval_cbr)

            mse_loss_ntc = outputs[0]
            bpp_y = outputs[1]
            bpp_z = outputs[2]
            mse_loss_ntscc = outputs[3]
            cbr_total = outputs[4]
            x_hat_ntc = outputs[5]
            x_hat_ntscc = outputs[6]
            transmission_score = outputs[7] if len(outputs) > 7 else None
            symbol_cont_map = outputs[10] if len(outputs) > 10 else None
            symbol_discrete_map = outputs[11] if len(outputs) > 11 else None
            indexes = outputs[12] if len(outputs) > 12 else None
            entropy_map = outputs[14] if len(outputs) > 14 else None
            sensitivity_map = outputs[15] if len(outputs) > 15 else None
            fragility_map = outputs[16] if len(outputs) > 16 else None
            alpha = outputs[17] if len(outputs) > 17 else None
            beta = outputs[18] if len(outputs) > 18 else None
            utility_mod = outputs[19] if len(outputs) > 19 else None
            s_masked = outputs[20] if len(outputs) > 20 else None
            mask_BCHW = outputs[21] if len(outputs) > 21 else None
            latent_refine_loss = outputs[22] if len(outputs) > 22 else None
            latent_refine_delta = outputs[23] if len(outputs) > 23 else None
            latent_refine_gate = outputs[24] if len(outputs) > 24 else None
            cbr_y = outputs[25] if len(outputs) > 25 else cbr_total
            cbr_z = outputs[26] if len(outputs) > 26 else torch.zeros_like(cbr_total)
            target_cbr_y_tensor = outputs[27] if len(outputs) > 27 else None
            target_budget_tensor = outputs[28] if len(outputs) > 28 else None
            if torch.is_tensor(target_budget_tensor):
                target_budget = int(round(float(target_budget_tensor.detach().cpu().item())))

            x_hat_ntc = crop_to_original(x_hat_ntc, H, W)
            x_hat_ntscc = crop_to_original(x_hat_ntscc, H, W)

            ntc_loss = mse_loss_ntc + config.train_lambda * (bpp_y + bpp_z)
            loss = ntc_loss + mse_loss_ntscc

            cbr_val = cbr_total.item() if torch.is_tensor(cbr_total) else float(cbr_total)
            cbr_y_val = cbr_y.item() if torch.is_tensor(cbr_y) else float(cbr_y)
            cbr_z_val = cbr_z.item() if torch.is_tensor(cbr_z) else float(cbr_z)
            cbrs.update(cbr_val)
            cbr_values.append(float(cbr_val))
            cbr_y_values.append(float(cbr_y_val))
            cbr_z_values.append(float(cbr_z_val))

            losses.update(loss.item())
            bpp_ys.update(bpp_y.item())
            bpp_zs.update(bpp_z.item())
            elapsed.update(time.time() - start_time)

            psnr_jscc = CalcuPSNR_int(input_images, x_hat_ntscc).mean()
            psnr_jscc_val = (
                psnr_jscc.item() if torch.is_tensor(psnr_jscc) else psnr_jscc
            )
            psnr_jsccs.update(psnr_jscc_val)

            psnr = CalcuPSNR_int(input_images, x_hat_ntc).mean()
            psnr_val = psnr.item() if torch.is_tensor(psnr) else psnr
            psnrs.update(psnr_val)

            optional_quality_values = _update_quality_metrics(
                quality_metric_state,
                input_images,
                x_hat_ntscc,
                x_hat_ntc,
            )

            if transmission_score is not None:
                score_means.append(transmission_score.float().mean().item())
                score_stds.append(transmission_score.float().std().item())

            if entropy_map is not None:
                entropy_means.append(entropy_map.float().mean().item())
                entropy_stds.append(entropy_map.float().std().item())

            if sensitivity_map is not None:
                sensitivity_float = sensitivity_map.float()
                sensitivity_means.append(sensitivity_float.mean().item())
                sensitivity_stds.append(sensitivity_float.std().item())

            if fragility_map is not None:
                fragility_float = fragility_map.float()
                fragility_means.append(fragility_float.mean().item())
                fragility_stds.append(fragility_float.std().item())

            if alpha is not None:
                alpha_float = alpha.float()
                alpha_means.append(alpha_float.mean().item())
                alpha_mins.append(alpha_float.min().item())
                alpha_maxs.append(alpha_float.max().item())

            if beta is not None:
                beta_float = beta.float()
                beta_means.append(beta_float.mean().item())
                beta_mins.append(beta_float.min().item())
                beta_maxs.append(beta_float.max().item())

            if symbol_cont_map is not None:
                symbol_cont_sums.append(symbol_cont_map.float().sum().item())

            if symbol_discrete_map is not None:
                symbol_discrete_float = symbol_discrete_map.float()
                symbol_discrete_sum = symbol_discrete_float.sum().item()
                symbol_discrete_sums.append(symbol_discrete_sum)
                budget_gaps.append(float(target_budget) - symbol_discrete_sum)
                symbol_discrete_mean = symbol_discrete_float.mean().clamp_min(1e-6)
                allocation_cvs.append(
                    (symbol_discrete_float.std() / symbol_discrete_mean).item()
                )

            if utility_mod is not None:
                utility_mod_means.append(utility_mod.float().mean().item())
                utility_mod_stds.append(utility_mod.float().std().item())

            if torch.is_tensor(latent_refine_loss):
                latent_refine_losses.append(latent_refine_loss.detach().float().mean().item())
            if torch.is_tensor(latent_refine_gate):
                gate_float = latent_refine_gate.float()
                latent_refine_gate_means.append(gate_float.mean().item())
                latent_refine_gate_stds.append(gate_float.std().item())
            if torch.is_tensor(latent_refine_delta):
                latent_refine_delta_l1s.append(latent_refine_delta.float().abs().mean().item())

            if s_masked is not None and mask_BCHW is not None:
                active = mask_BCHW.bool()
                channel_latent_active_ratios.append(active.float().mean().item())
                if bool(active.any()):
                    channel_latent_power_means.append(
                        s_masked.float().masked_select(active).pow(2).mean().item()
                    )

            if transmission_score is not None and entropy_map is not None:
                corr = _safe_corr(transmission_score, entropy_map)
                if corr is not None:
                    score_entropy_corrs.append(corr)

            if transmission_score is not None and sensitivity_map is not None:
                corr = _safe_corr(transmission_score, sensitivity_map)
                if corr is not None:
                    score_sensitivity_corrs.append(corr)

            if transmission_score is not None and fragility_map is not None:
                corr = _safe_corr(transmission_score, fragility_map)
                if corr is not None:
                    score_fragility_corrs.append(corr)

            if transmission_score is not None and symbol_discrete_map is not None:
                corr = _safe_corr(transmission_score, symbol_discrete_map)
                if corr is not None:
                    score_rate_corrs.append(corr)
                top_ratio = _top_budget_ratio(transmission_score, symbol_discrete_map)
                if top_ratio is not None:
                    top10pct_budget_ratios.append(top_ratio)
                score_flat = transmission_score.float().flatten()
                rate_flat = symbol_discrete_map.float().flatten()
                snr_allocation_fingerprints.append(
                    {
                        "snr": float(eval_snr) if eval_snr is not None else None,
                        "score_mean": float(score_flat.mean().item()),
                        "score_std": float(score_flat.std().item()),
                        "rate_mean": float(rate_flat.mean().item()),
                        "rate_std": float(rate_flat.std().item()),
                    }
                )

            if entropy_map is not None and symbol_discrete_map is not None:
                corr = _safe_corr(entropy_map, symbol_discrete_map)
                if corr is not None:
                    entropy_rate_corrs.append(corr)

            if sensitivity_map is not None and symbol_discrete_map is not None:
                corr = _safe_corr(sensitivity_map, symbol_discrete_map)
                if corr is not None:
                    sensitivity_rate_corrs.append(corr)

            if fragility_map is not None and symbol_discrete_map is not None:
                corr = _safe_corr(fragility_map, symbol_discrete_map)
                if corr is not None:
                    fragility_rate_corrs.append(corr)

            if batch_index == 0 and int(diagnose_topk) > 0:
                token_diag = _format_token_diagnostics(
                    transmission_score,
                    entropy_map,
                    sensitivity_map,
                    fragility_map,
                    symbol_cont_map,
                    symbol_discrete_map,
                    indexes,
                    int(diagnose_topk),
                )
                if token_diag:
                    logger.info(token_diag)

            batch_index_histogram = []
            batch_avg_index = 0.0
            if indexes is not None:
                indexes_cpu = indexes.detach().view(-1).long().cpu()
                batch_avg_index = indexes_cpu.float().mean().item()
                avg_indexes.append(batch_avg_index)
                hist = torch.bincount(
                    indexes_cpu,
                    minlength=len(getattr(config, "multiple_rate", [])),
                )
                batch_index_histogram = hist.tolist()
                index_histogram = hist if index_histogram is None else index_histogram + hist

            if collect_per_image_stats:
                score_mean, score_std = _safe_mean_std(transmission_score)
                entropy_mean, entropy_std = _safe_mean_std(entropy_map)
                sensitivity_mean, sensitivity_std = _safe_mean_std(sensitivity_map)
                fragility_mean, fragility_std = _safe_mean_std(fragility_map)
                alpha_mean, _ = _safe_mean_std(alpha)
                beta_mean, _ = _safe_mean_std(beta)
                symbol_cont_sum = (
                    float(symbol_cont_map.detach().float().sum().item())
                    if symbol_cont_map is not None
                    else 0.0
                )
                symbol_discrete_sum = (
                    float(symbol_discrete_map.detach().float().sum().item())
                    if symbol_discrete_map is not None
                    else 0.0
                )
                utility_mod_mean, utility_mod_std = _safe_mean_std(utility_mod)
                latent_refine_gate_mean, latent_refine_gate_std = _safe_mean_std(latent_refine_gate)
                latent_refine_delta_l1 = (
                    float(latent_refine_delta.detach().float().abs().mean().item())
                    if torch.is_tensor(latent_refine_delta)
                    else 0.0
                )
                latent_refine_loss_value = (
                    float(latent_refine_loss.detach().float().mean().item())
                    if torch.is_tensor(latent_refine_loss)
                    else 0.0
                )
                active_ratio = 0.0
                channel_power = 0.0
                if s_masked is not None and mask_BCHW is not None:
                    active = mask_BCHW.bool()
                    active_ratio = float(active.float().mean().item())
                    if bool(active.any()):
                        channel_power = float(
                            s_masked.float().masked_select(active).pow(2).mean().item()
                        )

                image_stats = {
                    "image_index": int(batch_index),
                    "snr": float(eval_snr) if eval_snr is not None else None,
                    "target_cbr": float(eval_cbr),
                    "target_cbr_y": float(target_cbr_y_tensor.detach().cpu().item()) if torch.is_tensor(target_cbr_y_tensor) else 0.0,
                    "target_budget": int(target_budget),
                    "psnr_ntscc": float(psnr_jscc_val),
                    "psnr_ntc": float(psnr_val),
                    "bpp_y": float(bpp_y.item()),
                    "bpp_z": float(bpp_z.item()),
                    "actual_cbr": float(cbr_val),
                    "actual_cbr_total": float(cbr_val),
                    "actual_cbr_y": float(cbr_y_val),
                    "actual_cbr_z": float(cbr_z_val),
                    "avg_index": float(batch_avg_index),
                    "index_histogram": batch_index_histogram,
                    "transmission_score_mean": score_mean,
                    "transmission_score_std": score_std,
                    "entropy_mean": entropy_mean,
                    "entropy_std": entropy_std,
                    "sensitivity_mean": sensitivity_mean,
                    "sensitivity_std": sensitivity_std,
                    "fragility_mean": fragility_mean,
                    "fragility_std": fragility_std,
                    "alpha_mean": alpha_mean,
                    "beta_mean": beta_mean,
                    "symbol_cont_sum": symbol_cont_sum,
                    "symbol_discrete_sum": symbol_discrete_sum,
                    "budget_gap": float(target_budget) - symbol_discrete_sum,
                    "utility_mod_mean": utility_mod_mean,
                    "utility_mod_std": utility_mod_std,
                    "latent_refine_loss": latent_refine_loss_value,
                    "latent_refine_gate_mean": latent_refine_gate_mean,
                    "latent_refine_gate_std": latent_refine_gate_std,
                    "latent_refine_delta_l1": latent_refine_delta_l1,
                    "channel_latent_power_mean": channel_power,
                    "channel_latent_active_ratio": active_ratio,
                    "score_entropy_corr": _safe_corr(transmission_score, entropy_map),
                    "score_rate_corr": _safe_corr(transmission_score, symbol_discrete_map),
                    "entropy_rate_corr": _safe_corr(entropy_map, symbol_discrete_map),
                }
                image_stats.update(optional_quality_values)
                per_image_stats.append(image_stats)

        actual_cbr_mean = _mean_or_zero(cbr_values)
        actual_cbr_max = max(cbr_values) if len(cbr_values) > 0 else 0.0
        actual_cbr_y_mean = _mean_or_zero(cbr_y_values)
        actual_cbr_z_mean = _mean_or_zero(cbr_z_values)
        actual_cbr_y_max = max(cbr_y_values) if len(cbr_y_values) > 0 else 0.0
        actual_cbr_z_max = max(cbr_z_values) if len(cbr_z_values) > 0 else 0.0
        index_histogram_list = (
            index_histogram.tolist() if index_histogram is not None else []
        )

        metrics = {
            "snr": eval_snr,
            "target_cbr": float(eval_cbr) if eval_cbr is not None else 0.0,
            "target_cbr_y": float(target_cbr_y_tensor.detach().cpu().item()) if torch.is_tensor(target_cbr_y_tensor) else 0.0,
            "target_budget": int(target_budget),
            "psnr_ntscc": float(psnr_jsccs.avg),
            "psnr_ntc": float(psnrs.avg),
            "loss": float(losses.avg),
            "bpp_y": float(bpp_ys.avg),
            "bpp_z": float(bpp_zs.avg),
            "actual_cbr_mean": actual_cbr_mean,
            "actual_cbr_max": float(actual_cbr_max),
            "actual_cbr_y_mean": float(actual_cbr_y_mean),
            "actual_cbr_y_max": float(actual_cbr_y_max),
            "actual_cbr_z_mean": float(actual_cbr_z_mean),
            "actual_cbr_z_max": float(actual_cbr_z_max),
            "avg_index": _mean_or_zero(avg_indexes),
            "index_histogram": index_histogram_list,
            "transmission_score_mean": _mean_or_zero(score_means),
            "transmission_score_std": _mean_or_zero(score_stds),
            "entropy_mean": _mean_or_zero(entropy_means),
            "entropy_std": _mean_or_zero(entropy_stds),
            "sensitivity_mean": _mean_or_zero(sensitivity_means),
            "sensitivity_std": _mean_or_zero(sensitivity_stds),
            "fragility_mean": _mean_or_zero(fragility_means),
            "fragility_std": _mean_or_zero(fragility_stds),
            "alpha_mean": _mean_or_zero(alpha_means),
            "alpha_min": _min_or_zero(alpha_mins),
            "alpha_max": _max_or_zero(alpha_maxs),
            "beta_mean": _mean_or_zero(beta_means),
            "beta_min": _min_or_zero(beta_mins),
            "beta_max": _max_or_zero(beta_maxs),
            "symbol_cont_sum": _mean_or_zero(symbol_cont_sums),
            "symbol_discrete_sum": _mean_or_zero(symbol_discrete_sums),
            "budget_gap": _mean_or_zero(budget_gaps),
            "utility_mod_mean": _mean_or_zero(utility_mod_means),
            "utility_mod_std": _mean_or_zero(utility_mod_stds),
            "latent_refine_loss": _mean_or_zero(latent_refine_losses),
            "latent_refine_gate_mean": _mean_or_zero(latent_refine_gate_means),
            "latent_refine_gate_std": _mean_or_zero(latent_refine_gate_stds),
            "latent_refine_delta_l1": _mean_or_zero(latent_refine_delta_l1s),
            "channel_latent_power_mean": _mean_or_zero(channel_latent_power_means),
            "channel_latent_active_ratio": _mean_or_zero(channel_latent_active_ratios),
            "score_entropy_corr": _mean_or_zero(score_entropy_corrs),
            "score_sensitivity_corr": _mean_or_zero(score_sensitivity_corrs),
            "score_fragility_corr": _mean_or_zero(score_fragility_corrs),
            "score_rate_corr": _mean_or_zero(score_rate_corrs),
            "entropy_rate_corr": _mean_or_zero(entropy_rate_corrs),
            "sensitivity_rate_corr": _mean_or_zero(sensitivity_rate_corrs),
            "fragility_rate_corr": _mean_or_zero(fragility_rate_corrs),
            "allocation_cv": _mean_or_zero(allocation_cvs),
            "top10pct_budget_ratio": _mean_or_zero(top10pct_budget_ratios),
            "snr_allocation_fingerprint": snr_allocation_fingerprints,
            "per_image_stats": per_image_stats,
            "elapsed": float(elapsed.avg),
        }
        metrics.update(_finalize_quality_metrics(quality_metric_state))

        log_parts = [
            f"Finish test at SNR {eval_snr} dB, TargetCBR={metrics['target_cbr']:.4f}!",
            f"Average PSNR={metrics['psnr_ntscc']:.3f} dB",
            f"PSNR_NTC={metrics['psnr_ntc']:.3f} dB",
        ]
        log_parts.extend(_format_optional_quality_metrics(metrics))
        log_parts.extend(
            [
                f"ActualCBRMean={metrics['actual_cbr_mean']:.6f}",
                f"ActualCBRMax={metrics['actual_cbr_max']:.6f}",
                f"CBRyMean/Max={metrics['actual_cbr_y_mean']:.6f}/{metrics['actual_cbr_y_max']:.6f}",
                f"CBRzMean/Max={metrics['actual_cbr_z_mean']:.6f}/{metrics['actual_cbr_z_max']:.6f}",
                f"TargetBudget={metrics['target_budget']}",
            ]
        )
        if bool(getattr(config, "verbose_diagnostics", False)):
            log_parts.extend(
                [
                    f"SymbolContSum={metrics['symbol_cont_sum']:.2f}",
                    f"SymbolDiscreteSum={metrics['symbol_discrete_sum']:.2f}",
                    f"BudgetGap={metrics['budget_gap']:.2f}",
                    f"AvgIndex={metrics['avg_index']:.3f}",
                    f"Alpha={metrics['alpha_mean']:.3f}[{metrics['alpha_min']:.3f},{metrics['alpha_max']:.3f}]",
                    f"Beta={metrics['beta_mean']:.3f}[{metrics['beta_min']:.3f},{metrics['beta_max']:.3f}]",
                    f"UtilityMod={metrics['utility_mod_mean']:.3f}/{metrics['utility_mod_std']:.3f}",
                    f"LatRef={metrics['latent_refine_loss']:.4f}/{metrics['latent_refine_gate_mean']:.4f}/{metrics['latent_refine_delta_l1']:.4f}",
                    f"ChannelLatentPower={metrics['channel_latent_power_mean']:.4f}",
                    f"ScoreEntropyCorr={metrics['score_entropy_corr']:.3f}",
                    f"ScoreSensCorr={metrics['score_sensitivity_corr']:.3f}",
                    f"ScoreFragCorr={metrics['score_fragility_corr']:.3f}",
                    f"ScoreRateCorr={metrics['score_rate_corr']:.3f}",
                    f"EntropyRateCorr={metrics['entropy_rate_corr']:.3f}",
                    f"SensRateCorr={metrics['sensitivity_rate_corr']:.3f}",
                    f"FragRateCorr={metrics['fragility_rate_corr']:.3f}",
                    f"AllocCV={metrics['allocation_cv']:.3f}",
                    f"Top10Budget={metrics['top10pct_budget_ratio']:.3f}",
                    f"IndexHistogram={metrics['index_histogram']}",
                ]
            )
        logger.info(", ".join(log_parts))

        return metrics


def parse_args(argv):
    parser = argparse.ArgumentParser()

    parser.add_argument("-p", "--phase", default="train", type=str)
    parser.add_argument(
        "--evidence-cbr-list",
        type=str,
        default="0.03125,0.05,0.0625",
    )
    parser.add_argument(
        "--evidence-max-images",
        type=int,
        default=0,
        help="Limit images for priority evidence debugging; 0 means full test set.",
    )
    parser.add_argument(
        "--max-params",
        type=int,
        default=38000000,
    )
    parser.add_argument("-e", "--epochs", default=30, type=int)

    parser.add_argument("--cuda", default=True, action="store_true")
    parser.add_argument("--gpu-id", type=str, default=2)

    parser.add_argument("--seed", type=float, default=1024)
    parser.add_argument("--name", default=datetime.now().strftime("%Y-%m-%d_%H_%M_%S"))

    parser.add_argument("--save_log", action="store_true", default=True)

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/PSNR_SNR=10_gaussian/ntscc_hyperprior_quality_4_psnr.pth",
        type=str,
    )

    parser.add_argument("--given-snr", type=float, default=None)
    parser.add_argument("--given-budget", type=float, default=1 / 16)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--variant", type=str, default="")
    parser.add_argument("--eval-snr-list", type=str, default="1,5,10,15")
    parser.add_argument(
        "--metrics",
        type=str,
        default="psnr",
        help="Comma-separated evaluation metrics: psnr,ssim,fid. Default: psnr.",
    )
    parser.add_argument("--train-snr-list", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--stage2-lr", type=float, default=None, help="Learning rate after switching to full end-to-end finetuning.")
    parser.add_argument("--train-lambda", type=float, default=None)
    parser.add_argument("--hyper-z-loss-weight", type=float, default=None)
    parser.add_argument("--use-side-info", action="store_true", default=False)
    parser.add_argument("--use-latent-refine", action="store_true", default=False)
    parser.add_argument("--latent-refine-hidden", type=int, default=64)
    parser.add_argument("--latent-refine-blocks", type=int, default=None)
    parser.add_argument("--latent-refine-loss-weight", type=float, default=None)
    parser.add_argument("--latent-refine-gate-min", type=float, default=None)
    parser.add_argument("--latent-refine-gate-max", type=float, default=None)
    parser.add_argument("--latent-refine-residual-scale", type=float, default=None)
    parser.add_argument("--alpha-min", type=float, default=None)
    parser.add_argument("--alpha-max", type=float, default=None)
    parser.add_argument("--tau-min", type=float, default=None)
    parser.add_argument("--tau-max", type=float, default=None)
    parser.add_argument("--soft-mask-tau", type=float, default=None)
    parser.add_argument("--snr-priority-strength", type=float, default=None)
    parser.add_argument("--cbr-priority-strength", type=float, default=None)
    parser.add_argument("--snr-loss-weights", type=str, default=None)
    parser.add_argument("--cbr-loss-weights", type=str, default=None)
    parser.add_argument("--single-cbr-train", action="store_true", default=False)
    parser.add_argument("--record-iteration", action="store_true", default=False)
    parser.add_argument("--diagnose-topk", type=int, default=0)
    parser.add_argument("--verbose-diagnostics", action="store_true", default=False)
    parser.add_argument("--channel-type", type=str, default="awgn", choices=("awgn", "rayleigh", "noiseless"))
    parser.add_argument("--paper-artifacts", action="store_true", default=False)
    parser.add_argument("--artifact-dir", type=str, default=None)
    parser.add_argument("--save-per-image-stats", action="store_true", default=False)
    parser.add_argument("--save-figures", action="store_true", default=False)
    parser.add_argument(
        "--context-mode",
        type=str,
        default="all",
        choices=("all", "single", "none", "learned"),
    )
    parser.add_argument(
        "--score-mode",
        type=str,
        default="full",
        choices=("full", "entropy_only"),
    )
    parser.add_argument("--no-score-snr", action="store_true", default=False)
    parser.add_argument("--no-jscc-snr", action="store_true", default=False)
    parser.add_argument("--per-image-channel", action="store_true", default=False)
    parser.add_argument("--jscc-snr-min", type=float, default=None)
    parser.add_argument("--jscc-snr-max", type=float, default=None)
    parser.add_argument(
        "--greedy-fill",
        type=str,
        default=None,
        choices=("on", "off"),
    )
    parser.add_argument("--cbr-choices", type=str, default=None)
    parser.add_argument("--rate-choices", type=str, default=None)

    return parser.parse_args(argv)


def parse_eval_snr_list(value):
    snrs = []
    for item in str(value).split(","):
        item = item.strip()
        if item:
            snrs.append(float(item))
    return snrs


def parse_snr_loss_weights(value):
    weights = {}
    if value is None or str(value).strip() == "":
        return weights
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("--snr-loss-weights entries must use SNR:weight format.")
        snr_str, weight_str = item.split(":", 1)
        weights[float(snr_str.strip())] = float(weight_str.strip())
    return weights


def parse_cbr_loss_weights(value):
    weights = {}
    if value is None or str(value).strip() == "":
        return weights
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("--cbr-loss-weights entries must use CBR:weight format.")
        cbr_str, weight_str = item.split(":", 1)
        weights[float(cbr_str.strip())] = float(weight_str.strip())
    return weights


def get_snr_loss_weight(snr_value):
    weights = getattr(config, "snr_loss_weights", {})
    if snr_value is None or not weights:
        return 1.0
    snr_float = float(snr_value)
    if snr_float in weights:
        return float(weights[snr_float])
    for key, value in weights.items():
        if abs(float(key) - snr_float) < 1e-6:
            return float(value)
    return 1.0


def get_cbr_loss_weight(cbr_value):
    weights = getattr(config, "cbr_loss_weights", {})
    if cbr_value is None or not weights:
        return 1.0
    cbr_float = float(cbr_value)
    if cbr_float in weights:
        return float(weights[cbr_float])
    for key, value in weights.items():
        if abs(float(key) - cbr_float) < 1e-6:
            return float(value)
    return 1.0


def apply_model_overrides(args, net, logger):
    if args.alpha_min is not None:
        net.transmission_score_head.alpha_min = float(args.alpha_min)
    if args.alpha_max is not None:
        net.transmission_score_head.alpha_max = float(args.alpha_max)
    if args.tau_min is not None:
        net.fe.rate_allocator.tau_min = float(args.tau_min)
    if args.tau_max is not None:
        net.fe.rate_allocator.tau_max = float(args.tau_max)
    if args.soft_mask_tau is not None:
        net.fe.soft_mask_tau = float(args.soft_mask_tau)
    if args.snr_priority_strength is not None:
        net.transmission_score_head.snr_priority_strength = float(args.snr_priority_strength)
    if args.cbr_priority_strength is not None:
        net.transmission_score_head.cbr_priority_strength = float(args.cbr_priority_strength)

    logger.info(
        "Model overrides: "
        f"alpha_min={net.transmission_score_head.alpha_min}, "
        f"alpha_max={net.transmission_score_head.alpha_max}, "
        f"tau_min={net.fe.rate_allocator.tau_min}, "
        f"tau_max={net.fe.rate_allocator.tau_max}, "
        f"soft_mask_tau={net.fe.soft_mask_tau}, "
        f"snr_priority_strength={getattr(net.transmission_score_head, 'snr_priority_strength', 0.0)}, "
        f"cbr_priority_strength={getattr(net.transmission_score_head, 'cbr_priority_strength', 0.0)}, "
        f"context_mode={getattr(net, 'context_mode', 'all')}, "
        f"score_mode={getattr(net.transmission_score_head, 'score_mode', 'full')}, "
        f"no_score_snr={getattr(net, 'no_score_snr', False)}, "
        f"no_jscc_snr={getattr(net, 'no_jscc_snr', False)}, "
        f"use_side_info={getattr(config, 'use_side_info', False)}, "
        f"use_latent_refine={getattr(config, 'use_latent_refine', False)}, "
        f"latent_refine_hidden={getattr(config, 'latent_refine_hidden', 64)}, "
        f"latent_refine_blocks={getattr(config, 'latent_refine_blocks', 2)}, "
        f"latent_refine_loss_weight={getattr(config, 'latent_refine_loss_weight', 0.0)}, "
        f"latent_refine_gate_min={getattr(config, 'latent_refine_gate_min', 0.0)}, "
        f"latent_refine_gate_max={getattr(config, 'latent_refine_gate_max', 1.0)}, "
        f"lr={config.lr}"
    )


def build_run_context(args, net, stage1_epochs, train_cbr_mode):
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    if getattr(config, "snr_aware", False):
        if hasattr(config, "train_snr_list") and len(config.train_snr_list) > 0:
            train_snr_mode = "choices:" + ",".join(str(v) for v in config.train_snr_list)
        else:
            train_snr_mode = f"randint[{config.snr_min},{config.snr_max}]"
    else:
        train_snr_mode = f"fixed:{config.test_snr}"

    greedy_fill = None
    if hasattr(net, "fe") and hasattr(net.fe, "rate_allocator"):
        greedy_fill = bool(net.fe.rate_allocator.use_greedy_fill)

    return {
        "run_id": args.name,
        "variant": args.variant or args.name,
        "checkpoint": args.checkpoint,
        "visible_gpus": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "epochs": int(args.epochs),
        "seed": int(args.seed) if args.seed is not None else None,
        "train_snr_mode": train_snr_mode,
        "train_cbr_mode": train_cbr_mode,
        "greedy_fill": greedy_fill,
        "stage1_epochs": int(stage1_epochs),
        "lr": float(config.lr),
        "stage2_lr": None if getattr(args, "stage2_lr", None) is None else float(args.stage2_lr),
        "train_lambda": float(getattr(config, "train_lambda", 16.0)),
        "hyper_z_loss_weight": float(getattr(config, "hyper_z_loss_weight", 1.0)),
        "use_side_info": bool(getattr(config, "use_side_info", False)),
        "use_latent_refine": bool(getattr(config, "use_latent_refine", False)),
        "latent_refine_hidden": int(getattr(config, "latent_refine_hidden", 64)),
        "latent_refine_blocks": int(getattr(config, "latent_refine_blocks", 2)),
        "latent_refine_loss_weight": float(getattr(config, "latent_refine_loss_weight", 0.0)),
        "latent_refine_gate_min": float(getattr(config, "latent_refine_gate_min", 0.0)),
        "latent_refine_gate_max": float(getattr(config, "latent_refine_gate_max", 1.0)),
        "context_mode": str(getattr(config, "context_mode", "all")),
        "score_mode": str(getattr(config, "score_mode", "full")),
        "no_score_snr": bool(getattr(config, "no_score_snr", False)),
        "no_jscc_snr": bool(getattr(config, "no_jscc_snr", False)),
        "per_image_channel": bool(getattr(config, "per_image_channel", False)),
        "channel_type": str(getattr(config, "channel", {}).get("type", "awgn")),
        "jscc_snr_min": float(getattr(config, "jscc_snr_min", 0.0)),
        "jscc_snr_max": float(getattr(config, "jscc_snr_max", 20.0)),
        "cbr_choices": [float(v) for v in getattr(config, "cbr_choices", [])],
        "alpha_min": float(net.transmission_score_head.alpha_min),
        "alpha_max": float(net.transmission_score_head.alpha_max),
        "tau_min": float(net.fe.rate_allocator.tau_min),
        "tau_max": float(net.fe.rate_allocator.tau_max),
        "soft_mask_tau": float(net.fe.soft_mask_tau),
        "snr_priority_strength": float(getattr(net.transmission_score_head, "snr_priority_strength", 0.0)),
        "cbr_priority_strength": float(getattr(net.transmission_score_head, "cbr_priority_strength", 0.0)),
        "snr_loss_weights": {str(k): float(v) for k, v in getattr(config, "snr_loss_weights", {}).items()},
        "cbr_loss_weights": {str(k): float(v) for k, v in getattr(config, "cbr_loss_weights", {}).items()},
        "eval_metrics": list(getattr(config, "eval_metrics", ["psnr"])),
        "params_total": int(total_params),
        "params_trainable": int(trainable_params),
        "fixed_quality4_checkpoint": QUALITY4_CHECKPOINT,
        "fixed_quality4_start_satisfied": is_quality4_checkpoint(args.checkpoint),
    }


def format_metric_section(label, metrics):
    lines = [
        f"{label}:",
        f"  psnr_ntscc: {metrics.get('psnr_ntscc', 0.0):.4f}",
        f"  psnr_ntc: {metrics.get('psnr_ntc', 0.0):.4f}",
    ]
    if "ssim_ntscc" in metrics:
        lines.extend(
            [
                f"  ssim_ntscc: {metrics.get('ssim_ntscc', 0.0):.6f}",
                f"  ssim_ntc: {metrics.get('ssim_ntc', 0.0):.6f}",
            ]
        )
    if "fid_ntscc" in metrics:
        lines.extend(
            [
                f"  fid_ntscc: {metrics.get('fid_ntscc', 0.0):.4f}",
                f"  fid_ntc: {metrics.get('fid_ntc', 0.0):.4f}",
            ]
        )
    lines.extend(
        [
            f"  actual_cbr_mean: {metrics.get('actual_cbr_mean', 0.0):.6f}",
            f"  actual_cbr_max: {metrics.get('actual_cbr_max', 0.0):.6f}",
            f"  actual_cbr_y_mean/max: {metrics.get('actual_cbr_y_mean', 0.0):.6f}/{metrics.get('actual_cbr_y_max', 0.0):.6f}",
            f"  actual_cbr_z_mean/max: {metrics.get('actual_cbr_z_mean', 0.0):.6f}/{metrics.get('actual_cbr_z_max', 0.0):.6f}",
            f"  target_budget: {metrics.get('target_budget', 0)}",
            f"  avg_index: {metrics.get('avg_index', 0.0):.4f}",
            f"  index_histogram: {metrics.get('index_histogram', [])}",
            f"  score_mean/std: {metrics.get('transmission_score_mean', 0.0):.4f}/{metrics.get('transmission_score_std', 0.0):.4f}",
            f"  entropy_mean/std: {metrics.get('entropy_mean', 0.0):.4f}/{metrics.get('entropy_std', 0.0):.4f}",
            f"  sensitivity_mean/std: {metrics.get('sensitivity_mean', 0.0):.4f}/{metrics.get('sensitivity_std', 0.0):.4f}",
            f"  fragility_mean/std: {metrics.get('fragility_mean', 0.0):.4f}/{metrics.get('fragility_std', 0.0):.4f}",
            f"  alpha_mean/min/max: {metrics.get('alpha_mean', 0.0):.4f}/{metrics.get('alpha_min', 0.0):.4f}/{metrics.get('alpha_max', 0.0):.4f}",
            f"  beta_mean/min/max: {metrics.get('beta_mean', 0.0):.4f}/{metrics.get('beta_min', 0.0):.4f}/{metrics.get('beta_max', 0.0):.4f}",
            f"  symbol_cont_sum: {metrics.get('symbol_cont_sum', 0.0):.2f}",
            f"  symbol_discrete_sum: {metrics.get('symbol_discrete_sum', 0.0):.2f}",
            f"  budget_gap: {metrics.get('budget_gap', 0.0):.2f}",
            f"  utility_mod_mean/std: {metrics.get('utility_mod_mean', 0.0):.4f}/{metrics.get('utility_mod_std', 0.0):.4f}",
            f"  latent_refine_loss: {metrics.get('latent_refine_loss', 0.0):.6f}",
            f"  latent_refine_gate_mean/std: {metrics.get('latent_refine_gate_mean', 0.0):.6f}/{metrics.get('latent_refine_gate_std', 0.0):.6f}",
            f"  latent_refine_delta_l1: {metrics.get('latent_refine_delta_l1', 0.0):.6f}",
            f"  channel_latent_power_mean: {metrics.get('channel_latent_power_mean', 0.0):.4f}",
            f"  channel_latent_active_ratio: {metrics.get('channel_latent_active_ratio', 0.0):.6f}",
            f"  score_entropy_corr: {metrics.get('score_entropy_corr', 0.0):.4f}",
            f"  score_sensitivity_corr: {metrics.get('score_sensitivity_corr', 0.0):.4f}",
            f"  score_fragility_corr: {metrics.get('score_fragility_corr', 0.0):.4f}",
            f"  score_rate_corr: {metrics.get('score_rate_corr', 0.0):.4f}",
            f"  entropy_rate_corr: {metrics.get('entropy_rate_corr', 0.0):.4f}",
            f"  sensitivity_rate_corr: {metrics.get('sensitivity_rate_corr', 0.0):.4f}",
            f"  fragility_rate_corr: {metrics.get('fragility_rate_corr', 0.0):.4f}",
            f"  allocation_cv: {metrics.get('allocation_cv', 0.0):.4f}",
            f"  top10pct_budget_ratio: {metrics.get('top10pct_budget_ratio', 0.0):.4f}",
        ]
    )
    return "\n".join(lines)


def build_iteration_block(run_context, eval_metrics, artifacts=None):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    metric_by_snr = {float(m["snr"]): m for m in eval_metrics if m.get("snr") is not None}
    m1 = metric_by_snr.get(1.0, {})
    m10 = metric_by_snr.get(10.0, {})

    cbr_ok = (
        len(eval_metrics) > 0
        and all(m.get("actual_cbr_max", 1.0) <= 0.0625 for m in eval_metrics)
    )
    gpu_ok = str(run_context.get("visible_gpus", "")) in {"2", "3", "2,3"}
    epoch_ok = int(run_context.get("epochs", 0)) == 30
    psnr_ok = (
        bool(m1)
        and bool(m10)
        and m1.get("psnr_ntscc", 0.0) >= 29.0
        and m10.get("psnr_ntscc", 0.0) >= 34.0
    )
    params_ok = int(run_context.get("params_total", 10**18)) <= 38000000
    fixed_quality4_ok = bool(run_context.get("fixed_quality4_start_satisfied", False))
    overall_success = cbr_ok and gpu_ok and epoch_ok and psnr_ok and params_ok and fixed_quality4_ok

    failure_reasons = []
    if not cbr_ok:
        failure_reasons.append("CBR constraint not satisfied for one or more eval SNRs")
    if not gpu_ok:
        failure_reasons.append("GPU constraint not satisfied")
    if not epoch_ok:
        failure_reasons.append("epoch constraint not satisfied for main attempt")
    if not psnr_ok:
        failure_reasons.append("PSNR target not satisfied at 1dB and/or 10dB")
    if not params_ok:
        failure_reasons.append("parameter constraint not satisfied: params_total > 38M")
    if not fixed_quality4_ok:
        failure_reasons.append("fixed quality_4 checkpoint start not satisfied")

    lines = [
        f"### {now} / {run_context['run_id']}",
        "",
        f"variant: {run_context['variant']}",
        f"checkpoint: {run_context['checkpoint']}",
        f"visible_gpus: {run_context['visible_gpus']}",
        f"epochs: {run_context['epochs']}",
        f"seed: {run_context['seed']}",
        f"train_snr_mode: {run_context['train_snr_mode']}",
        f"train_cbr_mode: {run_context['train_cbr_mode']}",
        f"greedy_fill: {run_context['greedy_fill']}",
        f"stage1_epochs: {run_context['stage1_epochs']}",
        f"lr: {run_context['lr']}",
        f"train_lambda: {run_context.get('train_lambda', 16.0)}",
        f"use_side_info: {run_context['use_side_info']}",
        f"use_latent_refine: {run_context.get('use_latent_refine', False)}",
        f"latent_refine_hidden: {run_context.get('latent_refine_hidden', 64)}",
        f"latent_refine_blocks: {run_context.get('latent_refine_blocks', 2)}",
        f"latent_refine_loss_weight: {run_context.get('latent_refine_loss_weight', 0.0)}",
        f"latent_refine_gate_min: {run_context.get('latent_refine_gate_min', 0.0)}",
        f"latent_refine_gate_max: {run_context.get('latent_refine_gate_max', 1.0)}",
        f"context_mode: {run_context['context_mode']}",
        f"score_mode: {run_context['score_mode']}",
        f"no_score_snr: {run_context['no_score_snr']}",
        f"no_jscc_snr: {run_context['no_jscc_snr']}",
        f"per_image_channel: {run_context.get('per_image_channel', False)}",
        f"jscc_snr_min: {run_context.get('jscc_snr_min', 0.0)}",
        f"jscc_snr_max: {run_context.get('jscc_snr_max', 20.0)}",
        f"cbr_choices: {run_context['cbr_choices']}",
        f"alpha_min: {run_context['alpha_min']}",
        f"alpha_max: {run_context['alpha_max']}",
        f"tau_min: {run_context['tau_min']}",
        f"tau_max: {run_context['tau_max']}",
        f"soft_mask_tau: {run_context['soft_mask_tau']}",
        f"snr_priority_strength: {run_context.get('snr_priority_strength', 0.0)}",
        f"cbr_priority_strength: {run_context.get('cbr_priority_strength', 0.0)}",
        f"snr_loss_weights: {run_context.get('snr_loss_weights', {})}",
        f"cbr_loss_weights: {run_context.get('cbr_loss_weights', {})}",
        f"eval_metrics: {run_context.get('eval_metrics', ['psnr'])}",
        f"mid_context: {run_context['context_mode']}",
        f"params_total: {run_context['params_total']}",
        f"params_trainable: {run_context['params_trainable']}",
        f"params_constraint_satisfied: {params_ok}",
        f"fixed_quality4_checkpoint: {run_context.get('fixed_quality4_checkpoint', '')}",
        f"fixed_quality4_start_satisfied: {fixed_quality4_ok}",
        "",
    ]

    for snr_value in sorted(metric_by_snr.keys()):
        label = f"SNR={snr_value:g}dB"
        lines.extend([format_metric_section(label, metric_by_snr[snr_value]), ""])

    if artifacts:
        artifact_dir = _format_artifact_path(artifacts.get("artifact_dir"))
        lines.extend([f"paper_artifacts_dir: {artifact_dir}", "paper_artifacts:"])
        for key in (
            "metrics_summary_json",
            "metrics_summary_csv",
            "per_image_stats_csv",
            "index_histogram_csv",
        ):
            if artifacts.get(key):
                lines.append(f"  {key}: {_format_artifact_path(artifacts[key])}")
        figures = artifacts.get("figures", [])
        if figures:
            lines.append(
                "  figures: "
                + ", ".join(os.path.basename(path) for path in figures)
            )
        lines.append("")

    lines.extend(
        [
            f"CBR constraint satisfied: {cbr_ok}",
            f"GPU constraint satisfied: {gpu_ok}",
            f"epoch constraint satisfied: {epoch_ok}",
            f"fixed quality_4 start satisfied: {fixed_quality4_ok}",
            f"overall_success: {overall_success}",
            "",
            f"Main conclusion: {'success' if overall_success else 'partial/failed iteration'}",
            f"Failure reason if any: {'; '.join(failure_reasons) if failure_reasons else 'none'}",
            "Next action: compare with previous iteration and choose next ablation.",
            "",
        ]
    )
    return "\n".join(lines)


def _json_ready(value):
    if torch.is_tensor(value):
        return _json_ready(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _flatten_metric_for_csv(metric):
    row = {}
    for key, value in metric.items():
        if key in {"per_image_stats", "snr_allocation_fingerprint"}:
            continue
        if isinstance(value, (list, tuple, dict)):
            row[key] = json.dumps(_json_ready(value), ensure_ascii=False)
        else:
            row[key] = _json_ready(value)
    return row


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def resolve_paper_artifact_dir(workdir, args):
    if not getattr(args, "paper_artifacts", False):
        return None
    if args.artifact_dir:
        artifact_dir = args.artifact_dir
        if not os.path.isabs(artifact_dir):
            artifact_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), artifact_dir)
    else:
        artifact_dir = os.path.join(workdir, "paper_artifacts")
    os.makedirs(artifact_dir, exist_ok=True)
    return artifact_dir


def save_metrics_summary_json(path, run_context, eval_metrics):
    payload = {
        "run_context": run_context,
        "eval_metrics": [
            {key: value for key, value in metric.items() if key != "per_image_stats"}
            for metric in eval_metrics
        ],
        "per_image_stats": [
            row
            for metric in eval_metrics
            for row in metric.get("per_image_stats", [])
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_ready(payload), f, indent=2, ensure_ascii=False)


def save_metrics_summary_csv(path, eval_metrics):
    _write_csv(path, [_flatten_metric_for_csv(metric) for metric in eval_metrics])


def save_per_image_stats_csv(path, eval_metrics):
    rows = []
    for metric in eval_metrics:
        for row in metric.get("per_image_stats", []):
            csv_row = dict(row)
            if isinstance(csv_row.get("index_histogram"), (list, tuple)):
                csv_row["index_histogram"] = json.dumps(csv_row["index_histogram"])
            rows.append(csv_row)
    _write_csv(path, rows)


def save_index_histogram_csv(path, eval_metrics):
    rows = []
    for metric in eval_metrics:
        row = {"snr": metric.get("snr")}
        for index, count in enumerate(metric.get("index_histogram", [])):
            row[f"rate_index_{index}"] = int(count)
        rows.append(row)
    _write_csv(path, rows)


def _save_current_figure(fig, artifact_dir, stem):
    paths = []
    for ext in ("pdf", "png"):
        path = os.path.join(artifact_dir, f"{stem}.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=300)
        paths.append(path)
    return paths


def save_paper_figures(artifact_dir, eval_metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = sorted(
        [m for m in eval_metrics if m.get("snr") is not None],
        key=lambda m: float(m.get("snr")),
    )
    if not metrics:
        return []

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    snrs = [float(m.get("snr")) for m in metrics]
    generated = []

    fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=300)
    ax.plot(snrs, [m.get("psnr_ntscc", 0.0) for m in metrics], marker="o", label="NTSCC-Hyperprior-SNR")
    ax.plot(snrs, [m.get("psnr_ntc", 0.0) for m in metrics], marker="s", label="NTC reconstruction")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Kodak PSNR under fixed CBR")
    ax.set_xticks(snrs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    generated.extend(_save_current_figure(fig, artifact_dir, "psnr_vs_snr"))
    plt.close(fig)

    if any("ssim_ntscc" in m for m in metrics):
        fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=300)
        ax.plot(snrs, [m.get("ssim_ntscc", 0.0) for m in metrics], marker="o", label="NTSCC-Hyperprior-SNR")
        ax.plot(snrs, [m.get("ssim_ntc", 0.0) for m in metrics], marker="s", label="NTC reconstruction")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("SSIM")
        ax.set_title("Kodak SSIM under fixed CBR")
        ax.set_xticks(snrs)
        ax.grid(True, alpha=0.3)
        ax.legend()
        generated.extend(_save_current_figure(fig, artifact_dir, "ssim_vs_snr"))
        plt.close(fig)

    if any("fid_ntscc" in m for m in metrics):
        fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=300)
        ax.plot(snrs, [m.get("fid_ntscc", 0.0) for m in metrics], marker="o", label="NTSCC-Hyperprior-SNR")
        ax.plot(snrs, [m.get("fid_ntc", 0.0) for m in metrics], marker="s", label="NTC reconstruction")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("FID")
        ax.set_title("Kodak FID under fixed CBR")
        ax.set_xticks(snrs)
        ax.grid(True, alpha=0.3)
        ax.legend()
        generated.extend(_save_current_figure(fig, artifact_dir, "fid_vs_snr"))
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=300)
    ax.plot(snrs, [m.get("actual_cbr_mean", 0.0) for m in metrics], marker="o", label="actual CBR mean")
    ax.plot(snrs, [m.get("actual_cbr_max", 0.0) for m in metrics], marker="s", label="actual CBR max")
    ax.axhline(0.0625, color="tab:red", linestyle="--", label="CBR constraint")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("CBR")
    ax.set_title("Strict CBR verification")
    ax.set_xticks(snrs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    generated.extend(_save_current_figure(fig, artifact_dir, "actual_cbr_vs_snr"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=300)
    ax.plot(snrs, [m.get("budget_gap", 0.0) for m in metrics], marker="o", label="target - discrete budget")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Budget gap")
    ax.set_title("Discrete budget utilization")
    ax.set_xticks(snrs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    generated.extend(_save_current_figure(fig, artifact_dir, "budget_gap_vs_snr"))
    plt.close(fig)

    max_hist_len = max(len(m.get("index_histogram", [])) for m in metrics)
    if max_hist_len > 0:
        hist = np.asarray(
            [
                list(m.get("index_histogram", []))
                + [0] * (max_hist_len - len(m.get("index_histogram", [])))
                for m in metrics
            ],
            dtype=np.float64,
        )
        fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=300)
        im = ax.imshow(hist, aspect="auto", cmap="viridis")
        ax.set_xlabel("Rate index")
        ax.set_ylabel("SNR (dB)")
        ax.set_title("Discrete rate-index histogram")
        ax.set_xticks(list(range(max_hist_len)))
        ax.set_yticks(list(range(len(snrs))))
        ax.set_yticklabels([f"{snr:g}" for snr in snrs])
        fig.colorbar(im, ax=ax, label="Token count")
        generated.extend(_save_current_figure(fig, artifact_dir, "index_histogram_by_snr"))
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=300)
    ax.plot(snrs, [m.get("score_rate_corr", 0.0) for m in metrics], marker="o", label="score-rate")
    ax.plot(snrs, [m.get("score_entropy_corr", 0.0) for m in metrics], marker="s", label="score-entropy")
    ax.plot(snrs, [m.get("entropy_rate_corr", 0.0) for m in metrics], marker="^", label="entropy-rate")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Correlation")
    ax.set_title("Utility and allocation correlations")
    ax.set_xticks(snrs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    generated.extend(_save_current_figure(fig, artifact_dir, "correlation_vs_snr"))
    plt.close(fig)

    return generated


def save_paper_artifacts(artifact_dir, run_context, eval_metrics, save_per_image=False, save_figures=False):
    if not artifact_dir:
        return {}
    artifacts = {
        "artifact_dir": artifact_dir,
        "metrics_summary_json": os.path.join(artifact_dir, "metrics_summary.json"),
        "metrics_summary_csv": os.path.join(artifact_dir, "metrics_summary.csv"),
        "index_histogram_csv": os.path.join(artifact_dir, "index_histogram_by_snr.csv"),
    }
    save_metrics_summary_json(artifacts["metrics_summary_json"], run_context, eval_metrics)
    save_metrics_summary_csv(artifacts["metrics_summary_csv"], eval_metrics)
    save_index_histogram_csv(artifacts["index_histogram_csv"], eval_metrics)

    if save_per_image:
        artifacts["per_image_stats_csv"] = os.path.join(artifact_dir, "per_image_stats.csv")
        save_per_image_stats_csv(artifacts["per_image_stats_csv"], eval_metrics)

    if save_figures:
        artifacts["figures"] = save_paper_figures(artifact_dir, eval_metrics)

    return artifacts


def _resolve_evidence_artifact_dir(workdir, args):
    artifact_dir = args.artifact_dir
    if artifact_dir:
        if not os.path.isabs(artifact_dir):
            artifact_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), artifact_dir)
    else:
        artifact_dir = os.path.join(workdir, "priority_evidence")
    os.makedirs(artifact_dir, exist_ok=True)
    return artifact_dir


def _set_evidence_mode(net, mode):
    net.priority_override_mode = None
    net.no_score_snr = False
    net.no_jscc_snr = False
    net.transmission_score_head.score_mode = "full"

    if mode == "full":
        return
    if mode == "entropy_only":
        net.transmission_score_head.score_mode = "entropy_only"
        return
    if mode == "shuffled":
        net.priority_override_mode = "shuffled"
        return
    if mode == "uniform":
        net.priority_override_mode = "uniform"
        return
    if mode == "no_score_snr":
        net.no_score_snr = True
        return
    if mode == "no_jscc_snr":
        net.no_jscc_snr = True
        return
    raise ValueError(f"Unsupported evidence mode: {mode}")


def _restore_evidence_mode(net, state):
    net.priority_override_mode = state["priority_override_mode"]
    net.no_score_snr = state["no_score_snr"]
    net.no_jscc_snr = state["no_jscc_snr"]
    net.transmission_score_head.score_mode = state["score_mode"]


def _capture_condition_tensors(net, test_loader, device, snr_value, cbr_value, mode, max_images=0):
    state = {
        "priority_override_mode": getattr(net, "priority_override_mode", None),
        "no_score_snr": bool(getattr(net, "no_score_snr", False)),
        "no_jscc_snr": bool(getattr(net, "no_jscc_snr", False)),
        "score_mode": getattr(net.transmission_score_head, "score_mode", "full"),
    }

    scores, allocations, indexes, masks, latents = [], [], [], [], []
    psnrs, actual_cbrs, active_ratios, latent_powers = [], [], [], []
    per_rate_power_values = {}
    target_budget = None

    try:
        _set_evidence_mode(net, mode)
        net.eval()
        with torch.no_grad():
            for image_index, input_images in enumerate(test_loader):
                if max_images and image_index >= max_images:
                    break

                torch.manual_seed(1234 + image_index)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(1234 + image_index)

                input_images = input_images.to(device)
                B, C, H, W = input_images.shape
                input_pad, padding = pad_to_multiple(input_images, multiple=64, mode="replicate")
                _, _, Hp, Wp = input_pad.shape
                snr = torch.full(
                    (B,),
                    float(snr_value),
                    device=input_pad.device,
                    dtype=input_pad.dtype,
                )
                target_budget = int(round(2.0 * float(cbr_value) * float(Hp * Wp * 3)))
                target_budget = max(1, target_budget)

                outputs = net(input_pad, snr=snr, target_cbr=float(cbr_value))
                cbr_total = outputs[4]
                x_hat_ntscc = crop_to_original(outputs[6], H, W)
                transmission_score = outputs[7]
                symbol_discrete_map = outputs[11]
                index_map = outputs[12]
                s_masked = outputs[20]
                mask_BCHW = outputs[21].bool()

                scores.append(transmission_score.detach().float().cpu().flatten())
                allocations.append(symbol_discrete_map.detach().float().cpu().flatten())
                indexes.append(index_map.detach().float().cpu().flatten())
                masks.append(mask_BCHW.detach().float().cpu().flatten())
                latents.append(s_masked.detach().float().cpu().flatten())

                psnr = CalcuPSNR_int(input_images, x_hat_ntscc).mean()
                psnrs.append(float(psnr.item() if torch.is_tensor(psnr) else psnr))
                actual_cbrs.append(float(cbr_total.item() if torch.is_tensor(cbr_total) else cbr_total))
                active_ratios.append(float(mask_BCHW.float().mean().item()))
                if bool(mask_BCHW.any()):
                    latent_powers.append(float(s_masked.float().masked_select(mask_BCHW).pow(2).mean().item()))

                Ht, Wt = mask_BCHW.shape[-2:]
                index_spatial = index_map.reshape(B, Ht, Wt)
                for rate_index in torch.unique(index_spatial.detach()).cpu().tolist():
                    token_mask = (index_spatial == int(rate_index)).unsqueeze(1).expand_as(mask_BCHW) & mask_BCHW
                    if not bool(token_mask.any()):
                        continue
                    values = s_masked.detach().float().masked_select(token_mask).pow(2).cpu()
                    per_rate_power_values.setdefault(str(int(rate_index)), []).append(values)
    finally:
        _restore_evidence_mode(net, state)

    per_rate_power_mean = {}
    per_rate_power_std = {}
    for key, chunks in per_rate_power_values.items():
        values = torch.cat(chunks)
        per_rate_power_mean[key] = float(values.mean().item())
        per_rate_power_std[key] = float(values.std().item()) if values.numel() > 1 else 0.0

    tensors = {
        "score": torch.cat(scores) if scores else torch.empty(0),
        "allocation": torch.cat(allocations) if allocations else torch.empty(0),
        "indexes": torch.cat(indexes) if indexes else torch.empty(0),
        "mask": torch.cat(masks) if masks else torch.empty(0),
        "latent": torch.cat(latents) if latents else torch.empty(0),
    }
    summary = {
        "mode": mode,
        "snr": float(snr_value),
        "target_cbr": float(cbr_value),
        "target_budget": int(target_budget or 0),
        "images": int(len(psnrs)),
        "psnr_ntscc": _mean_or_zero(psnrs),
        "actual_cbr_mean": _mean_or_zero(actual_cbrs),
        "actual_cbr_max": _max_or_zero(actual_cbrs),
        "channel_latent_power_mean": _mean_or_zero(latent_powers),
        "channel_latent_active_ratio": _mean_or_zero(active_ratios),
        "score_mean": float(tensors["score"].mean().item()) if tensors["score"].numel() else 0.0,
        "score_std": float(tensors["score"].std().item()) if tensors["score"].numel() > 1 else 0.0,
        "allocation_mean": float(tensors["allocation"].mean().item()) if tensors["allocation"].numel() else 0.0,
        "allocation_sum": float(tensors["allocation"].sum().item()) if tensors["allocation"].numel() else 0.0,
        "per_rate_power_mean": per_rate_power_mean,
        "per_rate_power_std": per_rate_power_std,
    }
    return tensors, summary


def _condition_pair_row(kind, ref_key, cmp_key, ref_tensors, cmp_tensors):
    return {
        "kind": kind,
        "reference": ref_key,
        "comparison": cmp_key,
        "score_delta_l2": _tensor_delta_l2(ref_tensors["score"], cmp_tensors["score"]),
        "score_rank_spearman": _safe_spearman(ref_tensors["score"], cmp_tensors["score"]),
        "allocation_delta_l1": _tensor_delta_l1(ref_tensors["allocation"], cmp_tensors["allocation"]),
        "allocation_rank_spearman": _safe_spearman(ref_tensors["allocation"], cmp_tensors["allocation"]),
        "jaccard_top10_priority": _topk_jaccard(ref_tensors["score"], cmp_tensors["score"]),
        "mask_delta_l1": _tensor_delta_l1(ref_tensors["mask"], cmp_tensors["mask"]),
        "index_delta_l1": _tensor_delta_l1(ref_tensors["indexes"], cmp_tensors["indexes"]),
        "channel_latent_delta_l2": _tensor_delta_l2(ref_tensors["latent"], cmp_tensors["latent"]),
        "channel_latent_cosine": _tensor_cosine(ref_tensors["latent"], cmp_tensors["latent"]),
    }


def run_priority_evidence(net, test_loader, logger, device, eval_snrs, eval_cbrs, args, run_context):
    total_params = int(sum(p.numel() for p in net.parameters()))
    params_ok = total_params <= int(args.max_params)
    max_images = int(getattr(args, "evidence_max_images", 0) or 0)

    logger.info(
        "Priority evidence params check: "
        f"params_total={total_params}, max_params={int(args.max_params)}, params_ok={params_ok}"
    )

    condition_cache = {}
    condition_rows = []
    pair_rows = []

    for cbr_value in eval_cbrs:
        for snr_value in eval_snrs:
            key = f"full|snr={float(snr_value):g}|cbr={float(cbr_value):g}"
            tensors, summary = _capture_condition_tensors(
                net,
                test_loader,
                device,
                snr_value=snr_value,
                cbr_value=cbr_value,
                mode="full",
                max_images=max_images,
            )
            condition_cache[key] = tensors
            condition_rows.append(summary)
            logger.info(
                f"Evidence full condition {key}: "
                f"PSNR={summary['psnr_ntscc']:.3f}, "
                f"actual_cbr_max={summary['actual_cbr_max']:.6f}, "
                f"allocation_sum={summary['allocation_sum']:.2f}"
            )

    primary_cbr = float(getattr(config, "target_cbr", 0.0625))
    if primary_cbr not in [float(v) for v in eval_cbrs]:
        primary_cbr = float(eval_cbrs[-1])
    primary_snr = 10.0 if 10.0 in [float(v) for v in eval_snrs] else float(eval_snrs[0])

    for i, snr_a in enumerate(eval_snrs):
        for snr_b in eval_snrs[i + 1 :]:
            key_a = f"full|snr={float(snr_a):g}|cbr={primary_cbr:g}"
            key_b = f"full|snr={float(snr_b):g}|cbr={primary_cbr:g}"
            pair_rows.append(_condition_pair_row("snr_sensitivity", key_a, key_b, condition_cache[key_a], condition_cache[key_b]))

    for i, cbr_a in enumerate(eval_cbrs):
        for cbr_b in eval_cbrs[i + 1 :]:
            key_a = f"full|snr={primary_snr:g}|cbr={float(cbr_a):g}"
            key_b = f"full|snr={primary_snr:g}|cbr={float(cbr_b):g}"
            pair_rows.append(_condition_pair_row("cbr_sensitivity", key_a, key_b, condition_cache[key_a], condition_cache[key_b]))

    intervention_rows = []
    full_key = f"full|snr={primary_snr:g}|cbr={primary_cbr:g}"
    full_tensors = condition_cache[full_key]
    for mode in ("entropy_only", "shuffled", "uniform", "no_score_snr", "no_jscc_snr"):
        tensors, summary = _capture_condition_tensors(
            net,
            test_loader,
            device,
            snr_value=primary_snr,
            cbr_value=primary_cbr,
            mode=mode,
            max_images=max_images,
        )
        condition_rows.append(summary)
        row = _condition_pair_row("intervention", full_key, f"{mode}|snr={primary_snr:g}|cbr={primary_cbr:g}", full_tensors, tensors)
        row.update(
            {
                "mode": mode,
                "psnr_ntscc": summary["psnr_ntscc"],
                "psnr_delta_vs_full": summary["psnr_ntscc"] - next(
                    r["psnr_ntscc"] for r in condition_rows if r["mode"] == "full" and r["snr"] == primary_snr and r["target_cbr"] == primary_cbr
                ),
                "actual_cbr_max": summary["actual_cbr_max"],
                "channel_latent_power_mean": summary["channel_latent_power_mean"],
                "channel_latent_active_ratio": summary["channel_latent_active_ratio"],
                "per_rate_power_mean": summary["per_rate_power_mean"],
                "per_rate_power_std": summary["per_rate_power_std"],
            }
        )
        intervention_rows.append(row)

    artifact_dir = _resolve_evidence_artifact_dir(os.path.join("history", args.name), args)
    summary = {
        "run_context": run_context,
        "params_total": total_params,
        "max_params": int(args.max_params),
        "params_constraint_satisfied": bool(params_ok),
        "eval_snrs": [float(v) for v in eval_snrs],
        "eval_cbrs": [float(v) for v in eval_cbrs],
        "primary_snr": float(primary_snr),
        "primary_cbr": float(primary_cbr),
        "condition_summaries": condition_rows,
        "condition_pair_evidence": pair_rows,
        "intervention_evidence": intervention_rows,
    }

    summary_json = os.path.join(artifact_dir, "priority_evidence_summary.json")
    condition_csv = os.path.join(artifact_dir, "priority_condition_summaries.csv")
    pair_csv = os.path.join(artifact_dir, "priority_condition_pairs.csv")
    intervention_csv = os.path.join(artifact_dir, "priority_interventions.csv")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(_json_ready(summary), f, indent=2, ensure_ascii=False)
    _write_csv(condition_csv, condition_rows)
    _write_csv(pair_csv, pair_rows)
    _write_csv(intervention_csv, intervention_rows)

    artifacts = {
        "artifact_dir": artifact_dir,
        "summary_json": summary_json,
        "condition_csv": condition_csv,
        "pair_csv": pair_csv,
        "intervention_csv": intervention_csv,
    }
    logger.info(f"Priority evidence artifacts saved to {_format_artifact_path(artifact_dir)}")
    return summary, artifacts


def run_core_evaluation(
    net,
    test_loader,
    logger,
    device,
    eval_snrs,
    test_cbr,
    diagnose_topk=0,
    collect_per_image_stats=False,
):
    metrics = []
    for snr_index, snr_value in enumerate(eval_snrs):
        metric = test(
            net,
            test_loader,
            logger,
            device,
            test_snr=snr_value,
            test_cbr=test_cbr,
            diagnose_topk=diagnose_topk if snr_index == 0 else 0,
            collect_per_image_stats=collect_per_image_stats,
        )
        metrics.append(metric)
    return metrics


def append_iteration_to_claude_md(block):
    claude_md = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CLAUDE.md")
    with open(claude_md, "a", encoding="utf-8") as f:
        f.write("\n" + block)


def main(argv):
    args = parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(int(args.seed))
        random.seed(int(args.seed))
        np.random.seed(int(args.seed))

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    if args.cuda and str(args.gpu_id) not in {"2", "3"}:
        raise ValueError("GPU constraint violated: only --gpu-id 2 or --gpu-id 3 is allowed.")

    if args.phase == "train" and not is_quality4_checkpoint(args.checkpoint):
        raise ValueError(
            "Training iterations must start from the fixed quality_4 checkpoint. "
            f"Got: {resolve_checkpoint_path(args.checkpoint)}. "
            f"Expected: {QUALITY4_CHECKPOINT}."
        )

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    config.device = device

    if args.given_snr is not None:
        config.test_snr = args.given_snr
    else:
        config.test_snr = config.channel["chan_param"]

    if args.given_budget is not None:
        config.target_cbr = args.given_budget

    if args.lr is not None:
        config.lr = float(args.lr)

    if args.train_lambda is not None:
        config.train_lambda = float(args.train_lambda)
    if args.hyper_z_loss_weight is not None:
        config.hyper_z_loss_weight = float(args.hyper_z_loss_weight)

    if args.use_side_info:
        config.use_side_info = True

    config.use_latent_refine = bool(args.use_latent_refine)
    if args.latent_refine_hidden is not None:
        config.latent_refine_hidden = int(args.latent_refine_hidden)
    if args.latent_refine_blocks is not None:
        config.latent_refine_blocks = int(args.latent_refine_blocks)
    if args.latent_refine_loss_weight is not None:
        config.latent_refine_loss_weight = float(args.latent_refine_loss_weight)
    if args.latent_refine_gate_min is not None:
        config.latent_refine_gate_min = float(args.latent_refine_gate_min)
    if args.latent_refine_gate_max is not None:
        config.latent_refine_gate_max = float(args.latent_refine_gate_max)
    if args.latent_refine_residual_scale is not None:
        config.latent_refine_residual_scale = float(args.latent_refine_residual_scale)

    config.context_mode = args.context_mode
    config.score_mode = args.score_mode
    config.no_score_snr = bool(args.no_score_snr)
    config.no_jscc_snr = bool(args.no_jscc_snr)
    config.per_image_channel = bool(args.per_image_channel)
    config.verbose_diagnostics = bool(args.verbose_diagnostics)
    config.channel["type"] = args.channel_type
    if args.jscc_snr_min is not None:
        config.jscc_snr_min = float(args.jscc_snr_min)
    if args.jscc_snr_max is not None:
        config.jscc_snr_max = float(args.jscc_snr_max)

    if args.greedy_fill is not None:
        config.my_priority_greedy_fill = args.greedy_fill == "on"

    if args.cbr_choices is not None:
        parsed_cbr_choices = parse_eval_snr_list(args.cbr_choices)
        if len(parsed_cbr_choices) == 0:
            raise ValueError("--cbr-choices must contain at least one value.")
        config.cbr_choices = parsed_cbr_choices

    if args.rate_choices is not None:
        parsed_rate_choices = [int(round(v)) for v in parse_eval_snr_list(args.rate_choices)]
        if len(parsed_rate_choices) == 0:
            raise ValueError("--rate-choices must contain at least one value.")
        config.multiple_rate = parsed_rate_choices
        config.fe_kwargs["rate_choice"] = parsed_rate_choices
        config.fd_kwargs["rate_choice"] = parsed_rate_choices

    if args.train_snr_list is not None:
        config.train_snr_list = parse_eval_snr_list(args.train_snr_list)

    config.snr_loss_weights = parse_snr_loss_weights(args.snr_loss_weights)
    config.cbr_loss_weights = parse_cbr_loss_weights(args.cbr_loss_weights)
    config.eval_metrics = parse_metrics(args.metrics)

    if args.single_cbr_train:
        config.cbr_choices = [float(config.target_cbr)]
        train_cbr_mode = f"single:{float(config.target_cbr):.6f}"
    elif hasattr(config, "cbr_choices"):
        train_cbr_mode = "choices:" + ",".join(f"{float(v):.6f}" for v in config.cbr_choices)
    else:
        train_cbr_mode = f"target:{float(getattr(config, 'target_cbr', 1 / 16)):.6f}"

    workdir, logger = logger_configuration(
        args.name,
        phase=args.phase,
        save_log=args.save_log,
    )

    config.logger = logger
    logger.info(config.__dict__)

    net = NTSCC_Hyperprior_SNR(config).to(device)
    apply_model_overrides(args, net, logger)

    if args.checkpoint is not None:
        load_weights(net, args.checkpoint)

    stage1_epochs = int(getattr(args, "stage1_epochs", 5))
    eval_snrs = parse_eval_snr_list(args.eval_snr_list)
    run_context = build_run_context(args, net, stage1_epochs, train_cbr_mode)
    artifact_dir = resolve_paper_artifact_dir(workdir, args)
    logger.info(f"Run context: {run_context}")

    if args.phase == "test":
        test_loader = get_test_loader(config)
        if args.paper_artifacts:
            metrics_list = run_core_evaluation(
                net,
                test_loader,
                logger,
                device,
                eval_snrs,
                test_cbr=config.target_cbr,
                diagnose_topk=args.diagnose_topk,
                collect_per_image_stats=args.save_per_image_stats,
            )
            artifacts = save_paper_artifacts(
                artifact_dir,
                run_context,
                metrics_list,
                save_per_image=args.save_per_image_stats,
                save_figures=args.save_figures,
            )
            logger.info(
                "Paper artifacts saved to "
                f"{_format_artifact_path(artifacts.get('artifact_dir'))}"
            )
        else:
            metrics_list = [
                test(
                    net,
                    test_loader,
                    logger,
                    device,
                    test_snr=config.test_snr,
                    test_cbr=config.target_cbr,
                    diagnose_topk=args.diagnose_topk,
                    collect_per_image_stats=args.save_per_image_stats,
                )
            ]
            artifacts = {}

        if args.record_iteration:
            block = build_iteration_block(run_context, metrics_list, artifacts=artifacts)
            logger.info("\n" + block)
            append_iteration_to_claude_md(block)

    elif args.phase == "priority_evidence":
        test_loader = get_test_loader(config)
        evidence_cbrs = parse_eval_snr_list(args.evidence_cbr_list)
        if len(evidence_cbrs) == 0:
            raise ValueError("--evidence-cbr-list must contain at least one CBR value.")
        evidence_summary, evidence_artifacts = run_priority_evidence(
            net,
            test_loader,
            logger,
            device,
            eval_snrs,
            evidence_cbrs,
            args,
            run_context,
        )
        logger.info(
            "Priority evidence summary: "
            f"params_total={evidence_summary['params_total']}, "
            f"max_params={evidence_summary['max_params']}, "
            f"params_constraint_satisfied={evidence_summary['params_constraint_satisfied']}"
        )
        logger.info(
            "Priority evidence files: "
            + ", ".join(
                f"{key}={_format_artifact_path(value)}"
                for key, value in evidence_artifacts.items()
                if key != "artifact_dir"
            )
        )

    elif args.phase == "train":
        train_loader, test_loader = get_loader(config)

        global global_step
        global best_psnr

        global_step = 0
        best_psnr = 0

        stage1_epochs = int(getattr(args, "stage1_epochs", 5))

        if stage1_epochs > 0:
            current_stage = 1
        else:
            current_stage = 2

        config.current_stage = current_stage

        set_train_stage(
            net,
            stage=current_stage,
            logger=logger,
        )

        run_context = build_run_context(args, net, stage1_epochs, train_cbr_mode)
        logger.info(f"Train run context after stage setup: {run_context}")

        optimizer_G, aux_optimizer = build_optimizers(net, config)

        lr_scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer_G,
            milestones=[4000, 4500],
            gamma=0.1,
        )

        steps_epoch = global_step // train_loader.__len__()

        for epoch in range(steps_epoch, args.epochs):
            # ------------------------------------------------------------
            # Switch Stage 1 -> Stage 2
            # ------------------------------------------------------------
            if current_stage == 1 and epoch >= stage1_epochs:
                current_stage = 2
                config.current_stage = current_stage

                set_train_stage(
                    net,
                    stage=current_stage,
                    logger=logger,
                )

                stage2_lr = args.stage2_lr if args.stage2_lr is not None else config.lr
                optimizer_G, aux_optimizer = build_optimizers(net, config, lr=stage2_lr)

                lr_scheduler = optim.lr_scheduler.MultiStepLR(
                    optimizer_G,
                    milestones=[4000, 4500],
                    gamma=0.1,
                )

                logger.info(
                    f"Switched to Stage 2 at epoch {epoch}. Optimizers rebuilt with lr={stage2_lr}."
                )

            train_one_epoch(
                epoch,
                net,
                train_loader,
                optimizer_G,
                aux_optimizer,
                device,
                logger,
            )

            lr_scheduler.step()

            eval_metrics = test(
                net,
                test_loader,
                logger,
                device,
                test_cbr=config.target_cbr,
                diagnose_topk=args.diagnose_topk if epoch == steps_epoch else 0,
            )
            eval_psnr = eval_metrics["psnr_ntscc"]

            is_best = eval_psnr > best_psnr
            best_psnr = max(eval_psnr, best_psnr)

            if is_best:
                save_model(
                    net,
                    save_path=os.path.join(
                        workdir,
                        f"models/EP{epoch + 1:06d}_best.pth",
                    ),
                )

                if epoch >= 30:
                    logger.info("*" * 20)

                    for SNR in [1, 5, 10, 15]:
                        eval_metrics = test(
                            net,
                            test_loader,
                            logger,
                            device,
                            test_snr=SNR,
                            test_cbr=config.target_cbr,
                        )
                        logger.info(
                            f"PSNR: {eval_metrics['psnr_ntscc']:.3f} at SNR {SNR:2d} dB"
                        )

                    logger.info("*" * 20)

            if (epoch + 1) % 100 == 0:
                save_model(
                    net,
                    save_path=os.path.join(
                        workdir,
                        f"models/EP{epoch + 1:06d}.pth",
                    ),
                )

            if epoch >= 30 and (epoch + 1) % 10 == 0:
                logger.info("*" * 20)
                logger.info("Multi-SNR Testing")

                for SNR in [1, 5, 10, 15]:
                    eval_psnr = test(
                        net,
                        test_loader,
                        logger,
                        device,
                        test_snr=SNR,
                        test_cbr=config.target_cbr,
                    )
                    logger.info(f"PSNR: {eval_psnr:.3f} at SNR {SNR:2d} dB")

                logger.info("*" * 20)

        if args.record_iteration:
            logger.info("Final core SNR evaluation for iteration record")
            final_metrics = run_core_evaluation(
                net,
                test_loader,
                logger,
                device,
                eval_snrs,
                test_cbr=config.target_cbr,
                diagnose_topk=args.diagnose_topk,
                collect_per_image_stats=args.save_per_image_stats,
            )
            artifacts = save_paper_artifacts(
                artifact_dir,
                run_context,
                final_metrics,
                save_per_image=args.save_per_image_stats,
                save_figures=args.save_figures,
            )
            if artifacts:
                logger.info(
                    "Paper artifacts saved to "
                    f"{_format_artifact_path(artifacts.get('artifact_dir'))}"
                )

            block = build_iteration_block(run_context, final_metrics, artifacts=artifacts)
            logger.info("\n" + block)
            append_iteration_to_claude_md(block)


if __name__ == "__main__":
    main(sys.argv[1:])
