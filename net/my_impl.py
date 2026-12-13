import math
import numpy as np

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_

from compressai.ops import ste_round
from compressai.entropy_models import EntropyBottleneck, GaussianConditional

from utils import BCHW2BLN, BLN2BCHW
from channel.channel import Channel
from loss.distortion import Distortion
from layer.jscc_encoder import JSCCEncoder
from layer.jscc_decoder import JSCCDecoder
from layer.layers import Mlp, BasicLayerEnc, BasicLayerDec
from layer.analysis_transform import AnalysisTransform
from layer.synthesis_transform import SynthesisTransform


class NTC_Hyperprior(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ga = AnalysisTransform(**config.ga_kwargs)
        self.gs = SynthesisTransform(**config.gs_kwargs)
        self.ha = nn.Sequential(
            nn.Conv2d(256, 192, 3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(192, 192, 5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(192, 192, 5, stride=2, padding=2),
        )

        self.hs = nn.Sequential(
            nn.ConvTranspose2d(192, 256, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 384, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(384, 512, 3, stride=1, padding=1),
        )
        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GaussianConditional(None)
        self.distortion = Distortion(config)
        self.H = self.W = 0

    def update_resolution(self, H, W):
        if H != self.H or W != self.W:
            self.ga.update_resolution(H, W)
            self.gs.update_resolution(H // 16, W // 16)
            self.H = H
            self.W = W

    def forward(self, input_image, require_probs=False):
        B, C, H, W = input_image.shape
        self.update_resolution(H, W)
        y = self.ga(input_image)
        z = self.ha(y)
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_tmp = z - z_offset
        z_hat = ste_round(z_tmp) + z_offset

        gaussian_params = self.hs(z_hat)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)
        _, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)
        y_hat = ste_round(y - means_hat) + means_hat
        x_hat = self.gs(y_hat)
        mse_loss = self.distortion(input_image, x_hat)
        bpp_y = torch.log(y_likelihoods).sum() / (-math.log(2) * H * W) / B
        bpp_z = torch.log(z_likelihoods).sum() / (-math.log(2) * H * W) / B
        if require_probs:
            return (
                mse_loss,
                bpp_y,
                bpp_z,
                x_hat,
                y,
                y_likelihoods,
                scales_hat,
                means_hat,
            )
        else:
            return mse_loss, bpp_y, bpp_z, x_hat

    def aux_loss(self):
        """Return the aggregated loss over the auxiliary entropy bottleneck
        module(s).
        """
        aux_loss = sum(
            m.loss() for m in self.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss


class NTSCC_Hyperprior(NTC_Hyperprior):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.channel = Channel(config)
        self.fe = JSCCEncoder(**config.fe_kwargs)
        self.fd = JSCCDecoder(**config.fd_kwargs)
        if config.use_side_info:
            embed_dim = config.fe_kwargs["embed_dim"]
            self.hyprior_refinement = Mlp(embed_dim * 3, embed_dim * 6, embed_dim)
        self.eta = config.eta

    def feature_probs_based_Gaussian(self, feature, mean, sigma):
        sigma = (
            sigma.clamp(1e-10, 1e10)
            if sigma.dtype == torch.float32
            else sigma.clamp(1e-10, 1e4)
        )
        gaussian = torch.distributions.normal.Normal(mean, sigma)
        prob = gaussian.cdf(feature + 0.5) - gaussian.cdf(feature - 0.5)
        likelihoods = torch.clamp(prob, 1e-10, 1e10)  # B C H W
        return likelihoods

    def update_resolution(self, H, W):
        # Update attention mask for W-MSA and SW-MSA
        if H != self.H or W != self.W:
            self.ga.update_resolution(H, W)
            self.fe.update_resolution(H // 16, W // 16)
            self.gs.update_resolution(H // 16, W // 16)
            self.fd.update_resolution(H // 16, W // 16)
            self.H = H
            self.W = W

    def forward(self, input_image, **kwargs):
        B, C, H, W = input_image.shape
        num_pixels = H * W * 3
        self.update_resolution(H, W)

        # NTC forward
        (
            mse_loss_ntc,
            bpp_y,
            bpp_z,
            x_hat_ntc,
            y,
            y_likelihoods,
            scales_hat,
            means_hat,
        ) = self.forward_NTC(input_image, require_probs=True)
        y_likelihoods = self.feature_probs_based_Gaussian(y, means_hat, scales_hat)

        # DJSCC forward
        s_masked, mask_BCHW, indexes = self.fe(y, y_likelihoods.detach(), eta=self.eta)

        # Pass through the channel.
        mask_BCHW = mask_BCHW.bool()
        channel_input = torch.masked_select(s_masked, mask_BCHW)
        channel_output, channel_usage = self.channel.forward(channel_input)
        s_hat = torch.zeros_like(s_masked)
        s_hat[mask_BCHW] = channel_output
        cbr_y = channel_usage / num_pixels / 2

        # Another realization of channel.
        # avg_pwr = torch.sum(s_masked ** 2) / mask_BCHW.sum()
        # s_hat, _ = self.channel.forward(s_masked, avg_pwr)
        # s_hat = s_hat * mask_BCHW
        # cbr_y = mask_BCHW.sum() / (B * num_pixels * 2)

        y_hat = self.fd(s_hat, indexes)
        # hyperprior-aided decoder refinement (optional)
        if self.config.use_side_info:
            y_combine = torch.cat(
                [BCHW2BLN(y_hat), BCHW2BLN(means_hat), BCHW2BLN(scales_hat)], dim=-1
            )
            y_hat = BLN2BCHW(
                BCHW2BLN(y_hat) + self.hyprior_refinement(y_combine), H // 16, W // 16
            )

        x_hat_ntscc = self.gs(y_hat).clip(0, 1)
        mse_loss_ntscc = self.distortion(input_image, x_hat_ntscc)

        return mse_loss_ntc, bpp_y, bpp_z, mse_loss_ntscc, cbr_y, x_hat_ntc, x_hat_ntscc

    def forward_NTC(self, input_image, **kwargs):
        return super(NTSCC_Hyperprior, self).forward(input_image, **kwargs)


def normalize_map(x, eps=1e-6):
    x_min = x.amin(dim=(2, 3), keepdim=True)
    x_max = x.amax(dim=(2, 3), keepdim=True)
    return (x - x_min) / (x_max - x_min + eps)


class RateAdaptionEncoder(nn.Module):
    def __init__(self, channel_num, rate_choice, mode="CHW"):
        super().__init__()

        self.C, self.H, self.W = channel_num, 16, 16
        self.rate_choice = rate_choice
        self.rate_num = len(rate_choice)
        self.max_rate = max(rate_choice)

        self.register_buffer(
            "rate_choice_tensor",
            torch.tensor(np.asarray(rate_choice), dtype=torch.float32),
        )
        self.register_buffer(
            "rate_pos",
            torch.arange(self.max_rate, dtype=torch.float32).view(1, 1, self.max_rate),
            persistent=False,
        )

        self.weight = nn.Parameter(torch.zeros(self.rate_num, self.C, self.max_rate))
        self.bias = nn.Parameter(torch.zeros(self.rate_num, self.max_rate))

        nn.init.kaiming_normal_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.C)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x, indexes, symbol_cont_map=None, soft_mask_tau=None):
        B, C, H, W = x.shape

        if H != self.H or W != self.W:
            self.update_resolution(H, W, x.device)

        x_BLC = x.flatten(2).permute(0, 2, 1)

        w = torch.index_select(self.weight, 0, indexes).reshape(
            B, H * W, self.C, self.max_rate
        )
        b = torch.index_select(self.bias, 0, indexes).reshape(B, H * W, self.max_rate)

        x_BLC_proj = torch.matmul(x_BLC.unsqueeze(2), w).squeeze(2) + b

        pos = self.rate_pos.to(device=x.device, dtype=x.dtype)

        rate_constraint = (
            self.rate_choice_tensor[indexes]
            .to(
                device=x.device,
                dtype=x.dtype,
            )
            .reshape(B, H * W, 1)
        )

        hard_mask = (pos < rate_constraint).to(dtype=x.dtype)
        hard_mask = hard_mask.expand(B, H * W, self.max_rate)

        if (
            self.training
            and symbol_cont_map is not None
            and soft_mask_tau is not None
            and soft_mask_tau > 0
        ):
            r = symbol_cont_map.flatten(2).permute(0, 2, 1).to(dtype=x.dtype)

            soft_mask = torch.sigmoid((r - pos) / float(soft_mask_tau))

            # forward uses hard mask, backward uses soft mask
            mask_used = hard_mask + soft_mask - soft_mask.detach()
        else:
            mask_used = hard_mask

        x_BLC_masked = x_BLC_proj * mask_used

        x_masked = x_BLC_masked.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        mask_BCHW = hard_mask.reshape(B, H, W, -1).permute(0, 3, 1, 2)

        return x_masked, mask_BCHW

    def update_resolution(self, H, W, device):
        self.H = H
        self.W = W


class RateAdaptionDecoder(nn.Module):
    def __init__(self, channel_num, rate_choice, mode="CHW"):
        super().__init__()

        self.C = channel_num
        self.rate_choice = rate_choice
        self.rate_num = len(rate_choice)
        self.max_rate = max(rate_choice)

        self.weight = nn.Parameter(torch.zeros(self.rate_num, self.max_rate, self.C))
        self.bias = nn.Parameter(torch.zeros(self.rate_num, self.C))

        nn.init.kaiming_normal_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.rate_num)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x, indexes):
        B, _, H, W = x.size()

        x_BLC = x.flatten(2).permute(0, 2, 1)

        w = torch.index_select(self.weight, 0, indexes).reshape(
            B, H * W, self.max_rate, self.C
        )
        b = torch.index_select(self.bias, 0, indexes).reshape(B, H * W, self.C)

        x_BLC = torch.matmul(x_BLC.unsqueeze(2), w).squeeze(2) + b
        out = x_BLC.reshape(B, H, W, -1).permute(0, 3, 1, 2)

        return out


class BudgetedTokenAggregation(nn.Module):
    """
    Utility-guided token-wise budget allocation.

    Given:
        score_i: transmission utility score
        alpha:   effective-information capacity ratio
        R:       total channel budget

    Allocate:
        r_i = R * [ alpha * softmax(score_i / tau) + (1-alpha) / N ]

    Then project r_i to discrete rate choices.
    """

    def __init__(
        self,
        eps=1e-6,
        mod_min=0.5,
        mod_max=2.0,
        tau_min=0.60,
        tau_max=1.40,
        tau_norm_rate=32.0,
        use_greedy_fill=True,
    ):
        super().__init__()

        self.eps = eps
        self.mod_min = mod_min
        self.mod_max = mod_max
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.tau_norm_rate = tau_norm_rate
        self.use_greedy_fill = use_greedy_fill

    def _build_target_budget(self, target_budget, B, device, dtype):
        if torch.is_tensor(target_budget):
            target_budget = target_budget.to(device=device, dtype=dtype)

            if target_budget.dim() == 0:
                target_budget = target_budget.reshape(1).repeat(B)
            elif target_budget.numel() == 1:
                target_budget = target_budget.reshape(1).repeat(B)
            else:
                target_budget = target_budget.reshape(B)
        else:
            target_budget = torch.full(
                (B,),
                float(target_budget),
                device=device,
                dtype=dtype,
            )

        return target_budget.clamp_min(1.0)

    def _cbr_temperature(self, target_budget, H, W):
        """
        Low CBR:
            smaller tau, sharper token competition.

        High CBR:
            larger tau, smoother token competition.
        """
        N = H * W
        avg_rate = target_budget / float(N)

        norm = (avg_rate / float(self.tau_norm_rate)).clamp(0.0, 1.0)
        tau = self.tau_min + (self.tau_max - self.tau_min) * norm

        return tau.view(target_budget.size(0), 1, 1, 1)

    def _greedy_fill_indexes(
        self,
        indexes,
        score,
        symbol_cont_map,
        target_budget,
        rate_choice_tensor,
        B,
        H,
        W,
    ):
        """
        Fill residual budget after floor projection.

        Greedy criterion:
            upgrade tokens with larger utility gain per additional channel dimension.
        """
        indexes = indexes.view(B, -1).clone()

        score = score.view(B, -1).detach()
        symbol_cont = symbol_cont_map.view(B, -1).detach()

        score_norm = score - score.mean(dim=1, keepdim=True)
        score_norm = score_norm / score_norm.std(dim=1, keepdim=True).clamp_min(
            self.eps
        )
        score_norm = torch.sigmoid(score_norm)

        rate_choice_long = rate_choice_tensor.long()
        rate_choice_float = rate_choice_tensor.to(symbol_cont.dtype)

        K = rate_choice_long.numel()

        for b in range(B):
            used = rate_choice_long[indexes[b]].sum()
            remaining = int(target_budget[b].long().item() - used.item())

            if remaining <= 0:
                continue

            while remaining > 0:
                current = indexes[b]
                can_upgrade = current + 1 < K

                if not bool(can_upgrade.any()):
                    break

                next_index = (current + 1).clamp(max=K - 1)

                current_rate_long = rate_choice_long[current]
                next_rate_long = rate_choice_long[next_index]

                step = next_rate_long - current_rate_long

                affordable = can_upgrade & (step <= remaining) & (step > 0)

                if not bool(affordable.any()):
                    break

                current_rate_float = rate_choice_float[current]

                # If continuous allocation wants more than current discrete rate,
                # this token has a stronger upgrade demand.
                deficit = (symbol_cont[b] - current_rate_float).clamp_min(0.0)

                gain = score_norm[b] * (1.0 + deficit)

                utility_per_cost = gain / step.clamp_min(1).to(gain.dtype)
                utility_per_cost = utility_per_cost.masked_fill(
                    ~affordable,
                    float("-inf"),
                )

                pos = int(torch.argmax(utility_per_cost).item())

                if not math.isfinite(float(utility_per_cost[pos].item())):
                    break

                indexes[b, pos] = indexes[b, pos] + 1
                remaining -= int(step[pos].item())

        return indexes.view(B * H * W)

    def forward(
        self,
        score,
        alpha,
        target_budget,
        rate_choice_tensor,
    ):
        """
        Args:
            score:              [B, 1, H, W]
            alpha:              [B, 1, 1, 1] or scalar tensor
            target_budget:      scalar / [B]
            rate_choice_tensor: [K]

        Returns:
            indexes:              [B*H*W]
            symbol_cont_map:       [B,1,H,W]
            symbol_discrete_map:   [B,1,H,W]
            utility_mod:           [B,1,H,W]
        """
        B, _, H, W = score.shape

        target_budget = self._build_target_budget(
            target_budget=target_budget,
            B=B,
            device=score.device,
            dtype=score.dtype,
        )

        rate_choice_tensor = rate_choice_tensor.to(
            device=score.device,
            dtype=score.dtype,
        )

        if not torch.is_tensor(alpha):
            alpha = torch.tensor(
                float(alpha),
                device=score.device,
                dtype=score.dtype,
            )

        alpha = alpha.to(device=score.device, dtype=score.dtype)

        if alpha.dim() == 0:
            alpha = alpha.view(1, 1, 1, 1).expand(B, 1, 1, 1)
        elif alpha.dim() == 1:
            alpha = alpha.view(B, 1, 1, 1)
        else:
            alpha = alpha.view(B, 1, 1, 1)

        tau = self._cbr_temperature(target_budget, H, W)

        # Effective-information distribution.
        q_eff = torch.softmax(
            (score / tau).flatten(2),
            dim=-1,
        ).view(B, 1, H, W)

        # Robust-oriented residual capacity.
        q_rob = torch.full_like(q_eff, 1.0 / float(H * W))

        alloc_prob = alpha * q_eff + (1.0 - alpha) * q_rob

        symbol_cont_map = target_budget.view(B, 1, 1, 1) * alloc_prob

        # Continuous budget -> discrete rate indexes.
        symbol_cont = symbol_cont_map.reshape(-1)

        indexes = (
            torch.searchsorted(
                rate_choice_tensor,
                symbol_cont,
                right=True,
            )
            - 1
        )

        indexes = indexes.clamp(0, rate_choice_tensor.numel() - 1).long()

        # Greedy fill residual capacity.
        if self.use_greedy_fill:
            indexes = self._greedy_fill_indexes(
                indexes=indexes,
                score=score,
                symbol_cont_map=symbol_cont_map,
                target_budget=target_budget,
                rate_choice_tensor=rate_choice_tensor,
                B=B,
                H=H,
                W=W,
            )

        symbol_discrete = rate_choice_tensor[indexes]
        symbol_discrete_map = symbol_discrete.view(B, 1, H, W)

        mean_symbol = symbol_cont_map.mean(
            dim=(2, 3),
            keepdim=True,
        ).clamp_min(self.eps)

        utility_mod = symbol_cont_map / mean_symbol
        utility_mod = utility_mod.clamp(self.mod_min, self.mod_max)

        return indexes, symbol_cont_map, symbol_discrete_map, utility_mod


def build_snr_condition_basis(snr, snr_min=0.0, snr_max=20.0):
    snr_span = max(float(snr_max) - float(snr_min), 1e-6)
    snr_norm = ((snr - float(snr_min)) / snr_span).clamp(0.0, 1.0)

    snr_linear = torch.pow(
        torch.as_tensor(10.0, device=snr.device, dtype=snr.dtype),
        snr / 10.0,
    )
    capacity = torch.log2(1.0 + snr_linear)

    snr_min_tensor = torch.as_tensor(float(snr_min), device=snr.device, dtype=snr.dtype)
    snr_max_tensor = torch.as_tensor(float(snr_max), device=snr.device, dtype=snr.dtype)
    cap_min = torch.log2(1.0 + torch.pow(torch.as_tensor(10.0, device=snr.device, dtype=snr.dtype), snr_min_tensor / 10.0))
    cap_max = torch.log2(1.0 + torch.pow(torch.as_tensor(10.0, device=snr.device, dtype=snr.dtype), snr_max_tensor / 10.0))
    capacity_norm = ((capacity - cap_min) / (cap_max - cap_min).clamp_min(1e-6)).clamp(0.0, 1.0)

    return torch.stack(
        [
            snr_norm,
            1.0 - snr_norm,
            snr_norm * snr_norm,
            capacity_norm,
        ],
        dim=-1,
    )


class SNRConditionFiLM(nn.Module):
    def __init__(self, embed_dim, hidden=None, cond_dim=4):
        super().__init__()
        self.net = nn.Linear(cond_dim, embed_dim * 2)

        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def forward(self, snr, snr_min=0.0, snr_max=20.0):
        cond = build_snr_condition_basis(snr, snr_min=snr_min, snr_max=snr_max)
        gamma, beta = self.net(cond).chunk(2, dim=-1)
        gamma = 0.25 * torch.tanh(gamma)
        beta = 0.25 * torch.tanh(beta)
        return gamma, beta


class JSCCEncoder_Budget(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        depths=[4],
        input_resolution=(16, 16),
        num_heads=[8],
        window_size=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        rate_choice=None,
        soft_mask_tau=1.0,
    ):
        super().__init__()

        if rate_choice is None:
            rate_choice = [0, 4, 8, 16, 32, 64, 128, 256]

        self.embed_dim = embed_dim
        self.rate_choice = rate_choice
        self.rate_num = len(rate_choice)
        self.soft_mask_tau = soft_mask_tau

        self.layers = nn.ModuleList(
            [
                BasicLayerEnc(
                    dim=embed_dim,
                    out_dim=embed_dim,
                    input_resolution=input_resolution,
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    norm_layer=norm_layer,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    downsample=None,
                )
                for i in range(len(depths))
            ]
        )

        self.rate_adaption = RateAdaptionEncoder(embed_dim, rate_choice)

        self.rate_allocator = BudgetedTokenAggregation(
            eps=1e-6,
            mod_min=0.5,
            mod_max=2.0,
            tau_min=0.60,
            tau_max=1.40,
            tau_norm_rate=32.0,
            use_greedy_fill=True,
        )

        self.register_buffer(
            "rate_choice_tensor",
            torch.tensor(np.asarray(rate_choice), dtype=torch.float32),
        )

        self.rate_token = nn.Parameter(torch.zeros(self.rate_num, embed_dim))
        trunc_normal_(self.rate_token, std=0.02)

        # Use entropy map rather than px directly.
        self.refine = Mlp(embed_dim * 2, embed_dim * 8, embed_dim)
        self.norm = norm_layer(embed_dim)

        self.snr_embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )
        self.snr_film = SNRConditionFiLM(embed_dim)
        rep_hidden = max(embed_dim // 2, 1)
        gate_hidden = max(embed_dim // 4, 1)
        self.utility_rep_adapter = nn.Sequential(
            nn.Linear(embed_dim + 4, rep_hidden),
            nn.SiLU(inplace=True),
            nn.Linear(rep_hidden, rep_hidden),
            nn.SiLU(inplace=True),
            nn.Linear(rep_hidden, embed_dim),
        )
        self.utility_rep_gate = nn.Sequential(
            nn.Linear(embed_dim + 4, gate_hidden),
            nn.SiLU(inplace=True),
            nn.Linear(gate_hidden, 1),
        )

        # Zero-init makes initial SNR/utility conditioning neutral.
        nn.init.zeros_(self.snr_embed[-1].weight)
        nn.init.zeros_(self.snr_embed[-1].bias)
        nn.init.zeros_(self.utility_rep_adapter[-1].weight)
        nn.init.zeros_(self.utility_rep_adapter[-1].bias)
        nn.init.zeros_(self.utility_rep_gate[-1].weight)
        nn.init.constant_(self.utility_rep_gate[-1].bias, -2.0)

    def _prepare_snr(self, snr, B, ref):
        if snr is None:
            return None

        if not torch.is_tensor(snr):
            snr = torch.full(
                (B,),
                float(snr),
                device=ref.device,
                dtype=ref.dtype,
            )
        else:
            snr = snr.to(device=ref.device, dtype=ref.dtype)

            if snr.dim() == 0:
                snr = snr.reshape(1).repeat(B)
            elif snr.numel() == 1:
                snr = snr.reshape(1).repeat(B)
            else:
                snr = snr.reshape(B)

        return snr

    def forward(
        self,
        x,
        px,
        target_budget,
        score,
        alpha,
        snr=None,
    ):
        """
        Args:
            x:              latent y, [B,C,H,W]
            px:             likelihood of y, [B,C,H,W]
            target_budget:  total real channel dimensions per image
            score:          transmission utility score, [B,1,H,W]
            alpha:          effective-information capacity ratio, [B,1,1,1]
            snr:            scalar / [B]

        Returns:
            s_masked
            mask
            indexes
            symbol_cont_map
            symbol_discrete_map
            utility_mod
        """
        B, C, H, W = x.shape

        px = px.clamp_min(1e-9)

        hx = torch.clamp_min(
            -torch.log(px) / math.log(2),
            0,
        )

        hx_BLC = hx.flatten(2).permute(0, 2, 1).contiguous()
        x_BLC = x.flatten(2).permute(0, 2, 1).contiguous()

        # Entropy-aware feature refinement.
        x_BLC = x_BLC + self.refine(torch.cat([hx_BLC, x_BLC], dim=-1))

        # Budget allocation.
        (
            indexes,
            symbol_cont_map,
            symbol_discrete_map,
            utility_mod,
        ) = self.rate_allocator(
            score=score,
            alpha=alpha,
            target_budget=target_budget,
            rate_choice_tensor=self.rate_choice_tensor,
        )

        # Rate token.
        rate_token = torch.index_select(self.rate_token, 0, indexes)
        rate_token = rate_token.reshape(B, H * W, C)

        x_BLC = x_BLC + rate_token

        # SNR embedding.
        snr = self._prepare_snr(snr, B, x)

        if snr is not None:
            snr_min = float(getattr(self, "snr_norm_min", 0.0))
            snr_max = float(getattr(self, "snr_norm_max", 20.0))
            snr_norm = ((snr.view(B, 1) - snr_min) / max(snr_max - snr_min, 1e-6)).clamp(0.0, 1.0)
            snr_embed = self.snr_embed(snr_norm)
            snr_embed = snr_embed.unsqueeze(1).expand(B, H * W, C)

            x_BLC = x_BLC + snr_embed

            snr_gamma, snr_beta = self.snr_film(
                snr,
                snr_min=snr_min,
                snr_max=snr_max,
            )
            x_BLC = x_BLC * (1.0 + snr_gamma.unsqueeze(1)) + snr_beta.unsqueeze(1)

        # Utility-aware residual representation conditioning.  Keep this
        # bounded: allocation decides rate, this only changes feature content.
        score_z = score - score.mean(dim=(2, 3), keepdim=True)
        score_z = score_z / score_z.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        score_BLC = score_z.flatten(2).permute(0, 2, 1).contiguous().clamp(-3.0, 3.0)
        utility_BLC = utility_mod.flatten(2).permute(0, 2, 1).contiguous()
        utility_centered = (utility_BLC - 1.0).clamp(-0.75, 0.75)

        if snr is not None:
            snr_cond = snr_norm.unsqueeze(1).expand(B, H * W, 1)
            low_snr_cond = (1.0 - snr_norm).unsqueeze(1).expand(B, H * W, 1)
        else:
            snr_cond = torch.full(
                (B, H * W, 1),
                0.5,
                device=x_BLC.device,
                dtype=x_BLC.dtype,
            )
            low_snr_cond = torch.full_like(snr_cond, 0.5)

        rep_cond = torch.cat([x_BLC, utility_centered, score_BLC, snr_cond, low_snr_cond], dim=-1)
        rep_scale = 0.10 + 0.04 * low_snr_cond + 0.05 * snr_cond * utility_centered.clamp_min(0.0)
        rep_delta = torch.tanh(self.utility_rep_adapter(rep_cond))
        rep_gate = torch.sigmoid(self.utility_rep_gate(rep_cond))
        x_BLC = x_BLC + rep_delta * rep_gate * rep_scale * (0.45 + utility_centered.abs())

        for layer in self.layers:
            x_BLC = layer(x_BLC.contiguous())

        x_BLC = self.norm(x_BLC)

        x_BCHW = x_BLC.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        s_masked, mask = self.rate_adaption(
            x_BCHW,
            indexes,
            symbol_cont_map=symbol_cont_map,
            soft_mask_tau=self.soft_mask_tau,
        )

        return (
            s_masked,
            mask,
            indexes,
            symbol_cont_map,
            symbol_discrete_map,
            utility_mod,
        )

    def update_resolution(self, H, W):
        self.input_resolution = (H, W)

        for layer in self.layers:
            layer.update_resolution(H * 2, W * 2)


class JSCCDecoder_Budget(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        depths=[4],
        input_resolution=(16, 16),
        num_heads=[8],
        window_size=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        rate_choice=None,
    ):
        super().__init__()

        if rate_choice is None:
            rate_choice = [0, 4, 8, 16, 32, 64, 128, 256]

        self.embed_dim = embed_dim
        self.rate_choice = rate_choice
        self.rate_num = len(rate_choice)

        self.layers = nn.ModuleList(
            [
                BasicLayerDec(
                    dim=embed_dim,
                    out_dim=embed_dim,
                    input_resolution=input_resolution,
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    norm_layer=norm_layer,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    upsample=None,
                )
                for i in range(len(depths))
            ]
        )

        self.rate_adaption = RateAdaptionDecoder(embed_dim, rate_choice)

        self.rate_token = nn.Parameter(torch.zeros(self.rate_num, embed_dim))
        trunc_normal_(self.rate_token, std=0.02)

        self.snr_embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )
        self.snr_film = SNRConditionFiLM(embed_dim)

        nn.init.zeros_(self.snr_embed[-1].weight)
        nn.init.zeros_(self.snr_embed[-1].bias)

    def forward(self, x, indexes, snr=None):
        B, _, H, W = x.shape

        x = self.rate_adaption(x, indexes)
        x_BLC = x.flatten(2).permute(0, 2, 1).contiguous()

        if snr is not None:
            snr = snr.to(device=x.device, dtype=x.dtype)

            if snr.dim() == 0:
                snr = snr.repeat(B)
            elif snr.numel() == 1:
                snr = snr.reshape(1).repeat(B)
            else:
                snr = snr.reshape(B)

            snr_min = float(getattr(self, "snr_norm_min", 0.0))
            snr_max = float(getattr(self, "snr_norm_max", 20.0))
            snr_norm = ((snr.view(B, 1).to(dtype=x.dtype) - snr_min) / max(snr_max - snr_min, 1e-6)).clamp(0.0, 1.0)
            snr_embed = self.snr_embed(snr_norm)
            snr_embed = snr_embed.unsqueeze(1).expand(B, H * W, self.embed_dim)

            x_BLC = x_BLC + snr_embed

        rate_token = torch.index_select(self.rate_token, 0, indexes)
        rate_token = rate_token.reshape(B, H * W, self.embed_dim)

        x_BLC = x_BLC + rate_token

        if snr is not None:
            snr_gamma, snr_beta = self.snr_film(
                snr,
                snr_min=snr_min,
                snr_max=snr_max,
            )
            x_BLC = x_BLC * (1.0 + snr_gamma.unsqueeze(1)) + snr_beta.unsqueeze(1)

        for layer in self.layers:
            x_BLC = layer(x_BLC.contiguous())

        x_BCHW = x_BLC.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        return x_BCHW

    def update_resolution(self, H, W):
        self.input_resolution = (H, W)

        for layer in self.layers:
            layer.update_resolution(H, W)


class NTC_Hyperprior_MultiLevel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.ga = AnalysisTransform(**config.ga_kwargs)
        self.gs = SynthesisTransform(**config.gs_kwargs)

        self.ha = nn.Sequential(
            nn.Conv2d(256, 192, 3, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(192, 192, 5, 2, 2),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(192, 192, 5, 2, 2),
        )

        self.hs = nn.Sequential(
            nn.ConvTranspose2d(192, 256, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 384, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(384, 512, 3, stride=1, padding=1),
        )

        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GaussianConditional(None)
        self.distortion = Distortion(config)

        self.H = 0
        self.W = 0

    def update_resolution(self, H, W):
        if H != self.H or W != self.W:
            self.ga.update_resolution(H, W)
            self.gs.update_resolution(H // 16, W // 16)
            self.H = H
            self.W = W

    def forward(self, input_images, return_list=True, snr=None):
        B, C, H, W = input_images.shape

        self.update_resolution(H, W)

        y = self.ga(input_images, return_list=return_list)

        if return_list:
            outs, y = y

        z = self.ha(y)

        _, z_likelihood = self.entropy_bottleneck(z)

        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = ste_round(z - z_offset) + z_offset

        gaussian_params = self.hs(z_hat)
        scales_hat, means_hat = gaussian_params.chunk(2, 1)

        _, y_likelihood = self.gaussian_conditional(
            y,
            scales_hat,
            means=means_hat,
        )

        y_hat = ste_round(y - means_hat) + means_hat
        x_hat = self.gs(y_hat)

        mse_loss = self.distortion(input_images, x_hat)

        bpp_y = torch.log(y_likelihood).sum() / (-math.log(2) * H * W) / B
        bpp_z = torch.log(z_likelihood).sum() / (-math.log(2) * H * W) / B

        return (
            mse_loss,
            bpp_y,
            bpp_z,
            x_hat,
            y,
            y_likelihood,
            scales_hat,
            means_hat,
            outs,
        )

    def aux_loss(self):
        return sum(m.loss() for m in self.modules() if isinstance(m, EntropyBottleneck))


class MultiScaleContextFusion(nn.Module):
    """Learned SNR/CBR-conditioned fusion of aligned AnalysisTransform outputs."""

    def __init__(self, embed_dim=256, num_stages=4, hidden=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_stages = num_stages

        self.stage_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
                    nn.GELU(),
                )
                for _ in range(num_stages)
            ]
        )

        self.cond_mlp = nn.Sequential(
            nn.Linear(num_stages * 2 + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_stages),
        )

        self.local_gate = nn.Sequential(
            nn.Conv2d(num_stages + 2, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, num_stages, kernel_size=1),
        )

        self.refine = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )

    def _prepare_cbr(self, target_cbr, batch_size, ref):
        if torch.is_tensor(target_cbr):
            cbr = target_cbr.to(device=ref.device, dtype=ref.dtype)
            if cbr.dim() == 0 or cbr.numel() == 1:
                cbr = cbr.reshape(1).repeat(batch_size)
            else:
                cbr = cbr.reshape(batch_size)
        else:
            cbr = torch.full(
                (batch_size,),
                float(target_cbr),
                device=ref.device,
                dtype=ref.dtype,
            )
        return cbr

    def forward(
        self,
        aligned_feats,
        entropy_map,
        scales_hat,
        snr,
        target_cbr,
    ):
        if len(aligned_feats) != self.num_stages:
            raise ValueError(
                f"MultiScaleContextFusion expected {self.num_stages} stages, "
                f"got {len(aligned_feats)}."
            )

        projected = [proj(feat) for proj, feat in zip(self.stage_proj, aligned_feats)]
        stack = torch.stack(projected, dim=1)  # [B, S, C, H, W]
        B, S, C, H, W = stack.shape

        means = stack.mean(dim=(3, 4))  # [B, S, C]
        global_mean = means.mean(dim=2)
        global_std = means.std(dim=2)

        snr_norm = (snr.to(device=stack.device, dtype=stack.dtype).reshape(B) / 20.0).clamp(0.0, 1.0)
        cbr = self._prepare_cbr(target_cbr, B, stack)
        cbr_norm = cbr.clamp(0.0, 1.0)
        cond = torch.cat(
            [
                global_mean,
                global_std,
                snr_norm.unsqueeze(-1),
                cbr_norm.unsqueeze(-1),
            ],
            dim=-1,
        )
        global_logits = self.cond_mlp(cond).view(B, S, 1, 1)

        stage_energy = stack.mean(dim=2)
        scale_map = torch.log(scales_hat.clamp_min(1e-6)).mean(dim=1, keepdim=True)
        local_input = torch.cat(
            [stage_energy, normalize_map(entropy_map), normalize_map(scale_map)],
            dim=1,
        )
        local_logits = self.local_gate(local_input)

        weights = torch.softmax(global_logits + local_logits, dim=1).unsqueeze(2)
        fused = (weights * stack).sum(dim=1)
        return fused + self.refine(fused)


class LatentRefineBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.block(x)


class SNRGatedHyperpriorLatentRefine(nn.Module):
    """SNR/CBR-gated latent repair using hyperprior side statistics."""

    def __init__(
        self,
        embed_dim=256,
        hidden=128,
        num_blocks=2,
        snr_min=1.0,
        snr_max=15.0,
        cbr_min=0.0,
        cbr_max=0.0625,
        gate_min=0.10,
        gate_max=1.00,
        residual_scale=1.0,
        zero_init=True,
    ):
        super().__init__()
        self.snr_min = float(snr_min)
        self.snr_max = float(snr_max)
        self.cbr_min = float(cbr_min)
        self.cbr_max = float(cbr_max)
        self.gate_min = float(gate_min)
        self.gate_max = float(gate_max)
        self.residual_scale = float(residual_scale)

        in_ch = embed_dim * 4 + 4
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[LatentRefineBlock(hidden) for _ in range(max(0, int(num_blocks)))]
        )
        self.delta_head = nn.Conv2d(hidden, embed_dim, kernel_size=1)
        self.gate_head = nn.Conv2d(hidden, 1, kernel_size=1)
        self.noise_residual_gate = nn.Sequential(
            nn.Conv2d(embed_dim + 4, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, embed_dim, kernel_size=1),
            nn.Tanh(),
        )

        if zero_init:
            nn.init.zeros_(self.delta_head.weight)
            nn.init.zeros_(self.delta_head.bias)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.constant_(self.gate_head.bias, -2.0)
            nn.init.zeros_(self.noise_residual_gate[-2].weight)
            nn.init.zeros_(self.noise_residual_gate[-2].bias)

    def _prepare_condition(self, value, B, ref, default):
        if value is None:
            return torch.full((B,), float(default), device=ref.device, dtype=ref.dtype)
        if not torch.is_tensor(value):
            return torch.full((B,), float(value), device=ref.device, dtype=ref.dtype)
        value = value.to(device=ref.device, dtype=ref.dtype)
        if value.dim() == 0 or value.numel() == 1:
            return value.reshape(1).repeat(B)
        return value.reshape(B)

    def forward(self, y_hat, means_hat, scales_hat, entropy_map, snr=None, target_cbr=None):
        B, _, H, W = y_hat.shape
        snr = self._prepare_condition(snr, B, y_hat, self.snr_max)
        cbr = self._prepare_condition(target_cbr, B, y_hat, self.cbr_max)

        snr_norm = (snr - self.snr_min) / max(self.snr_max - self.snr_min, 1e-6)
        snr_norm = snr_norm.clamp(0.0, 1.0)
        cbr_norm = (cbr - self.cbr_min) / max(self.cbr_max - self.cbr_min, 1e-6)
        cbr_norm = cbr_norm.clamp(0.0, 1.0)
        low_snr_strength = 1.0 - snr_norm

        cond_maps = torch.cat(
            [
                snr_norm.view(B, 1, 1, 1).expand(B, 1, H, W),
                cbr_norm.view(B, 1, 1, 1).expand(B, 1, H, W),
                low_snr_strength.view(B, 1, 1, 1).expand(B, 1, H, W),
            ],
            dim=1,
        )

        log_scale = torch.log(scales_hat.clamp_min(1e-6))
        feat = torch.cat(
            [
                y_hat,
                means_hat,
                y_hat - means_hat,
                log_scale,
                normalize_map(entropy_map),
                cond_maps,
            ],
            dim=1,
        )
        hidden = self.blocks(self.input_proj(feat))
        learned_delta = self.delta_head(hidden)
        residual_input = torch.cat(
            [
                y_hat - means_hat,
                normalize_map(entropy_map),
                normalize_map(log_scale.mean(dim=1, keepdim=True)),
                snr_norm.view(B, 1, 1, 1).expand(B, 1, H, W),
                low_snr_strength.view(B, 1, 1, 1).expand(B, 1, H, W),
            ],
            dim=1,
        )
        residual_gate = self.noise_residual_gate(residual_input)
        low_snr_gate = low_snr_strength.view(B, 1, 1, 1).pow(2.0)
        residual_delta = -(y_hat - means_hat) * residual_gate * low_snr_gate
        delta = learned_delta + self.residual_scale * residual_delta
        raw_gate = torch.sigmoid(self.gate_head(hidden))
        gate_span = max(self.gate_max - self.gate_min, 0.0)
        snr_gate = self.gate_min + gate_span * low_snr_strength.view(B, 1, 1, 1)
        gate = raw_gate * snr_gate
        y_refined = y_hat + gate * delta

        return y_refined, delta, gate


class TransmissionScoreHead(nn.Module):
    """
    CBR-SNR conditioned token transmission utility estimator.

    score_i = log(entropy_i + eps) + sensitivity_i - beta(SNR, CBR) * fragility_i

    alpha(SNR, CBR) controls the ratio between:
        reconstruction-effective capacity
        robustness-oriented residual capacity
    """

    def __init__(
        self,
        embed_dim=256,
        hidden=128,
        eps=1e-6,
        snr_min=0.0,
        snr_max=20.0,
        cbr_min=0.0,
        cbr_max=1.0,
        alpha_min=0.35,
        alpha_max=0.90,
        detach_y=True,
        detach_mid=True,
    ):
        super().__init__()

        self.eps = eps
        self.snr_min = snr_min
        self.snr_max = snr_max
        self.cbr_min = cbr_min
        self.cbr_max = cbr_max
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.detach_y = detach_y
        self.detach_mid = detach_mid
        self.snr_priority_strength = 0.0
        self.cbr_priority_strength = 0.0

        # Align mid-level context to final latent resolution/channel.
        self.mid_align = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )

        # Inputs:
        #   y              : embed_dim
        #   mid_context    : embed_dim
        #   entropy_map    : 1
        #   scale_map      : 1
        #   texture_map    : 1
        in_ch = embed_dim * 2 + 3

        self.shared = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )

        self.sensitivity_head = nn.Conv2d(hidden, 1, kernel_size=1)
        self.fragility_head = nn.Conv2d(hidden, 1, kernel_size=1)
        self.detail_gain_head = nn.Sequential(
            nn.Conv2d(hidden, max(hidden // 4, 1), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(hidden // 4, 1), 1, kernel_size=1),
        )
        self.context_gain_head = nn.Sequential(
            nn.Conv2d(hidden, max(hidden // 4, 1), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(hidden // 4, 1), 1, kernel_size=1),
        )

        # Condition MLP for reliability and effective capacity ratio.
        # Input: [snr_norm, cbr_norm]
        self.reliability_mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        self.alpha_mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        self.condition_residual_mlp = nn.Sequential(
            nn.Linear(6, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 3),
        )

        # Zero init: start from entropy-dominant allocation while new residual
        # utility branches warm up from the fixed quality_4 checkpoint.
        nn.init.zeros_(self.sensitivity_head.weight)
        nn.init.zeros_(self.sensitivity_head.bias)
        nn.init.zeros_(self.fragility_head.weight)
        nn.init.constant_(self.fragility_head.bias, -5.0)
        nn.init.zeros_(self.detail_gain_head[-1].weight)
        nn.init.zeros_(self.detail_gain_head[-1].bias)
        nn.init.zeros_(self.context_gain_head[-1].weight)
        nn.init.zeros_(self.context_gain_head[-1].bias)

        # Make initial alpha moderate instead of too extreme.
        nn.init.zeros_(self.reliability_mlp[-2].weight)
        nn.init.zeros_(self.reliability_mlp[-2].bias)
        nn.init.zeros_(self.alpha_mlp[-2].weight)
        nn.init.zeros_(self.alpha_mlp[-2].bias)
        nn.init.zeros_(self.condition_residual_mlp[-1].weight)
        nn.init.zeros_(self.condition_residual_mlp[-1].bias)

    def _prepare_snr(self, snr, B, ref):
        if snr is None:
            snr = torch.full(
                (B,),
                10.0,
                device=ref.device,
                dtype=ref.dtype,
            )
        elif not torch.is_tensor(snr):
            snr = torch.full(
                (B,),
                float(snr),
                device=ref.device,
                dtype=ref.dtype,
            )
        else:
            snr = snr.to(device=ref.device, dtype=ref.dtype)
            if snr.dim() == 0:
                snr = snr.reshape(1).repeat(B)
            elif snr.numel() == 1:
                snr = snr.reshape(1).repeat(B)
            else:
                snr = snr.reshape(B)

        return snr

    def _prepare_cbr(self, target_cbr, B, ref):
        if target_cbr is None:
            cbr = torch.full(
                (B,),
                0.1,
                device=ref.device,
                dtype=ref.dtype,
            )
        elif not torch.is_tensor(target_cbr):
            cbr = torch.full(
                (B,),
                float(target_cbr),
                device=ref.device,
                dtype=ref.dtype,
            )
        else:
            cbr = target_cbr.to(device=ref.device, dtype=ref.dtype)
            if cbr.dim() == 0:
                cbr = cbr.reshape(1).repeat(B)
            elif cbr.numel() == 1:
                cbr = cbr.reshape(1).repeat(B)
            else:
                cbr = cbr.reshape(B)

        return cbr

    def _normalize_condition(self, snr, cbr):
        snr_norm = (snr - self.snr_min) / max(self.snr_max - self.snr_min, 1e-6)
        snr_norm = snr_norm.clamp(0.0, 1.0)

        cbr_norm = (cbr - self.cbr_min) / max(self.cbr_max - self.cbr_min, 1e-6)
        cbr_norm = cbr_norm.clamp(0.0, 1.0)

        cond = torch.stack([snr_norm, cbr_norm], dim=-1)

        return cond, snr_norm, cbr_norm

    def _standardize_token_map(self, x, clamp=3.0):
        x = x - x.mean(dim=(2, 3), keepdim=True)
        x = x / x.std(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        return x.clamp(-float(clamp), float(clamp))

    def _residualize_against_entropy(self, x, entropy_z):
        entropy_ref = entropy_z.detach()
        coeff = (x * entropy_ref).mean(dim=(2, 3), keepdim=True)
        denom = entropy_ref.pow(2).mean(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        return self._standardize_token_map(x - coeff / denom * entropy_ref)

    def _context_structure_map(self, mid_context):
        local_mean = F.avg_pool2d(mid_context, kernel_size=3, stride=1, padding=1)
        return torch.mean(torch.abs(mid_context - local_mean), dim=1, keepdim=True)

    def forward(
        self,
        y,
        mid_feat,
        entropy_map,
        scales_hat,
        snr=None,
        target_cbr=None,
    ):
        """
        Args:
            y:              [B, C, H, W]
            mid_feat:       [B, C, H, W]
            entropy_map:    [B, 1, H, W]
            scales_hat:     [B, C, H, W]
            snr:            scalar / [B]
            target_cbr:     scalar / [B]

        Returns:
            score:          [B, 1, H, W]
            alpha:          [B, 1, 1, 1]
            sensitivity:    [B, 1, H, W]
            fragility:      [B, 1, H, W]
            beta:           [B, 1, 1, 1]
        """
        B, C, H, W = y.shape

        y_in = y.detach() if self.detach_y else y
        mid_in = mid_feat.detach() if self.detach_mid else mid_feat

        mid_context = self.mid_align(mid_in)

        texture_map = torch.mean(
            torch.abs(y_in - F.avg_pool2d(y_in, kernel_size=3, stride=1, padding=1)),
            dim=1,
            keepdim=True,
        )
        texture_norm = normalize_map(texture_map)

        scale_map = torch.log(scales_hat.clamp_min(1e-6)).mean(
            dim=1,
            keepdim=True,
        )

        entropy_norm = normalize_map(entropy_map)
        scale_norm = normalize_map(scale_map)
        entropy_z = self._standardize_token_map(entropy_norm)
        texture_z = self._standardize_token_map(texture_norm)
        context_map = self._context_structure_map(mid_context)
        context_structure_z = self._standardize_token_map(normalize_map(context_map))

        feat = torch.cat(
            [
                y_in,
                mid_context,
                entropy_norm,
                scale_norm,
                texture_norm,
            ],
            dim=1,
        )

        hidden = self.shared(feat)

        sensitivity = self.sensitivity_head(hidden)
        detail_map = self.detail_gain_head(hidden)
        context_gain = self.context_gain_head(hidden)

        # Fragility should be non-negative.
        fragility = F.softplus(self.fragility_head(hidden))

        snr = self._prepare_snr(snr, B, y)
        cbr = self._prepare_cbr(target_cbr, B, y)

        cond, snr_norm, cbr_norm = self._normalize_condition(snr, cbr)

        reliability = self.reliability_mlp(cond).view(B, 1, 1, 1)

        residual_snr_basis = build_snr_condition_basis(
            snr,
            snr_min=self.snr_min,
            snr_max=self.snr_max,
        )
        residual_cond = torch.cat(
            [
                cond,
                residual_snr_basis[:, 1:2],
                residual_snr_basis[:, 3:4],
                (snr_norm * cbr_norm).view(B, 1),
                ((1.0 - snr_norm) * cbr_norm).view(B, 1),
            ],
            dim=-1,
        )
        beta_delta, alpha_delta, score_delta = self.condition_residual_mlp(residual_cond).chunk(3, dim=-1)

        # beta is the penalty strength.
        # Lower reliability means stronger fragility penalty.
        beta = 1.0 - reliability
        beta = (beta + 0.25 * torch.tanh(beta_delta).view(B, 1, 1, 1)).clamp(0.0, 1.5)

        alpha_raw = self.alpha_mlp(cond).view(B, 1, 1, 1)
        alpha_raw = (alpha_raw + 0.25 * torch.tanh(alpha_delta).view(B, 1, 1, 1)).clamp(0.0, 1.0)
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * alpha_raw

        entropy_prior = entropy_map / entropy_map.mean(
            dim=(2, 3),
            keepdim=True,
        ).clamp_min(self.eps)

        entropy_score = torch.log(entropy_prior.clamp_min(self.eps))

        score_delta = torch.tanh(score_delta).view(B, 1, 1, 1)
        sensitivity_z = self._standardize_token_map(sensitivity)
        fragility_z = self._standardize_token_map(fragility)
        detail_z = self._standardize_token_map(detail_map)
        context_gain_z = self._standardize_token_map(context_gain)

        sensitivity_res = self._residualize_against_entropy(sensitivity_z, entropy_z).clamp(-2.0, 2.0)
        texture_res = self._residualize_against_entropy(texture_z, entropy_z).clamp(-2.0, 2.0)
        context_res = self._residualize_against_entropy(context_structure_z + context_gain_z, entropy_z).clamp(-2.0, 2.0)
        detail_res = self._residualize_against_entropy(detail_z + 0.25 * texture_res, entropy_z).clamp(-2.0, 2.0)

        low_snr = (1.0 - snr_norm).view(B, 1, 1, 1)
        high_snr = snr_norm.view(B, 1, 1, 1)
        cbr_level = cbr_norm.view(B, 1, 1, 1)
        budget_pressure = (1.0 - cbr_level).clamp(0.0, 1.0)

        score_mode = getattr(self, "score_mode", "full")
        if score_mode == "entropy_only":
            score = entropy_score
        elif score_mode == "full":
            high_budget = cbr_level
            entropy_weight = (
                0.98
                + 0.14 * low_snr
                + 0.10 * budget_pressure
                - 0.05 * high_snr * high_budget
            ).clamp(0.85, 1.20)
            entropy_anchor = entropy_weight * entropy_score

            structure_bonus = (
                (0.075 + 0.075 * low_snr + 0.040 * budget_pressure) * context_res
                + (0.065 + 0.060 * low_snr + 0.030 * budget_pressure) * sensitivity_res
            )
            detail_bonus = (
                (0.018 + 0.085 * high_snr * high_budget) * detail_res
                + (0.008 + 0.055 * high_snr * high_budget) * texture_res
            )
            residual_bonus = structure_bonus + detail_bonus
            residual_cap = 0.16 + 0.10 * high_budget + 0.06 * low_snr
            residual_bonus = torch.max(
                torch.min(residual_bonus, residual_cap),
                -residual_cap,
            )

            fragility_penalty = beta * (
                0.08 + 0.18 * low_snr + 0.10 * budget_pressure
            ) * fragility_z
            condition_bonus = 0.035 * score_delta * (
                (1.0 + high_snr * high_budget) * detail_res
                + (1.0 + 1.5 * low_snr + 0.5 * budget_pressure) * context_res
            )
            condition_bonus = condition_bonus.clamp(-0.10, 0.10)
            score = entropy_anchor + residual_bonus + condition_bonus - fragility_penalty
            score = score - score.mean(dim=(2, 3), keepdim=True)
            score = score.clamp(-2.5, 2.5)
        else:
            raise ValueError(f"Unsupported score_mode: {score_mode}")

        snr_priority_strength = float(getattr(self, "snr_priority_strength", 0.0))
        cbr_priority_strength = float(getattr(self, "cbr_priority_strength", 0.0))
        if snr_priority_strength != 0.0 or cbr_priority_strength != 0.0:
            low_snr_priority = entropy_norm - scale_norm
            high_snr_priority = texture_norm - scale_norm
            snr_priority_mix = snr_norm.view(B, 1, 1, 1)
            condition_priority = (1.0 - snr_priority_mix) * low_snr_priority + snr_priority_mix * high_snr_priority
            snr_centered = snr_norm.view(B, 1, 1, 1) - 0.5
            cbr_centered = cbr_norm.view(B, 1, 1, 1) - 0.0625
            score = score + snr_priority_strength * snr_centered * condition_priority
            score = score + cbr_priority_strength * cbr_centered * condition_priority

        return score, alpha, sensitivity, fragility, beta


class NTSCC_Hyperprior_SNR(NTC_Hyperprior_MultiLevel):
    def __init__(self, config):
        super().__init__(config)

        self.config = config
        self.channel = Channel(config)

        self.fe = JSCCEncoder_Budget(**config.fe_kwargs)
        self.fe.snr_norm_min = float(getattr(config, "jscc_snr_min", 0.0))
        self.fe.snr_norm_max = float(getattr(config, "jscc_snr_max", 20.0))

        self.context_mode = getattr(config, "context_mode", "all")
        self.score_mode = getattr(config, "score_mode", "full")
        self.no_score_snr = bool(getattr(config, "no_score_snr", False))
        self.no_jscc_snr = bool(getattr(config, "no_jscc_snr", False))
        self.priority_override_mode = None

        self.fe.rate_allocator.use_greedy_fill = getattr(
            config,
            "my_priority_greedy_fill",
            True,
        )

        self.fd = JSCCDecoder_Budget(**config.fd_kwargs)
        self.fd.snr_norm_min = float(getattr(config, "jscc_snr_min", 0.0))
        self.fd.snr_norm_max = float(getattr(config, "jscc_snr_max", 20.0))

        embed_dim = config.fe_kwargs.get("embed_dim", 256)
        if getattr(config, "use_latent_refine", False):
            self.latent_refine = SNRGatedHyperpriorLatentRefine(
                embed_dim=embed_dim,
                hidden=int(getattr(config, "latent_refine_hidden", 128)),
                num_blocks=int(getattr(config, "latent_refine_blocks", 2)),
                snr_min=float(getattr(config, "jscc_snr_min", 1.0)),
                snr_max=float(getattr(config, "jscc_snr_max", 15.0)),
                cbr_min=0.0,
                cbr_max=max(float(max(getattr(config, "cbr_choices", [0.0625]))), 1e-6),
                gate_min=float(getattr(config, "latent_refine_gate_min", 0.10)),
                gate_max=float(getattr(config, "latent_refine_gate_max", 1.00)),
                residual_scale=float(getattr(config, "latent_refine_residual_scale", 1.0)),
                zero_init=bool(getattr(config, "latent_refine_zero_init", True)),
            )
        else:
            self.latent_refine = None

        self.context_fusion = MultiScaleContextFusion(
            embed_dim=embed_dim,
            num_stages=len(config.ga_kwargs.get("embed_dims", [embed_dim] * 4)),
            hidden=128,
        )

        self.transmission_score_head = TransmissionScoreHead(
            embed_dim=embed_dim,
            hidden=128,
            eps=1e-6,
            snr_min=0.0,
            snr_max=20.0,
            cbr_min=0.0,
            cbr_max=1.0,
            alpha_min=0.55,
            alpha_max=0.95,
            detach_y=True,
            detach_mid=True,
        )
        self.transmission_score_head.score_mode = self.score_mode

        if getattr(config, "use_side_info", False):
            self.hyperprior_refinement = Mlp(
                embed_dim * 3,
                embed_dim * 6,
                embed_dim,
            )

    def update_resolution(self, H, W):
        if H != self.H or W != self.W:
            self.ga.update_resolution(H, W)
            self.fe.update_resolution(H // 16, W // 16)
            self.gs.update_resolution(H // 16, W // 16)
            self.fd.update_resolution(H // 16, W // 16)
            self.H = H
            self.W = W

    def forward_NTC(self, input_images, **kwargs):
        return super().forward(input_images, **kwargs)

    def feature_probs_based_Gaussian(self, feature, mean, sigma):
        sigma = sigma.clamp(1e-10, 1e10)

        gaussian = torch.distributions.normal.Normal(mean, sigma)
        prob = gaussian.cdf(feature + 0.5) - gaussian.cdf(feature - 0.5)

        return torch.clamp(prob, 1e-10, 1e10)

    def _build_target_budget(self, target_cbr, num_pixels):
        factor = 2.0
        target_budget = int(round(factor * float(target_cbr) * float(num_pixels)))

        return max(1, target_budget)

    def _hyper_bpp_to_cbr(self, bpp_z, snr_db):
        """Convert hyper-latent bpp to channel-use CBR at the given SNR.

        This mirrors utils.bpp_snr_to_kdivn but stays on-device so the model can
        reserve hyper-latent budget before allocating JSCC symbols.
        """
        if not torch.is_tensor(bpp_z):
            bpp_z = torch.as_tensor(bpp_z, dtype=torch.float32)
        if not torch.is_tensor(snr_db):
            snr_db = torch.as_tensor(snr_db, device=bpp_z.device, dtype=bpp_z.dtype)
        else:
            snr_db = snr_db.to(device=bpp_z.device, dtype=bpp_z.dtype)

        snr_linear = torch.pow(torch.as_tensor(10.0, device=bpp_z.device, dtype=bpp_z.dtype), snr_db / 10.0)
        capacity = torch.log2(1.0 + snr_linear).clamp_min(1e-9)
        return bpp_z / 3.0 / capacity

    def _reserve_hyper_cbr_budget(self, target_cbr, bpp_z, snr, num_pixels):
        """Reserve hyper-latent symbol space before JSCC allocation.

        For mixed-SNR batches, use the lowest SNR as a conservative reservation.
        The remaining integer symbol budget is then passed to the allocator, so
        greedy fill can only consume the JSCC space left after hyper-latent cost.
        """
        snr_for_budget = snr.detach().float().min()
        cbr_z = self._hyper_bpp_to_cbr(bpp_z.detach(), snr_for_budget)

        full_budget = self._build_target_budget(target_cbr, num_pixels)
        hyper_budget = int(math.ceil(float(cbr_z.detach().cpu().item()) * 2.0 * float(num_pixels)))
        target_budget = max(1, full_budget - max(0, hyper_budget))
        target_cbr_y = float(target_budget) / 2.0 / float(num_pixels)
        return target_budget, target_cbr_y, cbr_z

    def _prepare_snr(self, snr, input_images):
        B = input_images.size(0)

        if snr is None:
            snr_value = float(self.channel.chan_param)
            snr = torch.full(
                (B,),
                snr_value,
                device=input_images.device,
                dtype=input_images.dtype,
            )
            return snr, snr_value

        if torch.is_tensor(snr):
            snr = snr.to(device=input_images.device, dtype=input_images.dtype)

            if snr.dim() == 0:
                snr_value = float(snr.detach().cpu().item())
                snr = snr.expand(B)
            elif snr.numel() == 1:
                snr_value = float(snr.reshape(1).detach().cpu().item())
                snr = snr.reshape(1).expand(B)
            else:
                snr = snr.reshape(B)
                snr_value = float(snr.mean().detach().cpu().item())

            return snr, snr_value

        snr_value = float(snr)

        snr = torch.full(
            (B,),
            snr_value,
            device=input_images.device,
            dtype=input_images.dtype,
        )

        return snr, snr_value

    def _align_mid_feature(self, feat, target_size):
        """
        Align one AnalysisTransform intermediate feature to final latent resolution.

        Supports:
            1. BCHW features
            2. BLD token features

        For BLD features:
            - target_size is the spatial size of y: (Hy, Wy)
            - if L == Hy * Wy, reshape to (Hy, Wy)
            - if L == scale^2 * Hy * Wy, reshape to (scale*Hy, scale*Wy)
            - otherwise, try factor search preserving aspect ratio.
        """
        Hy, Wy = target_size

        # ------------------------------------------------------------
        # Case 1: already BCHW
        # ------------------------------------------------------------
        if feat.dim() == 4:
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(
                    feat,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            return feat

        # ------------------------------------------------------------
        # Case 2: BLD -> BCHW
        # ------------------------------------------------------------
        if feat.dim() == 3:
            B, L, D = feat.shape

            # Same spatial size as y
            if L == Hy * Wy:
                Hf, Wf = Hy, Wy

            else:
                ratio = float(L) / float(Hy * Wy)

                scale = int(round(math.sqrt(ratio)))

                # Common pyramid case:
                # L = (scale * Hy) * (scale * Wy)
                if scale >= 1 and scale * scale * Hy * Wy == L:
                    Hf, Wf = Hy * scale, Wy * scale

                else:
                    # Fallback: search factors of L that best preserve target aspect ratio
                    target_aspect = float(Hy) / float(Wy)

                    best_h, best_w = None, None
                    best_err = float("inf")

                    # Search all valid factor pairs h*w=L
                    max_h = int(math.sqrt(L)) + 1

                    for h in range(1, max_h + 1):
                        if L % h != 0:
                            continue

                        w = L // h

                        # Check both (h, w) and (w, h)
                        for hh, ww in [(h, w), (w, h)]:
                            aspect = float(hh) / float(ww)
                            err = abs(math.log(aspect / target_aspect))

                            if err < best_err:
                                best_err = err
                                best_h, best_w = hh, ww

                    if best_h is None:
                        raise ValueError(
                            f"Cannot infer spatial size from BLD feature. "
                            f"feat.shape={feat.shape}, target_size={target_size}, "
                            f"L={L}, Hy*Wy={Hy * Wy}."
                        )

                    Hf, Wf = best_h, best_w

            feat = feat.transpose(1, 2).contiguous().view(B, D, Hf, Wf)

            if (Hf, Wf) != target_size:
                feat = F.interpolate(
                    feat,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )

            return feat

        raise ValueError(
            f"Unsupported outs feature shape: {feat.shape}, dim={feat.dim()}"
        )

    def _select_mid_feature(
        self,
        outs,
        target_size,
        entropy_map=None,
        scales_hat=None,
        snr=None,
        target_cbr=None,
    ):
        """
        Use all AnalysisTransform intermediate outputs as mid-level context.

        Each output is aligned to final latent resolution and then averaged. With the
        current config all AnalysisTransform stages use the same channel dimension,
        so averaging preserves the expected embed_dim input of TransmissionScoreHead.
        """
        if self.context_mode == "learned":
            if not isinstance(outs, (list, tuple)) or len(outs) == 0:
                raise ValueError("context_mode=learned requires non-empty AnalysisTransform outs.")
            if entropy_map is None or scales_hat is None or snr is None or target_cbr is None:
                raise ValueError("context_mode=learned requires entropy_map, scales_hat, snr and target_cbr.")
            aligned = [self._align_mid_feature(feat, target_size) for feat in outs]
            return self.context_fusion(
                aligned,
                entropy_map=entropy_map,
                scales_hat=scales_hat,
                snr=snr,
                target_cbr=target_cbr,
            )

        if not isinstance(outs, (list, tuple)):
            aligned_feat = self._align_mid_feature(outs, target_size)
            if self.context_mode == "none":
                return torch.zeros_like(aligned_feat)
            return aligned_feat

        if len(outs) == 0:
            raise ValueError("AnalysisTransform returned an empty outs list.")

        if self.context_mode == "single":
            return self._align_mid_feature(outs[-1], target_size)

        if self.context_mode == "none":
            return torch.zeros_like(self._align_mid_feature(outs[-1], target_size))

        if self.context_mode != "all":
            raise ValueError(f"Unsupported context_mode: {self.context_mode}")

        aligned = [self._align_mid_feature(feat, target_size) for feat in outs]

        channel_nums = {feat.size(1) for feat in aligned}
        if len(channel_nums) != 1:
            raise ValueError(
                "All AnalysisTransform outs must have the same channel dimension "
                f"before aggregation, got {sorted(channel_nums)}."
            )

        return torch.stack(aligned, dim=0).mean(dim=0)

    def _build_transmission_score(
        self,
        y,
        y_likelihood,
        scales_hat,
        outs,
        snr,
        target_cbr_value,
    ):
        """
        Build CBR-SNR conditioned transmission utility score.

        Returns:
            score:          [B,1,Hy,Wy]
            alpha:          [B,1,1,1]
            entropy_map:    [B,1,Hy,Wy]
            sensitivity:    [B,1,Hy,Wy]
            fragility:      [B,1,Hy,Wy]
            beta:           [B,1,1,1]
        """
        B, C, Hy, Wy = y.shape

        entropy_map = -torch.log2(y_likelihood.clamp_min(1e-9)).sum(
            dim=1,
            keepdim=True,
        )

        mid_feat = self._select_mid_feature(
            outs,
            target_size=(Hy, Wy),
            entropy_map=entropy_map,
            scales_hat=scales_hat,
            snr=snr,
            target_cbr=target_cbr_value,
        )

        (
            score,
            alpha,
            sensitivity,
            fragility,
            beta,
        ) = self.transmission_score_head(
            y=y,
            mid_feat=mid_feat,
            entropy_map=entropy_map,
            scales_hat=scales_hat,
            snr=None if self.no_score_snr else snr,
            target_cbr=target_cbr_value,
        )

        return score, alpha, entropy_map, sensitivity, fragility, beta

    def forward(self, input_images, snr=None, target_cbr=None):
        B, C, H, W = input_images.shape
        num_pixels = H * W * 3
        self.update_resolution(H, W)

        ###############################################################
        # 1. NTC / NTSCC entropy analysis
        ###############################################################
        (
            mse_loss_ntc,
            bpp_y,
            bpp_z,
            x_hat_ntc,
            y,
            y_likelihood,
            scales_hat,
            means_hat,
            outs,
        ) = self.forward_NTC(input_images, return_list=True)

        y_likelihood = self.feature_probs_based_Gaussian(
            y,
            means_hat,
            scales_hat,
        )

        y_hat_ntc = ste_round(y - means_hat) + means_hat

        ###############################################################
        # 2. Build conditional priority 传输效用分数
        # 对于每个 token 要分配多少信道维度
        # 原始信息量 x 信道可靠度 x 失真敏感度
        ###############################################################
        if target_cbr is None:
            idx = torch.randint(
                low=0,
                high=len(self.config.cbr_choices),
                size=(1,),
            ).item()
            target_cbr = self.config.cbr_choices[idx]

        snr, snr_value = self._prepare_snr(snr, input_images)
        target_budget, target_cbr_y, cbr_z = self._reserve_hyper_cbr_budget(
            target_cbr=target_cbr,
            bpp_z=bpp_z,
            snr=snr,
            num_pixels=num_pixels,
        )
        target_cbr_value = float(target_cbr_y)

        (
            transmission_score,
            alpha,
            entropy_map,
            sensitivity_map,
            fragility_map,
            beta,
        ) = self._build_transmission_score(
            y=y,
            y_likelihood=y_likelihood,
            scales_hat=scales_hat,
            outs=outs,
            snr=snr,
            target_cbr_value=target_cbr_value,
        )

        priority_override_mode = getattr(self, "priority_override_mode", None)
        if priority_override_mode == "uniform":
            transmission_score = torch.zeros_like(transmission_score)
        elif priority_override_mode == "shuffled":
            flat_score = transmission_score.flatten(1)
            shuffled = []
            for sample_score in flat_score:
                perm = torch.randperm(sample_score.numel(), device=sample_score.device)
                shuffled.append(sample_score[perm])
            transmission_score = torch.stack(shuffled, dim=0).view_as(transmission_score)
        elif priority_override_mode not in (None, "full"):
            raise ValueError(f"Unsupported priority_override_mode: {priority_override_mode}")

        ###############################################################
        # 3. Budgeted JSCC encoding
        ###############################################################
        jscc_snr = None if self.no_jscc_snr else snr

        (
            s_masked,
            mask_BCHW,
            indexes,
            symbol_cont_map,
            symbol_discrete_map,
            utility_mod,
        ) = self.fe(
            x=y,
            px=y_likelihood.detach(),
            target_budget=target_budget,
            score=transmission_score,
            alpha=alpha,
            snr=jscc_snr,
        )

        ###############################################################
        # 4. Channel transmission
        ###############################################################
        mask_BCHW = mask_BCHW.bool()

        channel_input = torch.masked_select(s_masked, mask_BCHW)

        old_chan_param = self.channel.chan_param
        self.channel.chan_param = snr_value

        if getattr(self.config, "per_image_channel", False) and B > 1:
            s_hat = torch.zeros_like(s_masked)
            for b in range(B):
                sample_mask = mask_BCHW[b]
                sample_input = torch.masked_select(s_masked[b], sample_mask)
                sample_output, _ = self.channel.forward(sample_input)
                s_hat[b][sample_mask] = sample_output
        else:
            channel_output, _ = self.channel.forward(channel_input)
            s_hat = torch.zeros_like(s_masked)
            s_hat[mask_BCHW] = channel_output

        self.channel.chan_param = old_chan_param

        actual_budget = mask_BCHW.float().sum()

        cbr_y = actual_budget / 2.0 / (B * num_pixels)
        cbr_z_total = cbr_z.to(device=cbr_y.device, dtype=cbr_y.dtype)
        cbr_total = cbr_y + cbr_z_total

        ###############################################################
        # 5. JSCC decoding
        ###############################################################
        y_hat_jscc = self.fd(s_hat, indexes, snr=jscc_snr)
        y_hat = y_hat_jscc
        latent_refine_loss = None
        latent_refine_delta = None
        latent_refine_gate = None

        if self.latent_refine is not None:
            y_hat, latent_refine_delta, latent_refine_gate = self.latent_refine(
                y_hat=y_hat_jscc,
                means_hat=means_hat,
                scales_hat=scales_hat,
                entropy_map=entropy_map,
                snr=snr,
                target_cbr=target_cbr,
            )
            y_ref_norm = normalize_map(y_hat)
            y_ntc_norm = normalize_map(y_hat_ntc.detach())
            snr_norm = (snr - float(getattr(self.config, "jscc_snr_min", 1.0))) / max(
                float(getattr(self.config, "jscc_snr_max", 15.0))
                - float(getattr(self.config, "jscc_snr_min", 1.0)),
                1e-6,
            )
            low_snr_weight = (1.0 - snr_norm.clamp(0.0, 1.0)).view(B, 1, 1, 1)
            latent_refine_loss = (
                F.smooth_l1_loss(y_ref_norm, y_ntc_norm, reduction="none")
                .mean(dim=(1, 2, 3), keepdim=True)
                .mul(low_snr_weight)
                .mean()
            )

        if getattr(self.config, "use_side_info", False):
            y_combine = torch.cat(
                [
                    BCHW2BLN(y_hat),
                    BCHW2BLN(means_hat),
                    BCHW2BLN(torch.log(scales_hat.clamp_min(1e-6))),
                ],
                dim=-1,
            )

            y_hat = BLN2BCHW(
                BCHW2BLN(y_hat) + self.hyperprior_refinement(y_combine),
                H // 16,
                W // 16,
            )

        x_hat_ntscc = self.gs(y_hat).clip(0, 1)
        mse_loss_ntscc = self.distortion(input_images, x_hat_ntscc)

        return (
            mse_loss_ntc,
            bpp_y,
            bpp_z,
            mse_loss_ntscc,
            cbr_total,
            x_hat_ntc,
            x_hat_ntscc,
            transmission_score.detach(),
            y,
            y_hat,
            symbol_cont_map.detach(),
            symbol_discrete_map.detach(),
            indexes.detach(),
            y_hat_ntc.detach(),
            entropy_map.detach(),
            sensitivity_map.detach(),
            fragility_map.detach(),
            alpha.detach(),
            beta.detach(),
            utility_mod.detach(),
            s_masked.detach(),
            mask_BCHW.detach(),
            latent_refine_loss,
            latent_refine_delta.detach() if latent_refine_delta is not None else None,
            latent_refine_gate.detach() if latent_refine_gate is not None else None,
            cbr_y.detach(),
            cbr_z_total.detach(),
            torch.as_tensor(target_cbr_y, device=input_images.device, dtype=input_images.dtype),
            torch.as_tensor(target_budget, device=input_images.device, dtype=input_images.dtype),
        )
