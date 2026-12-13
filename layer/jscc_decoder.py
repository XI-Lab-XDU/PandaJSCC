import math
import torch.nn as nn
import torch
from layer.layers import BasicLayerDec, Mlp
from timm.models.layers import trunc_normal_
import numpy as np


class RateAdaptionDecoder(nn.Module):
    def __init__(self, channel_num, rate_choice, mode="CHW"):
        super(RateAdaptionDecoder, self).__init__()
        self.C = channel_num
        self.rate_choice = rate_choice
        self.rate_num = len(rate_choice)
        self.weight = nn.Parameter(
            torch.zeros(self.rate_num, max(self.rate_choice), self.C)
        )
        self.bias = nn.Parameter(torch.zeros(self.rate_num, self.C))
        torch.nn.init.kaiming_normal_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.rate_num)
        torch.nn.init.uniform_(self.bias, -bound, bound)
        # trunc_normal_(self.weight_bias, std=.02)

    def forward(self, x, indexes):
        B, _, H, W = x.size()
        x_BLC = x.flatten(2).permute(0, 2, 1)
        w = torch.index_select(self.weight, 0, indexes).reshape(
            B, H * W, max(self.rate_choice), self.C
        )
        b = torch.index_select(self.bias, 0, indexes).reshape(B, H * W, self.C)
        # print(w.dtype)
        # print(b.dtype)
        # print(x_BLC.dtype)
        x_BLC = torch.matmul(x_BLC.unsqueeze(2), w).squeeze() + b  # BLN
        out = x_BLC.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        return out


class JSCCDecoder(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        depths=[1, 1, 1],
        input_resolution=(16, 16),
        num_heads=[8, 8, 8],
        window_size=(8, 16, 16),
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        rate_choice=[0, 128, 256],
    ):
        super(JSCCDecoder, self).__init__()
        self.layers = nn.ModuleList()
        for i_layer in range(len(depths)):
            layer = BasicLayerDec(
                dim=embed_dim,
                out_dim=embed_dim,
                input_resolution=input_resolution,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                upsample=None,
            )
            self.layers.append(layer)
        self.embed_dim = embed_dim
        self.rate_adaption = RateAdaptionDecoder(embed_dim, rate_choice)
        self.rate_choice = rate_choice
        self.rate_num = len(rate_choice)
        self.register_buffer(
            "rate_choice_tensor", torch.tensor(np.asarray(rate_choice))
        )
        self.rate_token = nn.Parameter(torch.zeros(self.rate_num, embed_dim))
        trunc_normal_(self.rate_token, std=0.02)

    def forward(self, x, indexes):
        B, _, H, W = x.size()
        x = self.rate_adaption(x, indexes)

        x_BLC = x.flatten(2).permute(0, 2, 1)
        rate_token = torch.index_select(self.rate_token, 0, indexes)  # BL, N
        rate_token = rate_token.reshape(B, H * W, self.embed_dim)

        x_BLC = x_BLC + rate_token
        for layer in self.layers:
            x_BLC = layer(x_BLC.contiguous())
        x_BCHW = x_BLC.reshape(B, H, W, self.embed_dim).permute(0, 3, 1, 2)
        return x_BCHW

    def update_resolution(self, H, W):
        self.input_resolution = (H, W)
        for i_layer, layer in enumerate(self.layers):
            layer.update_resolution(H, W)


class JSCCDecoder_SNR(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        depths=[1, 1, 1],
        input_resolution=(16, 16),
        num_heads=[8, 8, 8],
        window_size=(8, 16, 16),
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        rate_choice=[0, 128, 256],
        snr_norm=10.0,
    ):
        super(JSCCDecoder_SNR, self).__init__()
        self.layers = nn.ModuleList()
        for i_layer in range(len(depths)):
            layer = BasicLayerDec(
                dim=embed_dim,
                out_dim=embed_dim,
                input_resolution=input_resolution,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                norm_layer=norm_layer,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                upsample=None,
            )
            self.layers.append(layer)
        self.embed_dim = embed_dim
        self.snr_norm = snr_norm
        self.rate_adaption = RateAdaptionDecoder(embed_dim, rate_choice)
        self.rate_choice = rate_choice
        self.rate_num = len(rate_choice)
        self.register_buffer(
            "rate_choice_tensor", torch.tensor(np.asarray(rate_choice))
        )
        self.rate_token = nn.Parameter(torch.zeros(self.rate_num, embed_dim))
        trunc_normal_(self.rate_token, std=0.02)

        self.snr_embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )
        self.snr_refine = Mlp(embed_dim * 2, embed_dim * 8, embed_dim)
        self.snr_refine_gate = nn.Parameter(torch.zeros(1))
        self.snr_token_gate = nn.Parameter(torch.zeros(1))

    def _build_snr_token(self, snr, B, L, device, dtype):
        if snr is None:
            snr = torch.zeros(B, 1, device=device, dtype=dtype)
        elif not torch.is_tensor(snr):
            snr = torch.full((B, 1), float(snr), device=device, dtype=dtype)
        else:
            snr = snr.to(device=device, dtype=dtype)
            if snr.dim() == 0:
                snr = snr.view(1, 1).expand(B, 1)
            elif snr.dim() == 1:
                if snr.numel() == 1:
                    snr = snr.view(1, 1).expand(B, 1)
                else:
                    snr = snr.view(B, 1)
            else:
                snr = snr.view(B, 1)

        snr = snr / self.snr_norm
        snr_token = self.snr_embed(snr)
        return snr_token[:, None, :].expand(B, L, self.embed_dim)

    def forward(self, x, indexes, snr=None):
        B, _, H, W = x.size()
        x = self.rate_adaption(x, indexes)

        x_BLC = x.flatten(2).permute(0, 2, 1)
        rate_token = torch.index_select(self.rate_token, 0, indexes)  # BL, N
        rate_token = rate_token.reshape(B, H * W, self.embed_dim)

        x_BLC = x_BLC + rate_token
        snr_token = self._build_snr_token(snr, B, H * W, x.device, x.dtype)
        x_BLC = x_BLC + self.snr_token_gate * snr_token
        snr_refine = self.snr_refine(torch.cat([x_BLC, snr_token], dim=-1))
        x_BLC = x_BLC + self.snr_refine_gate * snr_refine

        for layer in self.layers:
            x_BLC = layer(x_BLC.contiguous())
        x_BCHW = x_BLC.reshape(B, H, W, self.embed_dim).permute(0, 3, 1, 2)
        return x_BCHW

    def update_resolution(self, H, W):
        self.input_resolution = (H, W)
        for i_layer, layer in enumerate(self.layers):
            layer.update_resolution(H, W)
