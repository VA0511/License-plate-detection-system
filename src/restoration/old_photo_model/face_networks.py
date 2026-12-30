# Network definition needed to run the pretrained face-enhancement model (stage 3).
#
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License (see LICENSE in this folder).
#
# Ported from Face_Enhancement/models/networks/generator.py, architecture.py and normalization.py,
# with the options the released checkpoint (Setting_9_epoch_100) was run with: SPADE generator,
# ngf 64, norm_G spectralspadesyncbatch3x3, load size 256, no parsing map, injection in all layers.
# Only inference is kept: synchronized batch norm becomes plain BatchNorm2d (same state dict, eval
# mode only), no discriminator, encoder or losses; module names are unchanged so the released state
# dict loads as it is.

import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

NORM_G = "spectralspadesyncbatch3x3"


class SPADE(nn.Module):
    def __init__(self, config_text: str, norm_nc: int):
        super().__init__()
        parsed = re.search(r"spade(\D+)(\d)x\d", config_text)
        param_free_norm_type, ks = str(parsed.group(1)), int(parsed.group(2))
        if param_free_norm_type == "instance":
            self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False)
        elif param_free_norm_type in ("syncbatch", "batch"):
            self.param_free_norm = nn.BatchNorm2d(norm_nc, affine=False)
        else:
            raise ValueError(f"{param_free_norm_type} is not a recognized param-free norm type in SPADE")
        nhidden = 128
        pw = ks // 2
        self.mlp_shared = nn.Sequential(nn.Conv2d(3, nhidden, kernel_size=ks, padding=pw), nn.ReLU())
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)

    def forward(self, x, degraded_image):
        normalized = self.param_free_norm(x)
        degraded_face = F.interpolate(degraded_image, size=x.size()[2:], mode="bilinear")
        actv = self.mlp_shared(degraded_face)
        return normalized * (1 + self.mlp_gamma(actv)) + self.mlp_beta(actv)


class SPADEResnetBlock(nn.Module):
    def __init__(self, fin: int, fout: int, norm_g: str = NORM_G):
        super().__init__()
        self.learned_shortcut = fin != fout
        fmiddle = min(fin, fout)
        self.conv_0 = nn.Conv2d(fin, fmiddle, kernel_size=3, padding=1)
        self.conv_1 = nn.Conv2d(fmiddle, fout, kernel_size=3, padding=1)
        if self.learned_shortcut:
            self.conv_s = nn.Conv2d(fin, fout, kernel_size=1, bias=False)
        if "spectral" in norm_g:
            self.conv_0 = spectral_norm(self.conv_0)
            self.conv_1 = spectral_norm(self.conv_1)
            if self.learned_shortcut:
                self.conv_s = spectral_norm(self.conv_s)
        spade_config_str = norm_g.replace("spectral", "")
        self.norm_0 = SPADE(spade_config_str, fin)
        self.norm_1 = SPADE(spade_config_str, fmiddle)
        if self.learned_shortcut:
            self.norm_s = SPADE(spade_config_str, fin)

    def forward(self, x, degraded_image):
        x_s = self.conv_s(self.norm_s(x, degraded_image)) if self.learned_shortcut else x
        dx = self.conv_0(F.leaky_relu(self.norm_0(x, degraded_image), 2e-1))
        dx = self.conv_1(F.leaky_relu(self.norm_1(dx, degraded_image), 2e-1))
        return x_s + dx


class SPADEGenerator(nn.Module):
    """Restores an aligned face (3 x load_size x load_size, values -1..1) from the degraded face."""

    def __init__(self, ngf: int = 64, load_size: int = 256, norm_g: str = NORM_G):
        super().__init__()
        nf = ngf
        self.sw = self.sh = load_size // (2 ** 5)  # num_upsampling_layers "normal", aspect ratio 1
        self.fc = nn.Conv2d(3, 16 * nf, 3, padding=1)
        self.head_0 = SPADEResnetBlock(16 * nf, 16 * nf, norm_g)
        self.G_middle_0 = SPADEResnetBlock(16 * nf, 16 * nf, norm_g)
        self.G_middle_1 = SPADEResnetBlock(16 * nf, 16 * nf, norm_g)
        self.up_0 = SPADEResnetBlock(16 * nf, 8 * nf, norm_g)
        self.up_1 = SPADEResnetBlock(8 * nf, 4 * nf, norm_g)
        self.up_2 = SPADEResnetBlock(4 * nf, 2 * nf, norm_g)
        self.up_3 = SPADEResnetBlock(2 * nf, 1 * nf, norm_g)
        self.conv_img = nn.Conv2d(nf, 3, 3, padding=1)
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, degraded_image):
        x = F.interpolate(degraded_image, size=(self.sh, self.sw), mode="bilinear")
        x = self.fc(x)
        x = self.head_0(x, degraded_image)
        x = self.up(x)
        x = self.G_middle_0(x, degraded_image)
        x = self.G_middle_1(x, degraded_image)
        x = self.up(x)
        x = self.up_0(x, degraded_image)
        x = self.up(x)
        x = self.up_1(x, degraded_image)
        x = self.up(x)
        x = self.up_2(x, degraded_image)
        x = self.up(x)
        x = self.up_3(x, degraded_image)
        x = self.conv_img(F.leaky_relu(x, 2e-1))
        return torch.tanh(x)
