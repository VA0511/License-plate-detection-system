# Network definitions needed to run the pretrained models of
# "Bringing Old Photos Back to Life" (Wan et al., CVPR 2020),
# https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life
#
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License (see LICENSE in this folder).
#
# Ported from Global/models/networks.py, Global/models/mapping_model.py,
# Global/models/NonLocal_feature_mapping_model.py, Global/detection_models/networks.py and
# Global/detection_models/antialiasing.py. Only what inference needs is kept (no training code,
# discriminators, losses or option parsing); module structure and names are unchanged so the
# released state dicts load as they are.

import functools
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The values Global/test.py's parameter_set() and the option defaults give the released models.
RESTORATION_OPTIONS = SimpleNamespace(
    mc=64, k_size=4, start_r=1, n_downsample_global=3, ngf=64, input_nc=3, output_nc=3,
    spatio_size=64, feat_dim=-1, use_segmentation_model=False,
    map_mc=512, mapping_n_block=6, mapping_net_dilation=1, mapping_exp=1,
)


def get_norm_layer(norm_type="instance"):
    if norm_type == "instance":
        return functools.partial(nn.InstanceNorm2d, affine=False)
    if norm_type == "batch":
        return functools.partial(nn.BatchNorm2d, affine=True)
    raise NotImplementedError(f"normalization layer [{norm_type}] is not found")


# ---------------------------------------------------------------------- restoration (VAE + mapping)


class ResnetBlock(nn.Module):
    def __init__(self, dim, padding_type, norm_layer, opt, activation=nn.ReLU(True), use_dropout=False, dilation=1):
        super().__init__()
        self.opt = opt
        self.dilation = dilation
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, activation, use_dropout)

    def build_conv_block(self, dim, padding_type, norm_layer, activation, use_dropout):
        pads = {"reflect": nn.ReflectionPad2d, "replicate": nn.ReplicationPad2d}
        conv_block = []
        p = 0
        if padding_type in pads:
            conv_block += [pads[padding_type](self.dilation)]
        elif padding_type == "zero":
            p = self.dilation
        else:
            raise NotImplementedError(f"padding [{padding_type}] is not implemented")
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, dilation=self.dilation), norm_layer(dim),
                       activation]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]
        p = 0
        if padding_type in pads:
            conv_block += [pads[padding_type](1)]
        else:
            p = 1
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, dilation=1), norm_layer(dim)]
        return nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)


class GlobalGenerator_DCDCv2(nn.Module):
    """VAE encoder/decoder: photo <-> latent space (A: old photos, B: clean photos)."""

    def __init__(self, input_nc, output_nc, ngf=64, k_size=3, n_downsampling=8, norm_layer=nn.BatchNorm2d,
                 padding_type="reflect", opt=None):
        super().__init__()
        activation = nn.ReLU(True)

        def resblock(dim):
            return ResnetBlock(dim, padding_type=padding_type, activation=activation, norm_layer=norm_layer, opt=opt)

        model = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, min(ngf, opt.mc), kernel_size=7, padding=0),
                 norm_layer(ngf), activation]
        for i in range(opt.start_r):
            mult = 2 ** i
            model += [nn.Conv2d(min(ngf * mult, opt.mc), min(ngf * mult * 2, opt.mc), kernel_size=k_size, stride=2,
                                padding=1),
                      norm_layer(min(ngf * mult * 2, opt.mc)), activation]
        for i in range(opt.start_r, n_downsampling - 1):
            mult = 2 ** i
            model += [nn.Conv2d(min(ngf * mult, opt.mc), min(ngf * mult * 2, opt.mc), kernel_size=k_size, stride=2,
                                padding=1),
                      norm_layer(min(ngf * mult * 2, opt.mc)), activation]
            model += [resblock(min(ngf * mult * 2, opt.mc)), resblock(min(ngf * mult * 2, opt.mc))]
        mult = 2 ** (n_downsampling - 1)
        if opt.spatio_size == 32:
            model += [nn.Conv2d(min(ngf * mult, opt.mc), min(ngf * mult * 2, opt.mc), kernel_size=k_size, stride=2,
                                padding=1),
                      norm_layer(min(ngf * mult * 2, opt.mc)), activation]
        if opt.spatio_size == 64:
            model += [resblock(min(ngf * mult * 2, opt.mc))]
        model += [resblock(min(ngf * mult * 2, opt.mc))]
        if opt.feat_dim > 0:
            model += [nn.Conv2d(min(ngf * mult * 2, opt.mc), opt.feat_dim, 1, 1)]
        self.encoder = nn.Sequential(*model)

        model = []
        if opt.feat_dim > 0:
            model += [nn.Conv2d(opt.feat_dim, min(ngf * mult * 2, opt.mc), 1, 1)]
        o_pad = 0 if k_size == 4 else 1
        mult = 2 ** n_downsampling
        model += [resblock(min(ngf * mult, opt.mc))]
        if opt.spatio_size == 32:
            model += [nn.ConvTranspose2d(min(ngf * mult, opt.mc), min(int(ngf * mult / 2), opt.mc), kernel_size=k_size,
                                         stride=2, padding=1, output_padding=o_pad),
                      norm_layer(min(int(ngf * mult / 2), opt.mc)), activation]
        if opt.spatio_size == 64:
            model += [resblock(min(ngf * mult, opt.mc))]
        for i in range(1, n_downsampling - opt.start_r):
            mult = 2 ** (n_downsampling - i)
            model += [resblock(min(ngf * mult, opt.mc)), resblock(min(ngf * mult, opt.mc))]
            model += [nn.ConvTranspose2d(min(ngf * mult, opt.mc), min(int(ngf * mult / 2), opt.mc), kernel_size=k_size,
                                         stride=2, padding=1, output_padding=o_pad),
                      norm_layer(min(int(ngf * mult / 2), opt.mc)), activation]
        for i in range(n_downsampling - opt.start_r, n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [nn.ConvTranspose2d(min(ngf * mult, opt.mc), min(int(ngf * mult / 2), opt.mc), kernel_size=k_size,
                                         stride=2, padding=1, output_padding=o_pad),
                      norm_layer(min(int(ngf * mult / 2), opt.mc)), activation]
        model += [nn.ReflectionPad2d(3), nn.Conv2d(min(ngf, opt.mc), output_nc, kernel_size=7, padding=0)]
        if not opt.use_segmentation_model:
            model += [nn.Tanh()]
        self.decoder = nn.Sequential(*model)

    def forward(self, input, flow="enc_dec"):
        if flow == "enc":
            return self.encoder(input)
        if flow == "dec":
            return self.decoder(input)
        return self.decoder(self.encoder(input))


def _mapping_head(mc, norm_layer, activation):
    model, tmp_nc = [], 64
    for i in range(4):
        ic, oc = min(tmp_nc * (2 ** i), mc), min(tmp_nc * (2 ** (i + 1)), mc)
        model += [nn.Conv2d(ic, oc, 3, 1, 1), norm_layer(oc), activation]
    return model


def _mapping_tail(mc, norm_layer, activation):
    model = []
    for i in range(3):
        ic, oc = min(64 * (2 ** (4 - i)), mc), min(64 * (2 ** (3 - i)), mc)
        model += [nn.Conv2d(ic, oc, 3, 1, 1), norm_layer(oc), activation]
    return model + [nn.Conv2d(128, 64, 3, 1, 1)]


class Mapping_Model(nn.Module):
    """Latent mapping for photos without scratches (unstructured damage: noise, blur, fading)."""

    def __init__(self, nc, mc=64, n_blocks=3, norm="instance", padding_type="reflect", opt=None):
        super().__init__()
        norm_layer, activation = get_norm_layer(norm), nn.ReLU(True)
        model = _mapping_head(mc, norm_layer, activation)
        model += [ResnetBlock(mc, padding_type=padding_type, activation=activation, norm_layer=norm_layer, opt=opt,
                              dilation=opt.mapping_net_dilation) for _ in range(n_blocks)]
        model += _mapping_tail(mc, norm_layer, activation)
        self.model = nn.Sequential(*model)

    def forward(self, input):
        return self.model(input)


class Patch_Attention_4(nn.Module):
    """Fills masked (scratched) feature patches with the most similar unmasked patch."""

    def __init__(self, in_channels, inter_channels, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.F_Combine = nn.Conv2d(in_channels=1025, out_channels=512, kernel_size=3, stride=1, padding=1, bias=True)
        self.res_block = nn.Sequential(ResnetBlock(inter_channels, padding_type="reflect", activation=nn.ReLU(True),
                                                   norm_layer=get_norm_layer("instance"), opt=None))

    @staticmethod
    def Hard_Compose(input, dim, index):
        views = [input.size(0)] + [1 if i != dim else -1 for i in range(1, len(input.size()))]
        expanse = list(input.size())
        expanse[0] = -1
        expanse[dim] = -1
        return torch.gather(input, dim, index.view(views).expand(expanse))

    def inference_forward(self, z, mask):  # memory-saving inference path of the original code
        x = self.res_block(z)
        b, c, h, w = x.shape
        mask = F.interpolate(mask, (h, w), mode="bilinear")
        mask[mask > 0] = 1.0
        mask_unfold = F.unfold(mask, kernel_size=(self.patch_size, self.patch_size), padding=0, stride=self.patch_size)
        non_mask_region = (torch.mean(mask_unfold, dim=1, keepdim=True) > 0.6).float()[0, 0, :]
        mask_index = torch.nonzero(non_mask_region, as_tuple=True)[0]
        unmask_index = torch.nonzero(non_mask_region != 1, as_tuple=True)[0]
        if len(mask_index) == 0 or len(unmask_index) == 0:
            composed_fold = x
        else:
            x_unfold = F.unfold(x, kernel_size=(self.patch_size, self.patch_size), padding=0, stride=self.patch_size)
            query = F.normalize(torch.index_select(x_unfold, 2, mask_index).permute(0, 2, 1), dim=2)
            key_patch = torch.index_select(x_unfold, 2, unmask_index)
            correlation = F.softmax(torch.bmm(query, F.normalize(key_patch, dim=1)), dim=2)
            _, max_arg = torch.max(correlation, dim=2)
            x_unfold[:, :, mask_index] = self.Hard_Compose(key_patch, 2, max_arg)
            composed_fold = F.fold(x_unfold, output_size=(h, w), kernel_size=(self.patch_size, self.patch_size),
                                   padding=0, stride=self.patch_size)
        return self.F_Combine(torch.cat((z, composed_fold, mask), dim=1))


class Mapping_Model_with_mask_2(nn.Module):
    """Latent mapping for scratched photos: multi-scale patch attention (the original "HR" model)."""

    def __init__(self, nc, mc=64, n_blocks=3, norm="instance", padding_type="reflect", opt=None):
        super().__init__()
        norm_layer, activation = get_norm_layer(norm), nn.ReLU(True)

        def blocks():
            return [ResnetBlock(mc, padding_type=padding_type, activation=activation, norm_layer=norm_layer, opt=opt,
                                dilation=opt.mapping_net_dilation) for _ in range(2)]

        self.before_NL = nn.Sequential(*(_mapping_head(mc, norm_layer, activation) + blocks()))
        self.NL_scale_1 = Patch_Attention_4(mc, mc, 8)
        self.res_block_1 = nn.Sequential(*blocks())
        self.NL_scale_2 = Patch_Attention_4(mc, mc, 4)
        self.res_block_2 = nn.Sequential(*blocks())
        self.NL_scale_3 = Patch_Attention_4(mc, mc, 2)
        self.after_NL = nn.Sequential(*(blocks() + _mapping_tail(mc, norm_layer, activation)))

    def inference_forward(self, input, mask):
        x = self.before_NL(input)
        x = self.NL_scale_1.inference_forward(x, mask)
        x = self.res_block_1(x)
        x = self.NL_scale_2.inference_forward(x, mask)
        x = self.res_block_2(x)
        x = self.NL_scale_3.inference_forward(x, mask)
        return self.after_NL(x)


def build_generator(opt=RESTORATION_OPTIONS) -> GlobalGenerator_DCDCv2:
    return GlobalGenerator_DCDCv2(opt.input_nc, opt.output_nc, opt.ngf, opt.k_size, opt.n_downsample_global,
                                  get_norm_layer("instance"), opt=opt)


def build_mapping(with_scratch: bool, opt=RESTORATION_OPTIONS) -> nn.Module:
    nc = min(opt.ngf * 2 ** opt.n_downsample_global, opt.mc)
    cls = Mapping_Model_with_mask_2 if with_scratch else Mapping_Model
    return cls(nc, opt.map_mc, n_blocks=opt.mapping_n_block, opt=opt)


# ---------------------------------------------------------------------- scratch detection (U-Net)


class Downsample(nn.Module):
    # Anti-aliased downsampling, https://github.com/adobe/antialiased-cnns
    def __init__(self, pad_type="reflect", filt_size=3, stride=2, channels=None, pad_off=0):
        super().__init__()
        self.filt_size, self.pad_off, self.stride, self.channels = filt_size, pad_off, stride, channels
        pad_sizes = [int(1.0 * (filt_size - 1) / 2), int(np.ceil(1.0 * (filt_size - 1) / 2)),
                     int(1.0 * (filt_size - 1) / 2), int(np.ceil(1.0 * (filt_size - 1) / 2))]
        self.pad_sizes = [p + pad_off for p in pad_sizes]
        a = {1: [1.0], 2: [1.0, 1.0], 3: [1.0, 2.0, 1.0], 4: [1.0, 3.0, 3.0, 1.0], 5: [1.0, 4.0, 6.0, 4.0, 1.0],
             6: [1.0, 5.0, 10.0, 10.0, 5.0, 1.0], 7: [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0]}[filt_size]
        a = np.array(a)
        filt = torch.Tensor(a[:, None] * a[None, :])
        self.register_buffer("filt", (filt / torch.sum(filt))[None, None, :, :].repeat((channels, 1, 1, 1)))
        self.pad = {"reflect": nn.ReflectionPad2d, "replicate": nn.ReplicationPad2d, "zero": nn.ZeroPad2d}[pad_type](
            self.pad_sizes)

    def forward(self, inp):
        if self.filt_size == 1:
            src = inp if self.pad_off == 0 else self.pad(inp)
            return src[:, :, :: self.stride, :: self.stride]
        return F.conv2d(self.pad(inp), self.filt, stride=self.stride, groups=inp.shape[1])


class UNetConvBlock(nn.Module):
    def __init__(self, conv_num, in_size, out_size, padding, batch_norm):
        super().__init__()
        block = []
        for _ in range(conv_num):
            block += [nn.ReflectionPad2d(padding=int(padding)), nn.Conv2d(in_size, out_size, kernel_size=3, padding=0)]
            if batch_norm:
                block.append(nn.BatchNorm2d(out_size))
            block.append(nn.LeakyReLU(0.2, True))
            in_size = out_size
        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)


class UNetUpBlock(nn.Module):
    def __init__(self, conv_num, in_size, out_size, up_mode, padding, batch_norm):
        super().__init__()
        if up_mode == "upconv":
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2)
        else:
            self.up = nn.Sequential(nn.Upsample(mode="bilinear", scale_factor=2, align_corners=False),
                                    nn.ReflectionPad2d(1), nn.Conv2d(in_size, out_size, kernel_size=3, padding=0))
        self.conv_block = UNetConvBlock(conv_num, in_size, out_size, padding, batch_norm)

    @staticmethod
    def center_crop(layer, target_size):
        _, _, height, width = layer.size()
        dy, dx = (height - target_size[0]) // 2, (width - target_size[1]) // 2
        return layer[:, :, dy: dy + target_size[0], dx: dx + target_size[1]]

    def forward(self, x, bridge):
        up = self.up(x)
        return self.conv_block(torch.cat([up, self.center_crop(bridge, up.shape[2:])], 1))


class UNet(nn.Module):
    """Scratch detector: grayscale photo in, scratch logit map out."""

    def __init__(self, in_channels=1, out_channels=1, depth=4, conv_num=2, wf=6, padding=True, batch_norm=True,
                 up_mode="upsample", with_tanh=False, antialiasing=True):
        super().__init__()
        self.padding = padding
        self.depth = depth - 1
        self.first = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(in_channels, 2 ** wf, kernel_size=7),
                                   nn.LeakyReLU(0.2, True))
        prev = 2 ** wf
        self.down_path, self.down_sample = nn.ModuleList(), nn.ModuleList()
        for i in range(depth):
            if antialiasing:
                self.down_sample.append(nn.Sequential(nn.ReflectionPad2d(1),
                                                      nn.Conv2d(prev, prev, kernel_size=3, stride=1, padding=0),
                                                      nn.BatchNorm2d(prev), nn.LeakyReLU(0.2, True),
                                                      Downsample(channels=prev, stride=2)))
            else:
                self.down_sample.append(nn.Sequential(nn.ReflectionPad2d(1),
                                                      nn.Conv2d(prev, prev, kernel_size=4, stride=2, padding=0),
                                                      nn.BatchNorm2d(prev), nn.LeakyReLU(0.2, True)))
            self.down_path.append(UNetConvBlock(conv_num, prev, 2 ** (wf + i + 1), padding, batch_norm))
            prev = 2 ** (wf + i + 1)
        self.up_path = nn.ModuleList()
        for i in reversed(range(depth)):
            self.up_path.append(UNetUpBlock(conv_num, prev, 2 ** (wf + i), up_mode, padding, batch_norm))
            prev = 2 ** (wf + i)
        last = [nn.ReflectionPad2d(1), nn.Conv2d(prev, out_channels, kernel_size=3)]
        self.last = nn.Sequential(*(last + ([nn.Tanh()] if with_tanh else [])))

    def forward(self, x):
        x = self.first(x)
        blocks = []
        for i, down_block in enumerate(self.down_path):
            blocks.append(x)
            x = down_block(self.down_sample[i](x))
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])
        return self.last(x)
