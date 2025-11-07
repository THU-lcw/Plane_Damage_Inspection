import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from typing import Optional, Tuple
import argparse


from ADISA_GAN import functions


class ConvBlock(nn.Sequential):
    """
    Convolutional Block: Conv2d -> BatchNorm2d -> LeakyReLU
    """

    def __init__(self, in_channel: int, out_channel: int, ker_size: int, padd: int, stride: int):
        super(ConvBlock, self).__init__()
        self.add_module('conv', nn.Conv2d(in_channel, out_channel, kernel_size=ker_size, stride=stride, padding=padd)),
        self.add_module('norm', nn.BatchNorm2d(out_channel)),
        self.add_module('LeakyRelu', nn.LeakyReLU(0.2, inplace=True))



class Discriminator(nn.Module):
    """
    Discriminator model for ADISA-GAN.
    Includes the Damage Feature Capture Module (DFCM) by concatenating
    spatial trend maps to the feature maps after the head.
    """

    def __init__(self, opt: argparse.Namespace):
        super(Discriminator, self).__init__()
        self.opt = opt
        self.is_cuda = torch.cuda.is_available()
        N = int(opt.nfc)

        # Head: (nc_im) -> N
        self.head = ConvBlock(opt.nc_im, N, opt.ker_size, 0, 1)

        self.body = nn.Sequential()


        N_in = N + 8


        N_prev = N_in


        for i in range(opt.num_layer - 2):
            N_out = int(opt.nfc / pow(2, (i + 1)))

            block_in_channels = N_in if i == 0 else N_prev
            block_out_channels = max(N_out, opt.min_nfc)

            block = ConvBlock(block_in_channels,
                              block_out_channels,
                              opt.ker_size, 0, 1)

            self.body.add_module('block%d' % (i + 1), block)

            N_prev = block_out_channels

            # Tail: (N_prev) -> 1
        self.tail = nn.Conv2d(N_prev, 1, kernel_size=opt.ker_size, stride=1, padding=0)


        self.register_buffer('_spatial_maps', torch.empty(0), persistent=False)

    def _get_spatial_maps(self, h: int, w: int, device: torch.device) -> torch.Tensor:

        maps = []

        # 1. Up (y from 1 to 0)
        maps.append(torch.linspace(1, 0, h, device=device).unsqueeze(1).repeat(1, w))
        # 2. Down (y from 0 to 1)
        maps.append(torch.linspace(0, 1, h, device=device).unsqueeze(1).repeat(1, w))
        # 3. Left (x from 1 to 0)
        maps.append(torch.linspace(1, 0, w, device=device).unsqueeze(0).repeat(h, 1))
        # 4. Right (x from 0 to 1)
        maps.append(torch.linspace(0, 1, w, device=device).unsqueeze(0).repeat(h, 1))

        y_norm = torch.linspace(1, 0, h, device=device).unsqueeze(1).repeat(1, w)  # 1 (top) to 0 (bottom)
        x_norm = torch.linspace(1, 0, w, device=device).unsqueeze(0).repeat(h, 1)  # 1 (left) to 0 (right)
        y_norm_inv = 1 - y_norm
        x_norm_inv = 1 - x_norm

        # 5. Top-Left ( (1-x) + (1-y) ) -> (x_norm + y_norm)
        maps.append((x_norm + y_norm) / 2.0)
        # 6. Bottom-Right ( x + y ) -> (x_norm_inv + y_norm_inv)
        maps.append((x_norm_inv + y_norm_inv) / 2.0)
        # 7. Top-Right ( x + (1-y) ) -> (x_norm_inv + y_norm)
        maps.append((x_norm_inv + y_norm) / 2.0)
        # 8. Bottom-Left ( (1-x) + y ) -> (x_norm + y_norm_inv)
        maps.append((x_norm + y_norm_inv) / 2.0)

        return torch.stack(maps, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Head
        x = self.head(x)  # [b, N, h, w]


        b, c, h, w = x.shape

        if self._spatial_maps.shape[0] == 0 or self._spatial_maps.shape[1:] != (h, w):
            self._spatial_maps = self._get_spatial_maps(h, w, x.device)  # [8, h, w]

        spatial_maps_batch = self._spatial_maps.unsqueeze(0).expand(b, -1, -1, -1)

        x = torch.cat([x, spatial_maps_batch], dim=1)  # [b, N+8, h, w]


        x = self.body(x)
        x = self.tail(x)
        return x




class Generator(nn.Module):
    """
    Generator model for ADISA-GAN.
    """

    def __init__(self, opt: argparse.Namespace):
        super(Generator, self).__init__()
        self.opt = opt
        self.is_cuda = torch.cuda.is_available()
        N = int(opt.nfc)

        self.head = ConvBlock(opt.nc_im, N, opt.ker_size, 0, 1)

        self.body = nn.Sequential()
        N_prev = N
        for i in range(opt.num_layer - 2):
            N_out = int(opt.nfc / pow(2, (i + 1)))
            block_out_channels = max(N_out, opt.min_nfc)

            block = ConvBlock(N_prev, block_out_channels, opt.ker_size, 0, 1)
            self.body.add_module('block%d' % (i + 1), block)

            N_prev = block_out_channels

        self.tail = nn.Sequential(
            nn.Conv2d(N_prev, opt.nc_im, kernel_size=opt.ker_size, stride=1, padding=0),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor]) -> torch.Tensor:
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)

        # Residual connection
        if y is not None:
            if x.shape[2] != y.shape[2] or x.shape[3] != y.shape[3]:

                ind = int((y.shape[2] - x.shape[2]) / 2)
                y = y[:, :, ind:(y.shape[2] - ind), ind:(y.shape[3] - ind)]

            x = x + y
        return x


def weights_init(m: nn.Module):
    """
    Initialize model weights.
    """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm2d') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)