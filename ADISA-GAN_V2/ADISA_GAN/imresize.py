import torch
import torch.nn.functional as F
from typing import Optional, Tuple
import argparse

def imresize(img: torch.Tensor, scale: float, opt: argparse.Namespace) -> torch.Tensor:
    """
    Resize image tensor using bicubic interpolation by a scale factor.
    """
    return F.interpolate(img, scale_factor=scale, mode='bicubic', align_corners=True)

def imresize_to_shape(img: torch.Tensor, output_shape: Tuple[int, int], opt: argparse.Namespace) -> torch.Tensor:
    """
    Resize image tensor to a specific shape using bicubic interpolation.
    """
    return F.interpolate(img, size=output_shape, mode='bicubic', align_corners=True)

