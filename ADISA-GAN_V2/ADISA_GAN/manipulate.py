import torch
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt
from typing import List, Tuple
import argparse


from ADISA_GAN import functions
from ADISA_GAN import imresize



def ADISA_GAN_generate(Gs: List[nn.Module], Zs: List[torch.Tensor], reals: List[torch.Tensor], NoiseAmp: List[float],
                       opt: argparse.Namespace, gen_start_scale: int = 0):
    """
    Generates a random sample from the trained ADISA-GAN pyramid.
    """
    in_s = (Gs, Zs, reals, NoiseAmp)


    image_gen = functions.draw_concat(Gs, Zs, reals, NoiseAmp, in_s, 'rand', 0, 0, opt)


    dir2save = f'{opt.out_}/RandomSamples'
    try:
        os.makedirs(dir2save)
    except OSError:
        pass


    plt.imsave(f'{dir2save}/gen_scale_{gen_start_scale}_{functions.generate_unique_id()}.png',
               functions.convert_image_np(image_gen.detach()), vmin=0, vmax=1)

    return image_gen.detach()