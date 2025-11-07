import os
import torch
import torch.nn as nn
import argparse
import numpy as np
from typing import List, Tuple


from ADISA_GAN import functions
from ADISA_GAN import models
from ADISA_GAN import training

from config import get_arguments


def main():
    parser = get_arguments()
    parser.add_argument('--input_dir', help='input image dir', default='Input/Images')
    parser.add_argument('--input_name', help='training image name', required=True)
    # 默认模型名称已更新为 Discriminator (在 models.py 中定义)
    parser.add_argument('--model', help='discriminator model', default='Discriminator')
    parser.add_argument('--mode', help='train, random_samples', default='train', required=True)
    parser.add_argument('--out_dir', help='output dir', default='Output')
    opt = parser.parse_args()
    opt = functions.post_config(opt)
    Gs = []
    Zs = []
    reals = []
    NoiseAmp = []
    dir2save = functions.generate_dir2save(opt)

    if (os.path.exists(dir2save)):
        print('Dir %s already exists, loading models...' % dir2save)
        try:
            Gs, Zs, reals, NoiseAmp = functions.load_trained_pyramid(opt)
            print('Models loaded')
        except:
            print('Saved models not compatible, starting training from scratch')
            Gs = []
            Zs = []
            reals = []
            NoiseAmp = []

    else:
        try:
            os.makedirs(dir2save)
        except OSError:
            pass

    real = functions.read_image(opt)
    reals = functions.adjust_scales2image(real, opt)

    if opt.mode == 'train':
        training.train(reals, Gs, Zs, None, NoiseAmp, opt)

    elif opt.mode == 'random_samples':
        from ADISA_GAN.manipulate import ADISA_GAN_generate
        print(f'Generating {opt.num_samples} random samples...')

        opt.out_ = functions.generate_dir2save(opt)

        with torch.no_grad():
            for _ in range(opt.num_samples):
                ADISA_GAN_generate(Gs, Zs, reals, NoiseAmp, opt, gen_start_scale=opt.gen_start_scale)
        print(f"Generated samples saved to {opt.out_}/RandomSamples")

    else:
        print("Mode [{}] is not supported. Use 'train' or 'random_samples'.".format(opt.mode))


if __name__ == '__main__':
    main()