import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
import math
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple
import argparse


from ADISA_GAN import functions
from ADISA_GAN import models


def train(reals: List[torch.Tensor], Gs: List[nn.Module], Zs: List[torch.Tensor], in_s: Optional[Tuple],
          NoiseAmp: List[float], opt: argparse.Namespace):
    """
    Main training function for a single scale of ADISA-GAN.
    """
    real = reals[len(Gs)]
    opt.scale_num = len(Gs)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


    if opt.scale_num > 0:
        opt.nfc = int(opt.nfc / pow(2, 1))

    # Initialize Generator and Discriminator
    netG, netD = init_models(opt)

    # Load models from the previous scale if they exist
    if in_s is not None:
        netG.load_state_dict(torch.load('%s/%d/netG.pth' % (opt.out_, opt.scale_num - 1)))
        netD.load_state_dict(torch.load('%s/%d/netD.pth' % (opt.out_, opt.scale_num - 1)))

    # Setup optimizers
    optimizerD = optim.Adam(netD.parameters(), lr=opt.lr_d, betas=(opt.beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=opt.lr_g, betas=(opt.beta1, 0.999))
    schedulerD = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizerD, milestones=[1600], gamma=opt.gamma)
    schedulerG = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizerG, milestones=[1600], gamma=opt.gamma)

    # Initialize noise vectors (Z)
    z_curr = functions.generate_noise([opt.nc_im,
                                       reals[len(Gs)].shape[2],
                                       reals[len(Gs)].shape[3]],
                                      device=device)
    z_curr = z_curr.expand(opt.batch_size, 3, z_curr.shape[2], z_curr.shape[3])
    Zs.append(z_curr)

    # Initialize noise amplitude
    if in_s is None:
        noise_amp = 1.0
    else:
        noise_amp = NoiseAmp[len(Gs) - 1]
    NoiseAmp.append(noise_amp)

    if opt.niter == 0:
        opt.niter = 2000


    for epoch in range(opt.niter):


        if (epoch == 0):
            if in_s is None:
                prev = torch.zeros_like(real)
                in_s = (netG, netD)
            else:
                prev = functions.draw_concat(Gs, Zs, reals, NoiseAmp, in_s, 'rand', 0, 0, opt)

            prev = functions.imresize(prev, 1 / opt.scale_factor, opt)

            if prev.shape[2] != real.shape[2] or prev.shape[3] != real.shape[3]:
                prev = functions.imresize_to_shape(prev, (real.shape[2], real.shape[3]), opt)

        # ---

        for j in range(opt.Dsteps):
            # 1. Update D network
            netD.zero_grad()

            # Train with real
            output_real = netD(real).mean()
            errD_real = -output_real
            errD_real.backward(retain_graph=True)

            # Train with fake
            if in_s is None:
                prev = torch.zeros_like(real)
            else:
                prev = functions.draw_concat(Gs, Zs, reals, NoiseAmp, in_s, 'rand', 0, 0, opt)

            prev = functions.imresize(prev, 1 / opt.scale_factor, opt)

            if prev.shape[2] != real.shape[2] or prev.shape[3] != real.shape[3]:
                prev = functions.imresize_to_shape(prev, (real.shape[2], real.shape[3]), opt)

            noise = functions.generate_noise([opt.nc_im, prev.shape[2], prev.shape[3]], device=device)
            noise = noise.expand(opt.batch_size, 3, noise.shape[2], noise.shape[3])

            fake_data = netG(noise.detach(), prev)
            output_fake = netD(fake_data.detach()).mean()
            errD_fake = output_fake
            errD_fake.backward(retain_graph=True)

            gradient_penalty = functions.calc_gradient_penalty(netD, real, fake_data, opt.lambda_grad, device)
            gradient_penalty.backward()

            errD = errD_real + errD_fake + gradient_penalty
            optimizerD.step()

        # 2. Update G network
        netG.zero_grad()

        if in_s is None:
            prev = torch.zeros_like(real)
        else:
            prev = functions.draw_concat(Gs, Zs, reals, NoiseAmp, in_s, 'rand', 0, 0, opt)

        prev = functions.imresize(prev, 1 / opt.scale_factor, opt)

        if prev.shape[2] != real.shape[2] or prev.shape[3] != real.shape[3]:
            prev = functions.imresize_to_shape(prev, (real.shape[2], real.shape[3]), opt)

        noise = functions.generate_noise([opt.nc_im, prev.shape[2], prev.shape[3]], device=device)
        noise = noise.expand(opt.batch_size, 3, noise.shape[2], noise.shape[3])

        fake_data = netG(noise, prev)
        output_g = netD(fake_data).mean()
        errG_adv = -output_g  # Adversarial loss

        # Reconstruction loss (Lrec)
        z_opt = Zs[len(Gs)]
        rec_data = netG(z_opt.detach(), prev)
        rec_loss = opt.alpha * nn.functional.mse_loss(rec_data, real)

        errG = errG_adv + rec_loss
        errG.backward()

        optimizerG.step()

        # Update noise amplitude (adaptive noise)
        if epoch % 10 == 0 and epoch > 0:
            with torch.no_grad():
                if in_s is None:
                    prev = torch.zeros_like(real)
                else:
                    prev = functions.draw_concat(Gs, Zs, reals, NoiseAmp, in_s, 'rand', 0, 0, opt)
                prev = functions.imresize(prev, 1 / opt.scale_factor, opt)
                if prev.shape[2] != real.shape[2] or prev.shape[3] != real.shape[3]:
                    prev = functions.imresize_to_shape(prev, (real.shape[2], real.shape[3]), opt)

                rec_data = netG(z_opt.detach(), prev)
                rmse = torch.sqrt(nn.functional.mse_loss(rec_data, real))

                noise_amp = opt.gamma * rmse
                NoiseAmp[len(Gs)] = noise_amp.item()

        schedulerD.step()
        schedulerG.step()

        if epoch % 100 == 0:
            print(
                f'[Scale {opt.scale_num}] [Epoch {epoch}/{opt.niter}] Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} Rec_Loss: {rec_loss.item():.4f}')

            if opt.vis:
                vis_dir = f'{opt.out_}'
                os.makedirs(vis_dir, exist_ok=True)
                plt.imsave(f'{vis_dir}/{opt.scale_num}_fake.png', functions.convert_image_np(fake_data.detach()),
                           vmin=0, vmax=1)
                plt.imsave(f'{vis_dir}/{opt.scale_num}_rec.png', functions.convert_image_np(rec_data.detach()), vmin=0,
                           vmax=1)
                plt.imsave(f'{vis_dir}/{opt.scale_num}_real.png', functions.convert_image_np(real), vmin=0, vmax=1)

    # Save models for the current scale
    functions.save_networks(netG, netD, Zs, NoiseAmp, reals, Gs, opt)

    Gs.append(netG)


    if opt.scale_num > 0:
        opt.nfc = int(opt.nfc * pow(2, 1))

    return netG, netD


def init_models(opt: argparse.Namespace) -> Tuple[nn.Module, nn.Module]:
    """
    Initialize Generator and Discriminator models
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Generator
    netG = models.Generator(opt).to(device)
    netG.apply(models.weights_init)
    if opt.netG != '':
        netG.load_state_dict(torch.load(f'{opt.netG}'))

    # Discriminator
    netD = getattr(models, opt.model)(opt).to(device)
    netD.apply(models.weights_init)
    if opt.netD != '':
        netD.load_state_dict(torch.load(f'{opt.netD}'))

    return netG, netD