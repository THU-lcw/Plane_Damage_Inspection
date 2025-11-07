import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import os
import numpy as np
from skimage import io as iio
from skimage.transform import resize
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import argparse
import uuid

# 导入语句已更新
from ADISA_GAN import imresize


def weights_init(m: nn.Module):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm2d') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)


def read_image(opt: argparse.Namespace) -> torch.Tensor:
    """Reads an image and scales it to the appropriate size."""
    x = iio.imread(f'{opt.input_dir}/{opt.input_name}')
    x = np.float32(x) / 255.0

    if x.ndim == 2:
        x = np.expand_dims(x, axis=2)
        x = np.repeat(x, 3, axis=2)

    if x.shape[2] == 4:
        x = x[:, :, :3]

    x = x.transpose((2, 0, 1))
    x = (x - 0.5) * 2.0

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(x).type(torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor)
    x = x.to(device)
    x = x.unsqueeze(0)
    return x


def read_image_dir(img_path: str, opt: argparse.Namespace) -> torch.Tensor:
    """Reads a specific image from a path."""
    x = iio.imread(img_path)
    x = np.float32(x) / 255.0
    if x.ndim == 2:
        x = np.expand_dims(x, axis=2)
        x = np.repeat(x, 3, axis=2)
    if x.shape[2] == 4:
        x = x[:, :, :3]
    x = x.transpose((2, 0, 1))
    x = (x - 0.5) * 2.0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(x).type(torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor)
    x = x.to(device)
    x = x.unsqueeze(0)
    return x


def generate_unique_id() -> str:
    """Generates a short unique ID for saving images."""
    return str(uuid.uuid4())[:8]


def post_config(opt: argparse.Namespace) -> argparse.Namespace:
    """Post-processes config options."""
    opt.device = torch.device("cuda:0" if torch.cuda.is_available() and not opt.not_cuda else "cpu")
    if opt.manualSeed is None:
        opt.manualSeed = np.random.randint(1, 10000)
    print("Random Seed: ", opt.manualSeed)
    np.random.seed(opt.manualSeed)
    torch.manual_seed(opt.manualSeed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.manualSeed)

    if opt.mode == 'train':
        opt.out_ = generate_dir2save(opt)

    return opt


def generate_dir2save(opt: argparse.Namespace) -> str:
    """Generates the output directory path."""
    dir2save = f'{opt.out_dir}/{opt.input_name}'
    return dir2save


def adjust_scales2image(real: torch.Tensor, opt: argparse.Namespace) -> List[torch.Tensor]:
    """Helper function to adjust scales based on image size."""

    opt.num_scales = math.ceil(
        (math.log(math.pow(opt.min_size / (min(real.shape[2], real.shape[3])), 1), opt.scale_factor))) + 1
    N = opt.num_scales

    scale = math.pow(opt.scale_factor, N - 1)
    opt.scale1 = scale

    if opt.max_size < max(real.shape[2], real.shape[3]):
        opt.max_size = max(real.shape[2], real.shape[3])

    reals = []

    real_min = imresize.imresize(real, opt.scale1, opt)
    reals.append(real_min)

    for i in range(1, N):
        scale = math.pow(opt.scale_factor, (N - 1) - i)  # 计算上采样因子
        curr_real = imresize.imresize(real, scale, opt)
        reals.append(curr_real)

    opt.stop_scale = N - 1

    print(f"Number of scales: {opt.num_scales}")
    print(f"Scales: {[r.shape[2:] for r in reals]}")

    return reals


def generate_noise(size: List[int], num_samp: int = 1, device: torch.device = 'cuda', type: str = 'gaussian',
                   scale_v: float = 1, scale_h: float = 1) -> torch.Tensor:
    if type == 'gaussian':
        noise = torch.randn(num_samp, size[0], round(size[1] * scale_v), round(size[2] * scale_h), device=device)
    else:
        noise = torch.randn(num_samp, size[0], size[1], size[2], device=device)
    return noise


def draw_concat(Gs: List[nn.Module], Zs: List[torch.Tensor], reals: List[torch.Tensor], NoiseAmp: List[float],
                in_s: Tuple, mode: str, m_noise: float, m_image: float, opt: argparse.Namespace) -> torch.Tensor:
    """Draws an image by concatenating noise through the generator pyramid."""
    G_z = None
    if len(Gs) > 0:
        if mode == 'rand':
            z_curr = functions.generate_noise([opt.nc_im, Zs[0].shape[2], Zs[0].shape[3]], device=opt.device)
            z_curr = z_curr.expand(opt.batch_size, 3, z_curr.shape[2], z_curr.shape[3])
        elif mode == 'rec':
            z_curr = Zs[0]

        for i in range(len(Gs)):
            if i == 0:
                prev = torch.zeros([opt.batch_size, opt.nc_im, Zs[0].shape[2], Zs[0].shape[3]], device=opt.device)
            else:
                prev = G_z

            prev = imresize.imresize_to_shape(prev, (Zs[i].shape[2], Zs[i].shape[3]), opt)

            if mode == 'rand':
                noise = functions.generate_noise([opt.nc_im, Zs[i].shape[2], Zs[i].shape[3]], device=opt.device)
                noise = noise.expand(opt.batch_size, 3, noise.shape[2], noise.shape[3])
            elif mode == 'rec':
                noise = Zs[i]

            z_in = NoiseAmp[i] * noise + prev

            G_z = Gs[i](z_in.detach(), prev)

        return G_z
    else:
        real_shape = reals[0].shape
        return torch.full([1, opt.nc_im, real_shape[2], real_shape[3]], 0, device=opt.device)


def calc_gradient_penalty(netD: nn.Module, real_data: torch.Tensor, fake_data: torch.Tensor, lambda_grad: float,
                          device: torch.device) -> torch.Tensor:
    batch_size = real_data.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    alpha = alpha.expand_as(real_data)

    interpolates = alpha * real_data + (1 - alpha) * fake_data
    interpolates.requires_grad_(True)

    discriminator_interpolates = netD(interpolates)

    gradients = torch.autograd.grad(outputs=discriminator_interpolates, inputs=interpolates,
                                    grad_outputs=torch.ones_like(discriminator_interpolates),
                                    create_graph=True, retain_graph=True)[0]

    gradients = gradients.view(batch_size, -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * lambda_grad
    return gradient_penalty


def save_networks(netG: nn.Module, netD: nn.Module, Zs: List[torch.Tensor], NoiseAmp: List[float],
                  reals: List[torch.Tensor], Gs: List[nn.Module], opt: argparse.Namespace):
    """Saves models for the current scale."""
    scale_dir = f'{opt.out_}/{opt.scale_num}'
    os.makedirs(scale_dir, exist_ok=True)

    torch.save(netG.state_dict(), f'{scale_dir}/netG.pth')
    torch.save(netD.state_dict(), f'{scale_dir}/netD.pth')
    torch.save(Zs[opt.scale_num], f'{scale_dir}/z_opt.pth')
    torch.save(NoiseAmp[opt.scale_num], f'{scale_dir}/noise_amp.pth')

    torch.save(reals, f'{opt.out_}/reals.pth')


    torch.save(Gs, f'{opt.out_}/Gs.pth')


def load_trained_pyramid(opt: argparse.Namespace) -> Tuple[
    List[nn.Module], List[torch.Tensor], List[torch.Tensor], List[float]]:
    """Loads a trained pyramid of models."""
    dir = f'{opt.out_}/{opt.input_name}'
    if not os.path.exists(dir):
        print(f"Error: Model directory {dir} not found.")
        return [], [], [], []


    from ADISA_GAN import models  # Local import

    device = opt.device
    Gs = []
    Zs = []
    reals = []
    NoiseAmp = []

    if os.path.exists(os.path.join(dir, 'reals.pth')):
        reals = torch.load(f'{dir}/reals.pth', map_location=device)
    else:
        print("Error: reals.pth not found. Cannot load model.")
        return [], [], [], []

    num_scales = len(reals)
    opt.num_scales = num_scales

    original_nfc = opt.nfc

    for i in range(num_scales):
        scale_dir = f'{dir}/{i}'

        if not (os.path.exists(f'{scale_dir}/netG.pth') and
                os.path.exists(f'{scale_dir}/z_opt.pth') and
                os.path.exists(f'{scale_dir}/noise_amp.pth')):
            print(f"Error: Model files missing for scale {i}. Stopping load.")
            break

        if i > 0:
            opt.nfc = int(original_nfc / pow(2, i))
        else:
            opt.nfc = original_nfc

        netG = models.Generator(opt).to(device)
        netG.load_state_dict(torch.load(f'{scale_dir}/netG.pth', map_location=device))
        netG.eval()
        for param in netG.parameters():
            param.requires_grad = False
        Gs.append(netG)

        z_opt = torch.load(f'{scale_dir}/z_opt.pth', map_location=device)
        Zs.append(z_opt)

        noise_amp = torch.load(f'{scale_dir}/noise_amp.pth', map_location=device)
        NoiseAmp.append(noise_amp)

    opt.nfc = original_nfc
    print(f"Loaded {len(Gs)} scales successfully.")
    return Gs, Zs, reals, NoiseAmp


def convert_image_np(inp: torch.Tensor) -> np.ndarray:
    """Converts a Tensor to a NumPy image."""
    if inp.dim() == 4:  # [b, c, h, w]
        inp = inp.squeeze(0)

    inp = inp.cpu().numpy().transpose((1, 2, 0))
    inp = (inp + 1) / 2
    inp = np.clip(inp, 0, 1)
    return inp