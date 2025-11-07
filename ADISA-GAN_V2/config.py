import argparse


def get_arguments():
    parser = argparse.ArgumentParser()

    # --- General ---
    parser.add_argument('--not_cuda', action='store_true', help='disables cuda')
    parser.add_argument('--gpu', type=int, default=0, help='gpu device id')
    parser.add_argument('--manualSeed', type=int, help='manual seed')
    parser.add_argument('--nc_im', type=int, default=3, help='image channels')
    parser.add_argument('--out_', help='output folder (Internal use, set by main_train)', default='')
    parser.add_argument('--vis', action='store_true', help='visualize results during training')

    # --- Model Architecture ---
    parser.add_argument('--nfc', type=int, default=32, help='number of filters in conv layers')
    parser.add_argument('--min_nfc', type=int, default=32, help='minimum number of filters')
    parser.add_argument('--ker_size', type=int, default=3, help='kernel size')
    parser.add_argument('--num_layer', type=int, default=5, help='number of layers in D/G')

    # --- Pyramid Scales ---
    parser.add_argument('--scale_factor', type=float, default=0.75, help='pyramid scale factor')
    parser.add_argument('--min_size', type=int, default=25, help='image minimal size')
    parser.add_argument('--max_size', type=int, default=250, help='image maximal size')

    # --- Training ---
    parser.add_argument('--niter', type=int, default=2000, help='number of epochs per scale')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--lr_g', type=float, default=0.0005, help='learning rate for generator')
    parser.add_argument('--lr_d', type=float, default=0.0005, help='learning rate for discriminator')
    parser.add_argument('--beta1', type=float, default=0.5, help='beta1 for adam')
    parser.add_argument('--gamma', type=float, default=0.1, help='scheduler gamma / adaptive noise gamma')
    parser.add_argument('--Dsteps', type=int, default=3, help='discriminator steps')
    parser.add_argument('--lambda_grad', type=float, default=0.1, help='gradient penalty lambda')
    parser.add_argument('--alpha', type=float, default=10, help='reconstruction loss weight')

    # --- Noise Injection ---
    parser.add_argument('--noise_amp', type=float, default=0.1, help='additive noise amp (base)')

    # --- Pre-trained models (optional) ---
    parser.add_argument('--netG', default='', help="path to netG (to continue training)")
    parser.add_argument('--netD', default='', help="path to netD (to continue training)")

    # --- Generation / Manipulation ---
    parser.add_argument('--gen_start_scale', type=int, default=0, help='scale to start generation from')
    parser.add_argument('--num_samples', type=int, default=50, help='number of samples to generate')

    return parser