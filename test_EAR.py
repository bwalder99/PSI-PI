# -*- coding: utf-8 -*-
"""
Created on Tue Feb 10 11:38:22 2026

@author: benja
"""

import os
from PIL import Image
import matplotlib.pyplot as plt
from utils.logger import get_timestamp
import csv
import torch
import numpy as np
import random
from models.unet import UNet
from models.unet_conditioned import CondUNet
from physics.inpainting import Inpainting
from rei.closure.ear_end2end import interpolate_mask, structured_mask, apply_d4



from dataset.cvdb import CVDB_CVPR

from utils.metric import cal_psnr, cal_ssim, cal_mse

from transforms.translation import apply_translation, apply_vflip


def save_svg(array, path):
    img = array[0][0]

    plt.figure(figsize=(4, 4), dpi=300)  # hohe Auflösung
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)

    plt.axis("off")

    plt.savefig(
        path,
        format="svg",
        bbox_inches="tight",
        pad_inches=0,
        dpi=300
    )
    plt.close()


def test_inpainting(net_name, net_ckp , transform, network_type, sigma, device):

    noise_model = {'noise_type': 'g',
                   'sigma': sigma,
                   'gamma': 0}

    if network_type == "f" or network_type == "supervised_f":
        unet = CondUNet(in_channels=3, out_channels=3, residual=True,
                circular_padding=True, cat=True).to(device)
    else:
        unet = UNet(in_channels=3, out_channels=3, residual=True, compact=5,
                circular_padding=True, cat=True).to(device)

    dataloader = CVDB_CVPR(dataset_name='original_images_noequi', mode='test', batch_size=1,
                           shuffle=False, crop_size=(512, 512), resize=True)

    physics = Inpainting(img_heigth=256, img_width=256,
                         mask_rate=0.3, device=device, noise_model=noise_model)

    Mb = physics.mask

    psnr_fbp, psnr_net, ssim_fbp, ssim_net, mse_fbp, mse_net = [],[],[],[],[],[]

    os.makedirs('./evaluation', exist_ok=True)
    save_path = './evaluation/{}' \
            .format(get_timestamp())

    checkpoint = torch.load(net_ckp, map_location=device)
    unet.load_state_dict(checkpoint['state_dict'])
    unet.to(device).eval()

    if transform is apply_translation:
        G = [(i, (dy, dx))
        for i, (dy, dx) in enumerate(( (dy, dx)
            for dy in range(-128, 128)
            for dx in range(-128, 128)
            if not (dy == 0 and dx == 0)))]
        k = 32
        G = random.sample(G, k)
    elif transform is apply_vflip:
        G = [(0,(0,0))]
    elif transform is apply_d4:
        G = [(i, (i, i)) for i in range(7)]
    
    for i, x in enumerate(dataloader):
        save_path_act = save_path + '/img{}'.format(i)
        os.makedirs(save_path_act, exist_ok=True)

        x = x[0] if isinstance(x, list) else x
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        x = x.type(torch.float).to(device)

        y = physics.A(x, add_noise=True)

        #psnr_fbp.append(cal_psnr(y, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        #ssim_fbp.append(cal_ssim(y, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        #psnr_fbp.append(cal_psnr(y, x))
        #ssim_fbp.append(cal_ssim(y, x))
        #mse_fbp.append(cal_mse(y, x))

        
        if network_type == 'R':
            with torch.no_grad():
                #x_net = unet(y)
                #x_net = y + (1-Mb)*unet(y)
                x_net = (1-Mb)*unet(y) + Mb*sum([structured_mask(y,step) * unet(interpolate_mask(y, structured_mask(y,step), (1-structured_mask(y,step)), Mb)) for step in range(4)])
        if network_type == 'supervised':
            with torch.no_grad():
                x_net = unet(y)
        if network_type == 'supervised_f':
            pred_masked = torch.zeros_like(x)
            for _, shift in G:
                Tgy = transform(y, shift)
                Tg_b = transform(Mb, shift)
    
                inp_mask = Tg_b.unsqueeze(0).unsqueeze(0)
                inp_mask = inp_mask.expand(x.size(0), -1, -1, -1)
                with torch.no_grad():
                    pred = unet(Tgy, inp_mask)
    
                pred_masked = pred_masked + transform(pred, (-shift[0],-shift[1]))
            x_net = y + (1.0-Mb) * pred_masked/k
        elif network_type == 'f':
            num = torch.zeros_like(y)
            denom = torch.zeros_like(y) + Mb
            for _, shift in G:

                Tg_b = transform(Mb, (shift[0], shift[1]))
        
                inp = Tg_b * y

                inp_mask = Tg_b.unsqueeze(0).unsqueeze(0)
                inp_mask = inp_mask.expand(x.size(0), -1, -1, -1)

                with torch.no_grad():
                    f_out = unet(inp, inp_mask)

                num += Tg_b * f_out
                denom += Tg_b
            
            x_net = y + (1.0-Mb) * (num / denom)

        #psnr_fbp.append(cal_psnr(y, x, mask = denom))
        #ssim_fbp.append(cal_ssim(y, x, mask = denom))
        #psnr_net.append(cal_psnr(x_net, x, mask = denom))
        #ssim_net.append(cal_ssim(x_net, x, mask = denom))
        psnr_fbp.append(cal_psnr(y, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        ssim_fbp.append(cal_ssim(y, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        mse_fbp.append(cal_mse(y, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        psnr_net.append(cal_psnr(x_net, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        ssim_net.append(cal_ssim(x_net, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        mse_net.append(cal_mse(x_net, x, mask = (1-Mb).unsqueeze(0).unsqueeze(0).expand_as(x)))
        #psnr_net.append(cal_psnr(x_net, x))
        #ssim_net.append(cal_ssim(x_net, x))
        #mse_net.append(cal_mse(x_net, x))
        
        y = torch.clamp(y, 0.0, 1.0)
        array = y.cpu().mul(255).byte().numpy()
        img = Image.fromarray(array[0][0])
        img.save(save_path_act + '/y.png')

        x_net = torch.clamp(x_net, 0.0, 1.0)
        array = x_net.cpu().mul(255).byte().numpy()
        #array = np.transpose(array, (1, 2, 0))
        img = Image.fromarray(array[0][0])
        img.save(save_path_act + '/x_net.png')

        array = x.cpu().mul(255).byte().numpy()
        #array = np.transpose(array, (1, 2, 0))
        img = Image.fromarray(array[0][0])
        img.save(save_path_act + '/x.png')
        '''
        y = torch.clamp(y, 0.0, 1.0)
        x_net = torch.clamp(x_net, 0.0, 1.0)
        save_svg(y.cpu().mul(255).byte().numpy(), save_path_act + "/y.svg")
        save_svg(x_net.cpu().mul(255).byte().numpy(), save_path_act + "/x_net.svg")
        save_svg(x.cpu().mul(255).byte().numpy(), save_path_act + "/x.svg")
        '''
        with open(save_path_act + '/psnr.csv', 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Start psnr: {} Reconstruction psnr: {}".format(psnr_fbp[-1], psnr_net[-1])])
            writer.writerow(["Start ssim: {} Reconstruction ssim: {}".format(ssim_fbp[-1], ssim_net[-1])])
        

    print('AVG-PSNR \t A^+y={:.3f} + {:.3f}\t\t\t\t{}={:.3f} + {:.3f}'.format(
        np.mean(psnr_fbp), np.std(psnr_fbp), net_name, np.mean(psnr_net), np.std(psnr_net)))
    print('AVG-SSIM \t A^+y={:.4f} + {:.4f}\t\t\t\t{}={:.4f} + {:.4f}'.format(
        np.mean(ssim_fbp), np.std(ssim_fbp), net_name, np.mean(ssim_net), np.std(ssim_net)))
    print('AVG-MSE \t A^+y={:.4e} + {:.4e}\t\t{}={:.4e} + {:.4e}'.format(
            np.mean(mse_fbp), np.std(mse_fbp), net_name, np.mean(mse_net), np.std(mse_net)))


if __name__ == '__main__':
    device = 'cuda'
    
    net_ckp_ipt = './ckp/rei_ran_squares_flip_batch_noise/ckp.pth.tar'
    test_inpainting(net_name='rei',net_ckp=net_ckp_ipt, transform=apply_vflip, network_type = 'supervised', sigma=0.05, device=device)
    print("")
    net_ckp_ipt = './ckp/rei_ran_squares_d4_batch_noise/ckp.pth.tar'
    test_inpainting(net_name='rei',net_ckp=net_ckp_ipt, transform=apply_d4, network_type = 'supervised', sigma=0.05, device=device)
    print("")
    
    net_ckp_ipt = './ckp/rei_ran_squares_8trans_batch_noise/ckp.pth.tar'
    test_inpainting(net_name='rei',net_ckp=net_ckp_ipt, transform=apply_translation, network_type = 'supervised', sigma=0.05, device=device)
    print("")
    print("")
    
    net_ckp_ipt = './ckp/fR_ran_squares_flip_batch_noise/f_ckp.pth.tar'
    test_inpainting(net_name='ear_f',net_ckp=net_ckp_ipt, transform=apply_vflip, network_type = 'f', sigma=0.05, device=device)
    net_ckp_ipt = './ckp/fR_ran_squares_flip_batch_noise/R_ckp.pth.tar'
    test_inpainting(net_name='ear_R',net_ckp=net_ckp_ipt, transform=apply_vflip, network_type = 'R', sigma=0.05, device=device)
    print("")
    
    #net_ckp_ipt = './ckp/fR_ran_squares_d4_batch/f_ckp.pth.tar'
    #test_inpainting(net_name='ear_f',net_ckp=net_ckp_ipt, transform=apply_d4, network_type = 'f', sigma=0.0, device=device)
    #net_ckp_ipt = './ckp/fR_ran_squares_d4_batch/R_ckp.pth.tar'
    #test_inpainting(net_name='ear_R',net_ckp=net_ckp_ipt, transform=apply_d4, network_type = 'R', sigma=0.0, device=device)
    #print("")
    
    net_ckp_ipt = './ckp/fR_ran_squares_8trans8_batch_noise/f_ckp.pth.tar'
    test_inpainting(net_name='ear_f',net_ckp=net_ckp_ipt, transform=apply_translation, network_type = 'f', sigma=0.05, device=device)
    net_ckp_ipt = './ckp/fR_ran_squares_8trans8_batch_noise/R_ckp.pth.tar'
    test_inpainting(net_name='ear_R',net_ckp=net_ckp_ipt, transform=apply_translation, network_type = 'R', sigma=0.05, device=device)
    print("")
    print("")
    
    net_ckp_ipt = './ckp/sup_ran_squares_8trans_batch_noise_frühes_R/S_f_ckp.pth.tar'
    test_inpainting(net_name='sup_f',net_ckp=net_ckp_ipt, transform=apply_translation, network_type = 'supervised_f', sigma=0.05, device=device)
    net_ckp_ipt = './ckp/sup_ran_squares_8trans_batch_noise_frühes_R/S_R_ckp.pth.tar'
    test_inpainting(net_name='sup_R',net_ckp=net_ckp_ipt, transform=apply_translation, network_type = 'supervised', sigma=0.05, device=device)
    