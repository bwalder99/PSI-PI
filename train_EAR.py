# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 15:16:24 2026

@author: benja
"""

import torch
torch.set_float32_matmul_precision("high")
import argparse
from lightning.fabric import Fabric
from lightning.fabric.strategies import DDPStrategy
from lightning.fabric.utilities.seed import seed_everything

SEED = 42

from rei.ear import EAR
from physics.inpainting import Inpainting

from dataset.cvdb import CVDB_CVPR
from transforms.translation import apply_translation, apply_vflip, apply_d4

parser = argparse.ArgumentParser(description='EAR')

# inverse problem configs:
parser.add_argument('--task', default='inpainting', type=str,
                    help="inverse problems=['ct', 'inpainting', 'mri'] (default: 'inpainting')")

# Fabric / DDP configs
parser.add_argument("--num_nodes", default=1, type=int)
parser.add_argument("--devices", default=2, type=int)

# Training configs
parser.add_argument("--epochs", default=2000, type=int)
parser.add_argument("--batch_size", default=16, type=int)
parser.add_argument("--mask_rate", default=0.3, type=float)
parser.add_argument("--tau", default=1e-2, type=float)
parser.add_argument("--sigma", default=0.05, type=float)
parser.add_argument("--gamma", default=0.0, type=float)
parser.add_argument("--lr", default=1e-3, type=float)
parser.add_argument("--weight_decay", default=1e-8, type=float)


def main():
    seed_everything(SEED, workers=True)
    args = parser.parse_args()

    # Initialize Fabric to use 2 GPUs with DDP
    fabric = Fabric(
        accelerator="cuda",
        num_nodes=args.num_nodes,
        devices=args.devices,
        strategy = DDPStrategy(find_unused_parameters=True),
        precision="32"
    )
    fabric.launch()

    # Fabric assigns the correct GPU automatically
    device = fabric.device  # e.g., 'cuda:0', 'cuda:1' per rank [^1]

    pretrained =  False #"./ckp/fR_ran_squares_flip_batch_noise_frühes_R/"
    lr_cos = False
    save_ckp = True
    report_psnr = True

    ckp_interval = 20
    schedule = [100, 200, 300, 400]

    lr = {"G": args.lr,
        "WD": args.weight_decay
        }


    noise_model = {'noise_type':'g',
                   'sigma':args.sigma,
                   'gamma':args.gamma}

    lambda_meas = 0.1
    lambda_null = 1

    # Build dataloader and let Fabric set up distributed sampling
    dataloader = CVDB_CVPR(dataset_name='original_images_noequi', mode='train',
                           batch_size=int(args.batch_size/(args.num_nodes*args.devices)), shuffle=False, crop_size=(512, 512),
                           resize=True)  # [^8]
    dataloader = fabric.setup_dataloaders(dataloader)  # distribute and add sampler [^8]

    validation_set = CVDB_CVPR(dataset_name='original_images_noequi', mode='val',
                               batch_size=int(args.batch_size/(args.num_nodes*args.devices)), shuffle=False, crop_size=(512, 512),
                               resize=True)
    validation_set = fabric.setup_dataloaders(validation_set)
    
    physics = Inpainting(img_heigth=256, img_width=256,
                         mask_rate=args.mask_rate, device=device, noise_model=noise_model)  # per-rank device [^1]



    

    # Example finite group G as in your script
    G = [(i, (i, i)) for i in range(7)]  # [^1]

    # Set dtype to float32 to be consistent with Fabric precision
    ear = EAR(in_channels=3, out_channels=3, img_width=256, img_height=256,
              dtype=torch.float32, device=device)  # was torch.float; now bf16 [^1]
    
    ####Train f with Fabric-wrapped model/optimizer
    #save_path_f = ear.train_f(dataloader, G, physics, apply_d4, epochs, lr, ckp_interval,
    #                          schedule, pretrained, lr_cos, save_ckp, report_psnr, args,
    #                          fabric=fabric)  # [^9]

    ####Train R with Fabric-wrapped model/optimizer
    #ear.train_R(dataloader, G, physics, apply_d4, epochs, lr, lambda_meas, lambda_null, ckp_interval,
    #            schedule, pretrained, lr_cos, save_ckp, report_psnr, "./ckp/f_ran_squares_d4_maskinput_noequi", args,
    #            fabric=fabric)  # [^9]
    
    #ear.train_sup(dataloader, validation_set, G, physics, args.epochs, lr,
    #                pretrained, save_ckp, ckp_interval, lr_cos, report_psnr, args, fabric)
    
    #ear.train_joint(dataloader, validation_set, G, physics, apply_vflip, args.epochs, lr,
    #            lambda_meas, lambda_null, pretrained, save_ckp, ckp_interval, lr_cos, report_psnr, args, fabric)
    
    ear.train_joint(dataloader, validation_set, G, physics, apply_d4, args.epochs, lr,
                    lambda_meas, lambda_null, pretrained, save_ckp, ckp_interval, lr_cos, report_psnr, args, fabric)


    G = [
        (i, (dy, dx))
        for i, (dy, dx) in enumerate(
            ( (dy, dx)
              for dy in range(-128, 128)
              for dx in range(-128, 128)
              if not (dy == 0 and dx == 0)))]

    #ear.train_joint(dataloader, validation_set, G, physics, apply_translation, args.epochs, lr,
    #                    lambda_meas, lambda_null, pretrained, save_ckp, ckp_interval, lr_cos, report_psnr, args, fabric)

    

    #pretrained =  "./ckp/sup_d4_squares_8trans_batch_noise_frühes_R/"
    #ear.train_sup_joint(dataloader, validation_set, G, physics, apply_translation, args.epochs, lr,
    #            1, 1, pretrained, save_ckp, ckp_interval, lr_cos, args, fabric)


if __name__ == '__main__':
    main()