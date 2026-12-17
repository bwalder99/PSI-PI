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

from ear.ear import EAR
from physics.inpainting import Inpainting

from dataset.cvdb import CVDB_CVPR
from transforms.translation import apply_translation, apply_vflip, apply_d4

parser = argparse.ArgumentParser(description='EAR')

# inverse problem configs:
parser.add_argument('--task', default='inpainting', type=str,
                    help="inverse problems=['ct', 'inpainting', 'mri'] (default: 'inpainting')")

# Fabric / DDP configs
parser.add_argument("--num_nodes", default=1, type=int)
parser.add_argument("--devices", default=1, type=int)

# Training configs
parser.add_argument("--epochs", default=2000, type=int)
parser.add_argument("--batch_size", default=16, type=int)
parser.add_argument("--mask_rate", default=0.3, type=float)
parser.add_argument("--tau", default=1e-2, type=float)
parser.add_argument("--sigma", default=0.0, type=float)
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
    world_size = fabric.world_size
    if args.batch_size < world_size or args.batch_size % world_size != 0:
        raise ValueError(
            f"--batch_size ({args.batch_size}) must be a positive multiple "
            f"of the Fabric world size ({world_size})"
        )
    per_device_batch_size = args.batch_size // world_size

    pretrained =  False
    lr_cos = False
    save_ckp = True
    report_psnr = True

    ckp_interval = 20
    

    lr = {"G": args.lr,
        "WD": args.weight_decay
        }


    noise_model = {'noise_type':'g',
                   'sigma':args.sigma,
                   'gamma':args.gamma}

    lambda_meas = 1
    lambda_null = 1

    # Build dataloader and let Fabric set up distributed sampling
    dataloader = CVDB_CVPR(dataset_name='Urban100', mode='train',
                           batch_size=per_device_batch_size, shuffle=False, crop_size=(512, 512),
                           resize=True) 
    dataloader = fabric.setup_dataloaders(dataloader)  # distribute and add sampler

    validation_set = CVDB_CVPR(dataset_name='Urban100', mode='val',
                               batch_size=per_device_batch_size, shuffle=False, crop_size=(512, 512),
                               resize=True)
    validation_set = fabric.setup_dataloaders(validation_set)
    
    physics = Inpainting(img_heigth=256, img_width=256,
                         mask_rate=args.mask_rate, device=device, noise_model=noise_model)  # per-rank device [^1]


    # Example finite group G
    #G = [(i, (i, i)) for i in range(7)]

    G = [
        (i, (dy, dx))
        for i, (dy, dx) in enumerate(
            ( (dy, dx)
              for dy in range(-128, 128)
              for dx in range(-128, 128)
              if not (dy == 0 and dx == 0)))]

    # Set dtype to float32 to be consistent with Fabric precision
    ear = EAR(in_channels=3, out_channels=3, img_width=256, img_height=256,
              dtype=torch.float32, device=device)  # was torch.float; now bf16 [^1]
    
    
    ear.train_joint(dataloader, validation_set, G, physics, apply_d4, args.epochs, lr,
                    lambda_meas, lambda_null, pretrained, save_ckp, ckp_interval, lr_cos, report_psnr, args, fabric)



if __name__ == '__main__':
    main()