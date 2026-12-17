# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 15:28:10 2026

@author: benja
"""

import os
import torch
from torch.optim import Adam
from models.unet_conditioned import CondUNet
from models.unet import UNet

from .closure.ear_end2end import closure_joint_end2end, validate_joint_end2end


from utils.nn import adjust_learning_rate
from utils.logger import get_timestamp, LOG




class EAR(object):
    def __init__(self, in_channels, out_channels, img_width, img_height, dtype, device):
        """
        Equivariance- Augumented Reconstruction
        """
        super(EAR, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_width = img_width
        self.img_height = img_height

        # dtype kommt aus train_EAR und ist nun torch.float32
        self.dtype = dtype
        self.device = device

    @staticmethod
    def _unwrap(model):
        # unwrap if Fabric/torch wrapped with DDP
        return getattr(model, "module", model)


    def train_joint(self, dataloader, validation_set, G, physics, transform, epochs, lr,
                    lambda_meas, lambda_null, pretrained, save_ckp, ckp_interval,
                    lr_cos, report_psnr, args, fabric):
        """
        Fabric-wrapped joint training for f-network (CondUNet) and R-network (UNet).
        """
        if fabric.global_rank == 0:
            timestamp = get_timestamp()
        else:
            timestamp = None

        timestamp = fabric.broadcast(timestamp, src=0)
        save_path = './ckp/{}_joint'.format(timestamp)

        if fabric.global_rank == 0:
            os.makedirs(save_path, exist_ok=True)

        # Modelle
        generator_f = CondUNet(in_channels=self.in_channels,
                            out_channels=self.out_channels, residual=True,
                            circular_padding=True, cat=True)

        generator_R = UNet(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            compact=5,
            residual=True,
            circular_padding=True,
            cat=True
        )

        # Optionales Pretraining
            checkpoint_f = torch.load(
                os.path.join(pretrained, 'f_ckp.pth.tar'),
                map_location=self.device
            )
            checkpoint_f = torch.load(pretrained+"f_ckp.pth.tar", map_location=self.device)
            generator_f.load_state_dict(checkpoint_f['state_dict'])
            checkpoint_R = torch.load(pretrained+"R_ckp.pth.tar", map_location=self.device)
            generator_R.load_state_dict(checkpoint_R['state_dict'])

        criterion = torch.nn.MSELoss().to(self.device)
        criterion_val = torch.nn.MSELoss().to(self.device)
        optimizer_f = Adam(generator_f.parameters(), lr=lr['G'], weight_decay=lr['WD'])
        optimizer_R = Adam(generator_R.parameters(), lr=lr['G'], weight_decay=lr['WD'])

        generator_f, optimizer_f = fabric.setup(generator_f, optimizer_f)
        generator_R, optimizer_R = fabric.setup(generator_R, optimizer_R)

        log = None
        if fabric.global_rank == 0:
            log = LOG(save_path, filename='training_loss',
                    field_name=['epoch', 'loss_f', 'val_f', 'meas_loss', 'null_loss', 'loss_R', 'val_R'])

        best_val_loss_f = float("inf")
        patience_counter_f = 0
        exit_counter_f = 0
        best_val_loss_R = float("inf")
        patience_counter_R = 0
        exit_counter_R = 0


        if fabric.global_rank == 0:
            state_f = {'epoch': -1,
                        'state_dict': self._unwrap(generator_f).state_dict(),
                        'optimizer': optimizer_f.state_dict(),
                        'args': args.__dict__}
            torch.save(state_f, os.path.join(save_path, 'f_ckp.pth.tar'))
            
        fabric.barrier()

        for epoch in range(epochs):

            loss_f, loss_meas, loss_null, loss_R = closure_joint_end2end(
                generator_f, generator_R, dataloader, optimizer_f, optimizer_R, criterion,
                G, physics, transform, lambda_meas, lambda_null, self.device, fabric, save_path,
                self.dtype, report_psnr
            )

            val_f, val_R = validate_joint_end2end(
                generator_f, generator_R, validation_set, criterion_val,
                G, physics, transform, lambda_meas, lambda_null, self.device, fabric, save_path, self.dtype
            )
            

            if fabric.global_rank == 0:
                log.record(epoch + 1, loss_f, val_f, loss_meas, loss_null, loss_R, val_R)
                print('{}\tEpoch[{}/{}]\tf={:.4e}\tval_f={:.4e}\tmeas={:.4e}\tnull={:.4e}\tR={:.4e}\tval_R={:.4e}'
                    .format(get_timestamp(), epoch, epochs, loss_f, val_f, loss_meas, loss_null, loss_R, val_R))

                # Checkpoints
                if val_f < best_val_loss_f:
                    state_f = {'epoch': epoch,
                            'state_dict': self._unwrap(generator_f).state_dict(),
                            'optimizer': optimizer_f.state_dict(),
                            'args': args.__dict__}
                    torch.save(state_f, os.path.join(save_path, 'f_ckp.pth.tar'))

                if val_R < best_val_loss_R:
                    state_R = {'epoch': epoch,
                            'state_dict': self._unwrap(generator_R).state_dict(),
                            'optimizer': optimizer_R.state_dict(),
                            'args': args.__dict__}
                    torch.save(state_R, os.path.join(save_path, 'R_ckp.pth.tar'))

                # Optional interval checkpointing
                if save_ckp and epoch > 0 and epoch % ckp_interval == 0:
                    state = {
                        "epoch": epoch,
                        "state_dict": self._unwrap(generator_f).state_dict(),
                        "args": args.__dict__
                    }

                    torch.save(
                        state,
                        os.path.join(
                            save_path,
                            "ckp_f_{}.pth.tar".format(epoch)
                        )
                    )
                if save_ckp and epoch > 0 and epoch % ckp_interval == 0:
                    state = {
                        "epoch": epoch,
                        "state_dict": self._unwrap(generator_R).state_dict(),
                        "args": args.__dict__
                    }

                    torch.save(
                        state,
                        os.path.join(
                            save_path,
                            "ckp_R_{}.pth.tar".format(epoch)
                        )
                    )

                # finales Speichern
                if epoch + 1 == epochs:
                    state_f = {'epoch': epoch,
                            'state_dict': self._unwrap(generator_f).state_dict(),
                            'optimizer': optimizer_f.state_dict(),
                            'args': args.__dict__}
                    torch.save(state_f, os.path.join(save_path, 'f_ckp_{}.pth.tar'.format(epoch)))

                    state_R = {'epoch': epoch,
                            'state_dict': self._unwrap(generator_R).state_dict(),
                            'optimizer': optimizer_R.state_dict(),
                            'args': args.__dict__}
                    torch.save(state_R, os.path.join(save_path, 'R_ckp_{}.pth.tar'.format(epoch)))


                best_val_loss_f, patience_counter_f, exit_counter_f = adjust_learning_rate(optimizer_f, epoch, lr['G'], lr_cos, epochs, val_f,
                                best_val_loss_f, patience_counter_f, exit_counter_f, patience=10, min_delta=1e-8, factor=0.5)

                best_val_loss_R, patience_counter_R, exit_counter_R = adjust_learning_rate(optimizer_R, epoch, lr['G'], lr_cos, epochs, val_R,
                    best_val_loss_R, min(exit_counter_f-11,patience_counter_R), exit_counter_R, patience=10, min_delta=1e-8, factor=0.5)


            # -----------------------------------------
            # Early stopping synchronisieren
            # -----------------------------------------

            stop_training = torch.tensor(
                int(
                    exit_counter_f > 65
                    and exit_counter_R > 65
                ),
                device=self.device,
                dtype=torch.int
            )

            torch.distributed.broadcast(
                stop_training,
                src=0
            )

            if stop_training.item() == 1:
                break

            # -----------------------------------------
            # LR synchronisieren
            # -----------------------------------------

            lr_f = torch.tensor(
                optimizer_f.param_groups[0]["lr"],
                device=self.device
            )

            lr_R = torch.tensor(
                optimizer_R.param_groups[0]["lr"],
                device=self.device
            )

            torch.distributed.broadcast(lr_f, src=0)
            torch.distributed.broadcast(lr_R, src=0)

            for param_group in optimizer_f.param_groups:
                param_group["lr"] = lr_f.item()

            for param_group in optimizer_R.param_groups:
                param_group["lr"] = lr_R.item()
        
        if fabric.global_rank == 0 and log is not None:
            log.close()


