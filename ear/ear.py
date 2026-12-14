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

from .closure.ear_end2end import closure_f_end2end, closure_R_end2end, closure_joint_end2end, validate_joint_end2end
from .closure.supervised import closure_supervised, validate_supervised, closure_supervised_joint, validate_supervised_joint

from utils.nn import adjust_learning_rate
from utils.logger import get_timestamp, LOG

import torch.nn as nn
import torch.nn.functional as F
import time



class PSNRLoss(nn.Module):
    def __init__(self, max_val=1.0, eps=1e-8):
        super().__init__()
        self.max_val = max_val
        self.eps = eps

    def forward(self, pred, target):
        mse = torch.mean((pred - target) ** 2)
        psnr = 10 * torch.log10(
            self.max_val**2 / (mse + self.eps)
        )
        return -psnr


class StableEdgeLoss(nn.Module):
    def __init__(self, epsilon=1e-3, l1_weight=0.5):
        super().__init__()
        self.epsilon = epsilon
        self.l1_weight = l1_weight

        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32)
        sobel_y = sobel_x.t()

        self.register_buffer("sobel_x", sobel_x.view(1,1,3,3))
        self.register_buffer("sobel_y", sobel_y.view(1,1,3,3))

    def gradient(self, x):
        C = x.shape[1]
        sobel_x = self.sobel_x.expand(C, 1, 3, 3)
        sobel_y = self.sobel_y.expand(C, 1, 3, 3)
        grad_x = F.conv2d(x, sobel_x, padding=1, groups=C)
        grad_y = F.conv2d(x, sobel_y, padding=1, groups=C)
        return torch.sqrt(grad_x**2 + grad_y**2 + self.epsilon**2)

    def forward(self, pred, target):
        pred_grad = self.gradient(pred)
        target_grad = self.gradient(target)
        edge = F.l1_loss(pred_grad, target_grad)
        l1 = F.l1_loss(pred, target)
        return edge + self.l1_weight * l1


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

    def train_f(self, dataloader, G, physics, transform, epochs, lr, ckp_interval,
                schedule, pretrained, lr_cos, save_ckp, report_psnr, args, fabric):
        """
        Fabric-wrapped training for f-network (CondUNet) [^2]
        """
        save_path = './ckp/{}_f'.format(get_timestamp())
        closure_f = closure_f_end2end

        # Only rank 0 creates directories and logs
        if fabric.global_rank == 0:
            os.makedirs(save_path, exist_ok=True)

        # Model and optimizer
        generator = CondUNet(in_channels=self.in_channels,
                             out_channels=self.out_channels, residual=True,
                             circular_padding=True, cat=True)

        if pretrained:
            checkpoint = torch.load(pretrained, map_location=self.device)
            generator.load_state_dict(checkpoint['state_dict'])

        criterion = torch.nn.MSELoss().to(self.device)
        optimizer = Adam(generator.parameters(), lr=lr['G'], weight_decay=lr['WD'])

        # Let Fabric wrap model and optimizer with DDP
        generator, optimizer = fabric.setup(generator, optimizer)

        log = None
        if fabric.global_rank == 0:
            log = LOG(save_path, filename='training_loss',
                      field_name=['epoch', 'loss'])

        for epoch in range(epochs):
            adjust_learning_rate(optimizer, epoch, lr['G'], lr_cos, epochs, schedule)

            loss = closure_f(generator, dataloader, optimizer, criterion, G, physics,
                             transform, self.device, fabric, self.dtype, report_psnr)

            if fabric.global_rank == 0:
                log.record(epoch + 1, loss)
                print('{}\tEpoch[{}/{}]\tloss={:.4e}'
                      .format(get_timestamp(), epoch, epochs, loss))

                # Checkpointing nur auf Rank 0
                if save_ckp and epoch > 0 and epoch % ckp_interval == 0:
                    state = {'epoch': epoch,
                             'state_dict': self._unwrap(generator).state_dict(),
                             'optimizer': optimizer.state_dict(),
                             'args': args.__dict__}
                    torch.save(state, os.path.join(save_path, 'ckp_{}.pth.tar'.format(epoch)))

                if epoch + 1 == epochs:
                    state = {'epoch': epoch,
                             'state_dict': self._unwrap(generator).state_dict(),
                             'optimizer': optimizer.state_dict(),
                             'args': args.__dict__}
                    torch.save(state, os.path.join(save_path, 'ckp_{}.pth.tar'.format(epoch)))

        if fabric.global_rank == 0 and log is not None:
            log.close()

        return save_path

    def train_R(self, dataloader, G, physics , transform, epochs, lr, lambda_meas, lambda_null, ckp_interval,
                schedule, pretrained, lr_cos, save_ckp, report_psnr, save_path_f, args, fabric):
        """
        Fabric-wrapped training for R-network (UNet) while loading f-network weights [^10]
        """
        save_path = './ckp/{}_R'.format(get_timestamp())

        if fabric.global_rank == 0:
            os.makedirs(save_path, exist_ok=True)

        # R-network (with optimizer)
        generator_R = UNet(in_channels=self.in_channels,
                           out_channels=self.out_channels,
                           compact=4, residual=True,
                           circular_padding=True, cat=True)

        criterion = torch.nn.MSELoss().to(self.device)
        optimizer = Adam(generator_R.parameters(), lr=lr['G'], weight_decay=lr['WD'])

        generator_R, optimizer = fabric.setup(generator_R, optimizer)

        # f-network (inference only); keep as plain module on this rank’s device
        from models.unet_conditioned import CondUNet as _CondUNet
        generator_f = _CondUNet(in_channels=self.in_channels,
                                out_channels=self.out_channels, residual=True,
                                circular_padding=True, cat=True).to(self.device)

        checkpoint_f = torch.load(save_path_f + '/ckp_499.pth.tar', map_location=self.device)
        generator_f.load_state_dict(checkpoint_f['state_dict'])

        if pretrained:
            checkpoint_R = torch.load(pretrained, map_location=self.device)
            self._unwrap(generator_R).load_state_dict(checkpoint_R['state_dict'])

        log = None
        if fabric.global_rank == 0:
            log = LOG(save_path, filename='training_loss',
                      field_name=['epoch', 'meas_loss', 'null_loss', 'loss_total'])

        closure_R = closure_R_end2end

        for epoch in range(epochs):
            adjust_learning_rate(optimizer, epoch, lr['G'], lr_cos, epochs, schedule)

            loss = closure_R(generator_R, generator_f, dataloader, optimizer, criterion,
                             G, physics, transform, lambda_meas, lambda_null, self.device, fabric,
                             self.dtype, report_psnr)

            if fabric.global_rank == 0:
                log.record(epoch + 1, *loss)
                print('{}\tEpoch[{}/{}]\tmeas={:.4e}\tnull={:.4e}\tloss={:.4e}'
                      .format(get_timestamp(), epoch, epochs, *loss))

                if save_ckp and epoch > 0 and epoch % ckp_interval == 0:
                    state = {'epoch': epoch,
                             'state_dict': self._unwrap(generator_R).state_dict(),
                             'optimizer': optimizer.state_dict(),
                             'args': args.__dict__}
                    torch.save(state, os.path.join(save_path, 'ckp_{}.pth.tar'.format(epoch)))

                # WICHTIG: Finales Speichern nur auf Rank 0 (vorher fehlte die Rank-Grenze) [^6]
                if epoch + 1 == epochs:
                    state = {'epoch': epoch,
                             'state_dict': self._unwrap(generator_R).state_dict(),
                             'optimizer': optimizer.state_dict(),
                             'args': args.__dict__}
                    torch.save(state, os.path.join(save_path, 'ckp_{}.pth.tar'.format(epoch)))

        if fabric.global_rank == 0 and log is not None:
            log.close()


    def train_joint(self, dataloader, validation_set, G, physics, transform, epochs, lr,
                    lambda_meas, lambda_null, pretrained, save_ckp, ckp_interval,
                    lr_cos, report_psnr, args, fabric):
        """
        Fabric-wrapped joint training for f-network (CondUNet) and R-network (UNet).
        Minimaler Trainer analog zu train_f: Setup + epoch loop, die gesamte
        Loss- und Batch-Logik steckt in closure_joint_end2end.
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
            compact=5,            # ← now uses all 5 levels
            residual=True,
            circular_padding=True,
            cat=True
        )

        # Optionales Pretraining (wie in train_f/R: nur f/R falls Pfad gesetzt)
        if pretrained:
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


    def train_sup(self, dataloader, validation_set, G, physics, epochs, lr,
              pretrained, save_ckp, ckp_interval, lr_cos, report_psnr, args, fabric):
        """
        Fabric-wrapped supervised path (if used)
        """
        save_path = './ckp/{}_sup_{}_{}_sigma{}_gamma{}' \
            .format(get_timestamp(), physics.name,
                    physics.noise_model['noise_type'],
                    physics.noise_model['sigma'],
                    physics.noise_model['gamma'])
        if physics.name == 'ct':
            save_path += '_I0_{}'.format(physics.I0)

        if fabric.global_rank == 0:
            os.makedirs(save_path, exist_ok=True)

        generator = UNet(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            compact=5,            # ← now uses all 5 levels
            residual=True,
            circular_padding=True,
            cat=True
        )

        if pretrained:
            checkpoint = torch.load(pretrained, map_location=self.device)
            generator.load_state_dict(checkpoint['state_dict'])

        criterion = torch.nn.MSELoss().to(self.device)
        criterion_val = torch.nn.MSELoss().to(self.device)
        optimizer = Adam(generator.parameters(), lr=lr['G'], weight_decay=lr['WD'])

        generator, optimizer = fabric.setup(generator, optimizer)

        log = None
        if fabric.global_rank == 0:
            log = LOG(save_path, filename='training_loss',
                    field_name=['epoch', 'loss_total', 'val_loss', 'psnr', 'mse'])

        best_val_loss = float("inf")
        patience_counter = 0
        exit_counter = 0

        for epoch in range(epochs):

            loss = closure_supervised(
                generator, dataloader, physics, optimizer,
                criterion, G, self.dtype, self.device, fabric, report_psnr
            )

            val_loss = validate_supervised(
                generator,
                validation_set,
                physics,
                criterion_val,
                self.dtype,
                self.device,
                fabric
            )

            if fabric.global_rank == 0:
                log.record(epoch + 1, loss[0], val_loss, loss[1], loss[2])

                print(
                    '{}\tEpoch[{}/{}]\tloss={:.4e}\tval_loss={:.4e}\tpsnr={:.4f}\tmse={:.4e}'
                    .format(
                        get_timestamp(),
                        epoch,
                        epochs,
                        loss[0],
                        val_loss,
                        loss[1],
                        loss[2]
                    )
                )

                # Checkpoints
                if val_loss < best_val_loss:
                    state = {
                        'epoch': epoch,
                        'state_dict': self._unwrap(generator).state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'args': args.__dict__
                    }

                    torch.save(
                        state,
                        os.path.join(
                            save_path,
                            'ckp.pth.tar'
                        )
                    )
                # Optional interval checkpointing
                if save_ckp and epoch > 0 and epoch % ckp_interval == 0:
                    state = {
                        "epoch": epoch,
                        "state_dict": self._unwrap(generator).state_dict(),
                        "args": args.__dict__
                    }

                    torch.save(
                        state,
                        os.path.join(
                            save_path,
                            "ckp_{}.pth.tar".format(epoch)
                        )
                    )
                # finales Speichern
                if epoch + 1 == epochs:
                    state = {
                        'epoch': epoch,
                        'state_dict': self._unwrap(generator).state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'args': args.__dict__
                    }

                    torch.save(
                        state,
                        os.path.join(
                            save_path,
                            'ckp_{}.pth.tar'.format(epoch)
                        )
                    )

                best_val_loss, patience_counter, exit_counter = adjust_learning_rate(
                    optimizer,
                    epoch,
                    lr['G'],
                    lr_cos,
                    epochs,
                    val_loss,
                    best_val_loss,
                    patience_counter,
                    exit_counter,
                    patience=10,
                    min_delta=1e-8,
                    factor=0.5
                )


            # =========================================
            # Early stopping Signal
            # =========================================

            stop_tensor = torch.tensor(
                int(
                    exit_counter > 65
                ) if fabric.global_rank == 0 else 0,
                device=self.device,
                dtype=torch.int
            )

            torch.distributed.broadcast(
                stop_tensor,
                src=0
            )

            if stop_tensor.item() == 1:
                break

            # LR von Rank 0 an alle GPUs senden
            lr_tensor = torch.tensor(
                optimizer.param_groups[0]["lr"],
                device=self.device,
                dtype=torch.float32
            )

            torch.distributed.broadcast(
                lr_tensor,
                src=0
            )

            # Auf jeder GPU setzen
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_tensor.item()


        if fabric.global_rank == 0 and log is not None:
            log.close()


    def train_sup_joint(
        self,
        dataloader,
        validation_set,
        G,
        physics,
        transform,
        epochs,
        lr,
        lambda_meas,
        lambda_null,
        pretrained,
        save_ckp,
        ckp_interval,
        lr_cos,
        args,
        fabric
    ):
        """
        Supervised joint inpainting training.

        S_f:
            learns the inpainting/nullspace part supervised from ground truth.

        S_R:
            learns identity on known region and S_f output on nullspace.
        """

        if fabric.global_rank == 0:
            timestamp = get_timestamp()
        else:
            timestamp = None

        timestamp = fabric.broadcast(timestamp, src=0)

        save_path = './ckp/{}_sup_joint_{}_{}_sigma{}_gamma{}'.format(
            timestamp,
            physics.name,
            physics.noise_model['noise_type'],
            physics.noise_model['sigma'],
            physics.noise_model['gamma']
        )

        if physics.name == 'ct':
            save_path += '_I0_{}'.format(physics.I0)

        if fabric.global_rank == 0:
            os.makedirs(save_path, exist_ok=True)

        S_f = CondUNet(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            residual=True,
            circular_padding=True,
            cat=True
        )

        S_R = UNet(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            compact=5,
            residual=True,
            circular_padding=True,
            cat=True
        )

        if pretrained:
            checkpoint_f = torch.load(
                os.path.join(pretrained, 'S_f_ckp.pth.tar'),
                map_location=self.device
            )
            S_f.load_state_dict(checkpoint_f['state_dict'])

            checkpoint_R = torch.load(
                os.path.join(pretrained, 'S_R_ckp.pth.tar'),
                map_location=self.device
            )
            S_R.load_state_dict(checkpoint_R['state_dict'])

        criterion = torch.nn.MSELoss().to(self.device)
        criterion_val = torch.nn.MSELoss().to(self.device)

        optimizer_f = Adam(
            S_f.parameters(),
            lr=lr['G'],
            weight_decay=lr['WD']
        )

        optimizer_R = Adam(
            S_R.parameters(),
            lr=lr['G'],
            weight_decay=lr['WD']
        )

        S_f, optimizer_f = fabric.setup(S_f, optimizer_f)
        S_R, optimizer_R = fabric.setup(S_R, optimizer_R)

        log = None

        if fabric.global_rank == 0:
            log = LOG(
                save_path,
                filename='training_loss',
                field_name=[
                    'epoch',
                    'loss_S_f',
                    'val_S_f',
                    'id_loss',
                    'null_loss',
                    'loss_S_R',
                    'val_S_R'
                ]
            )

        best_val_loss_f = float("inf")
        patience_counter_f = 0
        exit_counter_f = 0

        best_val_loss_R = float("inf")
        patience_counter_R = 0
        exit_counter_R = 0

        if fabric.global_rank == 0:
            state_f = {'epoch': -1,
                        'state_dict': self._unwrap(S_f).state_dict(),
                        'optimizer': optimizer_f.state_dict(),
                        'args': args.__dict__}
            torch.save(state_f, os.path.join(save_path, 'S_f_ckp.pth.tar'))
            
        fabric.barrier()

        for epoch in range(epochs):

            loss_f, loss_id, loss_null, loss_R = closure_supervised_joint(
                S_f,
                S_R,
                dataloader,
                G,
                physics,
                transform,
                optimizer_f,
                optimizer_R,
                criterion,
                lambda_meas,
                lambda_null,
                save_path,
                self.dtype,
                self.device,
                fabric
            )

            val_f, val_R = validate_supervised_joint(
                S_f,
                S_R,
                validation_set,
                G,
                physics,
                transform,
                criterion_val,
                lambda_meas,
                lambda_null,
                save_path,
                self.dtype,
                self.device,
                fabric
            )

            if fabric.global_rank == 0:
                log.record(
                    epoch + 1,
                    loss_f,
                    val_f,
                    loss_id,
                    loss_null,
                    loss_R,
                    val_R
                )

                print(
                    '{}\tEpoch[{}/{}]\tS_f={:.4e}\tval_S_f={:.4e}\tid={:.4e}\tnull={:.4e}\tS_R={:.4e}\tval_S_R={:.4e}'
                    .format(
                        get_timestamp(),
                        epoch,
                        epochs,
                        loss_f,
                        val_f,
                        loss_id,
                        loss_null,
                        loss_R,
                        val_R
                    )
                )

                if val_f < best_val_loss_f:
                    state_f = {
                        'epoch': epoch,
                        'state_dict': self._unwrap(S_f).state_dict(),
                        'optimizer': optimizer_f.state_dict(),
                        'args': args.__dict__
                    }

                    torch.save(
                        state_f,
                        os.path.join(save_path, 'S_f_ckp.pth.tar')
                    )

                if val_R < best_val_loss_R:
                    state_R = {
                        'epoch': epoch,
                        'state_dict': self._unwrap(S_R).state_dict(),
                        'optimizer': optimizer_R.state_dict(),
                        'args': args.__dict__
                    }

                    torch.save(
                        state_R,
                        os.path.join(save_path, 'S_R_ckp.pth.tar')
                    )
                # Optional interval checkpointing
                if save_ckp and epoch > 0 and epoch % ckp_interval == 0:
                    state = {
                        "epoch": epoch,
                        "state_dict": self._unwrap(S_f).state_dict(),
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
                        "state_dict": self._unwrap(S_R).state_dict(),
                        "args": args.__dict__
                    }

                    torch.save(
                        state,
                        os.path.join(
                            save_path,
                            "ckp_R_{}.pth.tar".format(epoch)
                        )
                    )


                if epoch + 1 == epochs:
                    state_f = {
                        'epoch': epoch,
                        'state_dict': self._unwrap(S_f).state_dict(),
                        'optimizer': optimizer_f.state_dict(),
                        'args': args.__dict__
                    }

                    torch.save(
                        state_f,
                        os.path.join(
                            save_path,
                            'S_f_ckp_{}.pth.tar'.format(epoch)
                        )
                    )

                    state_R = {
                        'epoch': epoch,
                        'state_dict': self._unwrap(S_R).state_dict(),
                        'optimizer': optimizer_R.state_dict(),
                        'args': args.__dict__
                    }

                    torch.save(
                        state_R,
                        os.path.join(
                            save_path,
                            'S_R_ckp_{}.pth.tar'.format(epoch)
                        )
                    )

                best_val_loss_f, patience_counter_f, exit_counter_f = adjust_learning_rate(
                    optimizer_f,
                    epoch,
                    lr['G'],
                    lr_cos,
                    epochs,
                    val_f,
                    best_val_loss_f,
                    patience_counter_f,
                    exit_counter_f,
                    patience=10,
                    min_delta=1e-8,
                    factor=0.5
                )

                best_val_loss_R, patience_counter_R, exit_counter_R = adjust_learning_rate(
                    optimizer_R,
                    epoch,
                    lr['G'],
                    lr_cos,
                    epochs,
                    val_R,
                    best_val_loss_R,
                    min(patience_counter_R,exit_counter_f-11),
                    exit_counter_R,
                    patience=10,
                    min_delta=1e-8,
                    factor=0.5
                )

            stop_training = torch.tensor(
                int(
                    exit_counter_f > 65
                    and exit_counter_R > 65
                ) if fabric.global_rank == 0 else 0,
                device=self.device,
                dtype=torch.int
            )

            torch.distributed.broadcast(stop_training, src=0)

            if stop_training.item() == 1:
                break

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

        return save_path