# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 15:54:18 2026

@author: benja
"""

import os
import copy
import torch
import torch.distributed as dist
import torch.nn.functional as F
import numpy as np
import random
from transforms.translation import apply_translation, apply_vflip, apply_d4



def closure_f_end2end(
    net,
    dataloader,
    optimizer,
    criterion,
    G,
    physics,
    transform,
    device,
    fabric,
    dtype=torch.float32,
    report=True
):
    net.train()
    loss_seq = []

    Mb = physics.mask.to(device).type(dtype)
    M1b = 1.0 - Mb

    for x in dataloader:
        x = x[0] if isinstance(x, list) else x
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = x.to(device, dtype=dtype, non_blocking=True)

        y = physics.A(x, add_noise=True)

        optimizer.zero_grad(set_to_none=True)

        if transform is apply_translation:
            k = 8
            G_sample = random.sample(G, k)
        elif transform is apply_vflip:
            G_sample = [(0, (0, 0))]
            k = 1
        elif transform is apply_d4:
            k = len(G)
            G_sample = G

        loss_g = 0.0

        for _, shift in G_sample:
            Tgy = transform(y, shift)
            Tg_b = transform(Mb, shift)

            inp = Mb * Tgy

            inp_mask = Tg_b.unsqueeze(0).unsqueeze(0)
            inp_mask = inp_mask.expand(x.size(0), -1, -1, -1)

            pred = net(inp, inp_mask)

            pred_masked = M1b * Tg_b * pred
            target = M1b * Tgy

            loss_g = loss_g + criterion(pred_masked, target)

        loss_g = loss_g / k

        fabric.backward(loss_g)
        optimizer.step()

        loss_seq.append(loss_g.detach().item())

    return np.mean(loss_seq) if report else loss_seq


def f_g(f_base, transform, x, shift):
    x_shifted = transform(x, (-shift[0], -shift[1]))
    out = f_base(x_shifted)
    return transform(out, shift)


def closure_R_end2end(
    R_net,
    f_net,
    dataloader,
    optimizer,
    criterion,
    G,
    physics,
    transform,
    lambda_meas,
    lambda_null,
    device,
    fabric,
    dtype=torch.float32,
    report=True
):
    R_net.train()
    f_net.eval()

    loss_meas_seq = []
    loss_null_seq = []
    loss_seq = []

    mask_b = physics.mask.to(device).type(dtype)
    M1b = 1.0 - mask_b

    for x in dataloader:
        x = x[0] if isinstance(x, list) else x
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = x.to(device, dtype=dtype, non_blocking=True)
        y = physics.A(x, add_noise=True)

        optimizer.zero_grad(set_to_none=True)

        Ry = R_net(y)
        
        # measurement loss
        sigma = physics.noise_model['sigma']
        if sigma == 0:
            L_meas = criterion(mask_b * Ry, y)
        elif sigma > 0:
            step = random.randint(0, 15)
            L_meas = noise2self_measurement_loss(y, R_net, mask_b, criterion, step, device)
        
        # null-space target N_theta(y)
        with torch.no_grad():
            N_theta, r_mask = compute_nullspace_target(
                y, f_net, G, mask_b, transform, device
            )
        
        # null-space loss
        L_null = criterion(r_mask * M1b * Ry, r_mask * N_theta)
        
        # total loss
        loss = lambda_meas * L_meas + lambda_null * L_null

        fabric.backward(loss)
        optimizer.step()

        loss_meas_seq.append(L_meas.item())
        loss_null_seq.append(L_null.item())
        loss_seq.append(loss.item())

    result = [
        np.mean(loss_meas_seq),
        np.mean(loss_null_seq),
        np.mean(loss_seq)
    ]

    return result if report else loss_seq


def closure_joint_end2end(
    f_net,
    R_net,
    dataloader,
    optimizer_f,
    optimizer_R,
    criterion,
    G,
    physics,
    transform,
    lambda_meas,
    lambda_null,
    device,
    fabric,
    save_path,
    dtype=torch.float32,
    report=True
):
    f_net.train()
    R_net.train()

    f_ckp_path = os.path.join(save_path, 'f_ckp.pth.tar')
    f_best = copy.deepcopy(f_net)
    checkpoint = torch.load(f_ckp_path, map_location=device)
    f_best.load_state_dict(checkpoint['state_dict'])
    f_best.eval()

    loss_f_seq = []
    loss_meas_seq = []
    loss_null_seq = []
    loss_R_seq = []

    Mb = physics.mask.to(device).type(dtype)
    M1b = 1.0 - Mb

    for x in dataloader:
        x = x[0] if isinstance(x, list) else x
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = x.to(device, dtype=dtype, non_blocking=True)

        # Synthesized measurement
        y = physics.A(x, add_noise=True)

        # --------------------
        # f-step (wie closure_f_end2end)
        # --------------------
        optimizer_f.zero_grad(set_to_none=True)

        if transform is apply_translation:
            k = 8
            G_sample = random.sample(G, k)
        elif transform is apply_vflip:
            G_sample = [(0, (0, 0))]
            k = 1
        elif transform is apply_d4:
            k = len(G)
            G_sample = G


        loss_g = 0.0
        for _, shift in G_sample:
            Tgy = transform(y, shift)
            Tg_b = transform(Mb, shift)

            inp = Mb * Tgy
            inp_mask = Tg_b.unsqueeze(0).unsqueeze(0)
            inp_mask = inp_mask.expand(x.size(0), -1, -1, -1)

            pred = f_net(inp, inp_mask)

            pred_masked = M1b * Tg_b * pred
            target = M1b * Tgy

            loss_g = loss_g + criterion(pred_masked, target)

        loss_g = loss_g / k
        fabric.backward(loss_g)
        optimizer_f.step()
        loss_f_seq.append(loss_g.detach().item())

        # --------------------
        # R-step (wie closure_R_end2end)
        # --------------------
        optimizer_R.zero_grad(set_to_none=True)

        Ry = R_net(y)

        sigma = physics.noise_model['sigma']
        if sigma == 0:
            L_meas = criterion(Mb * Ry, y)
        else:
            step_idx = random.randint(0, 15)
            L_meas = noise2self_measurement_loss(y, R_net, Mb, criterion, step_idx, device)

        with torch.no_grad():
            N_theta, r_mask = compute_nullspace_target(
                y, f_best, G, Mb, transform, device
            )

        L_null = criterion(r_mask * M1b * Ry, r_mask * N_theta)

        loss_total_R = lambda_meas * L_meas + lambda_null * L_null

        fabric.backward(loss_total_R)
        optimizer_R.step()

        loss_meas_seq.append(L_meas.item())
        loss_null_seq.append(L_null.item())
        loss_R_seq.append(loss_total_R.item())

    result = [
        np.mean(loss_f_seq),
        np.mean(loss_meas_seq),
        np.mean(loss_null_seq),
        np.mean(loss_R_seq),
    ]

    return result if report else [loss_f_seq, loss_meas_seq, loss_null_seq, loss_R_seq]


def validate_joint_end2end(
    f_net,
    R_net,
    dataloader,
    criterion,
    G,
    physics,
    transform,
    lambda_meas,
    lambda_null,
    device,
    fabric,
    save_path,
    dtype=torch.float32,
):
    f_net.eval()
    R_net.eval()

    f_ckp_path = os.path.join(save_path, 'f_ckp.pth.tar')
    f_best = copy.deepcopy(f_net)
    checkpoint = torch.load(f_ckp_path, map_location=device)
    f_best.load_state_dict(checkpoint['state_dict'])
    f_best.eval()

    # -----------------------------------------
    # Global loss sums
    # -----------------------------------------

    loss_f_sum = torch.tensor(
        0.0,
        device=device,
        dtype=dtype
    )

    loss_R_sum = torch.tensor(
        0.0,
        device=device,
        dtype=dtype
    )

    n_elements = torch.tensor(
        0,
        device=device,
        dtype=torch.long
    )

    Mb = physics.mask.to(device).type(dtype)
    M1b = 1.0 - Mb

    with torch.no_grad():

        for x in dataloader:

            x = x[0] if isinstance(x, list) else x

            if x.dim() == 3:
                x = x.unsqueeze(1)

            x = x.to(
                device,
                dtype=dtype,
                non_blocking=True
            )

            # ---------------------------------
            # Synthesized measurement
            # ---------------------------------

            y = physics.A(
                x,
                add_noise=True
            )

            # ---------------------------------
            # Validation f
            # ---------------------------------

            if transform is apply_translation:
                k = 8
                G_sample = random.sample(G, k)

            elif transform is apply_vflip:
                G_sample = [(0, (0, 0))]
                k = 1

            elif transform is apply_d4:
                G_sample = G
                k = len(G_sample)

            loss_g = 0.0
            num = torch.zeros_like(y)
            denom = torch.zeros_like(y) + Mb
            for _, shift in G_sample:

                Tgy = transform(y, shift)
                Tg_b = transform(Mb, shift)

                #same as supervised validation
                #inp = Tg_b * y
                inp = Mb * Tgy

                inp_mask = Tg_b.unsqueeze(0).unsqueeze(0)
                inp_mask = inp_mask.expand(
                    x.size(0),
                    -1,
                    -1,
                    -1
                )

                pred = f_net(
                    inp,
                    inp_mask
                )




                ## same as supervised validation
                #num += Tg_b * pred
                #denom += Tg_b
            

                
                pred_masked = M1b * Tg_b * pred
                target = M1b * Tgy

                loss_g = loss_g + criterion(
                    pred_masked,
                    target
                )

            loss_g = loss_g / k    
            

            ## same as supervised validation
            #N_theta = M1b * (num / denom)
            #loss_g = criterion(N_theta + Mb * y, x)
            

            # ---------------------------------
            # Validation R
            # ---------------------------------

            Ry = R_net(y)

            sigma = physics.noise_model['sigma']

            if sigma == 0:

                L_meas = criterion(
                    Mb * Ry,
                    y
                )

            else:

                step_idx = random.randint(0, 15)

                L_meas = noise2self_measurement_loss(
                    y,
                    R_net,
                    Mb,
                    criterion,
                    step_idx,
                    device
                )

            # ---------------------------------
            # Nullspace target
            # ---------------------------------

            N_theta, r_mask = compute_nullspace_target(
                y,
                f_best,
                G,
                Mb,
                transform,
                device
            )

            L_null = criterion(
                r_mask * M1b * Ry,
                r_mask * N_theta
            )

            loss_total_R = (
                lambda_meas * L_meas
                + lambda_null * L_null
            )

            # ---------------------------------
            # Accumulate weighted losses
            # ---------------------------------

            # criterion verwendet reduction='mean'.
            # Daher mit Anzahl der Elemente gewichten,
            # damit nach strategy.reduce ein globales MSE entsteht.

            n = x.numel()

            loss_f_sum += loss_g * n
            loss_R_sum += loss_total_R * n

            n_elements += n

    # -----------------------------------------
    # Global über alle GPUs aggregieren
    # -----------------------------------------

    if dist.is_available() and dist.is_initialized():

        dist.all_reduce(
            loss_f_sum,
            op=dist.ReduceOp.SUM
        )

        dist.all_reduce(
            loss_R_sum,
            op=dist.ReduceOp.SUM
        )

        dist.all_reduce(
            n_elements,
            op=dist.ReduceOp.SUM
        )

    # -----------------------------------------
    # Global validation losses
    # -----------------------------------------

    val_f = loss_f_sum / n_elements
    val_R = loss_R_sum / n_elements

    f_net.train()
    R_net.train()

    return val_f.item(), val_R.item()



def compute_nullspace_target(
    y,
    f_net,
    G,
    mask_b,
    transform,
    device
):
    """
    Computes N_theta(y)
    """
    b = mask_b.to(device)
    M1b = 1.0 - b

    num = torch.zeros_like(y)
    denom = torch.zeros_like(y) + mask_b

    if transform is apply_translation:
        k = 8
        import random as _rnd
        G_sample = _rnd.sample(G, k)
    elif transform is apply_vflip:
        G_sample = [(0, (0, 0))]
    elif transform is apply_d4:
        G_sample = G

    for _, shift in G_sample:
        Tg_b = transform(b, (shift[0], shift[1]))

        inp = Tg_b * y

        inp_mask = Tg_b.unsqueeze(0).unsqueeze(0)
        inp_mask = inp_mask.expand(y.size(0), -1, -1, -1)

        f_out = f_net(inp, inp_mask)

        num += Tg_b * f_out
        denom += Tg_b

    r_mask = (denom > 0).to(denom.dtype)

    N_theta = M1b * (num / denom)
    N_theta = torch.nan_to_num(N_theta, nan=0.0)
    return N_theta, r_mask


def structured_mask(x, step, k=2):
    """
    x: (B, C, H, W)
    step: training step (int) to cycle offsets
    k: grid size
    """
    _, _, H, W = x.shape
    device = x.device

    oh = step % k
    ow = (step // k) % k

    rows = torch.arange(H, device=device)[:, None]
    cols = torch.arange(W, device=device)[None, :]

    mask = ((rows + oh) % k == 0) & ((cols + ow) % k == 0)
    return mask.float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)


def noise2self_measurement_loss(
    y_tilde,
    R_net,
    mask_b,
    criterion,
    step,
    device
):
    y_tilde = y_tilde.to(device)
    b = mask_b.to(device)

    # Randomly sample one block J
    J_mask = structured_mask(y_tilde, step)

    # Ensure input is independend of loss evaluation 
    y_J = interpolate_mask(y_tilde, J_mask, (1 - J_mask), b)
    # Forward pass
    R_out = R_net(y_J)

    # Measurement comparison only on J
    loss = criterion(J_mask * b * R_out, J_mask * b * y_tilde)

    return loss


def interpolate_mask(tensor, mask, mask_inv, b):
    device = tensor.device

    mask = mask.to(device)
    mask_inv = mask_inv.to(device)
    b = b.to(device)

    # ensure 4D: (B, C, H, W)
    if b.dim() == 2:
        b = b.unsqueeze(0).unsqueeze(0)
    elif b.dim() == 3:
        b = b.unsqueeze(1)

    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)

    if mask_inv.dim() == 2:
        mask_inv = mask_inv.unsqueeze(0).unsqueeze(0)
    elif mask_inv.dim() == 3:
        mask_inv = mask_inv.unsqueeze(1)

    # smoothing kernel
    kernel = np.array([[0.5, 1.0, 0.5],
                       [1.0, 0.0, 1.0],
                       [0.5, 1.0, 0.5]])
    kernel = kernel[np.newaxis, np.newaxis, :, :]
    kernel = torch.Tensor(kernel).to(device)
    kernel = kernel / kernel.sum()

    C = tensor.shape[1]
    kernel = kernel.repeat(C, 1, 1, 1)

    # broadcast b to channels
    if b.shape[1] == 1 and C > 1:
        b = b.expand(-1, C, -1, -1)

    num = F.conv2d(tensor * b, kernel, stride=1, padding=1, groups=C)
    denom = F.conv2d(b, kernel, stride=1, padding=1, groups=C)

    filtered_tensor = num / (denom + 1e-8)

    return filtered_tensor * b * mask + tensor * mask_inv