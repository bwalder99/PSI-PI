# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 12:42:27 2026

@author: benja
"""

import torch

def apply_translation(x, shift):
    """
    x: (B,C,H,W)
    shift: (dy, dx)
    """
    dy, dx = shift
    return torch.roll(x, shifts=(dy, dx), dims=(-2, -1))


def apply_vflip(x, dummie):
    """
    Flip image along the vertical axis (mirror left ↔ right).

    x: (B, C, H, W)
    """
    return torch.flip(x, dims=(-1,))

def apply_hflip(x, dummy):
    """
    Flip image along the horizontal axis (mirror top ↔ bottom).

    x: (B, C, H, W)
    """
    return torch.flip(x, dims=(-2,))

def apply_rot90(x, dummy=None):
    """
    Rotate image by 90 degrees counter-clockwise.

    x: (B, C, H, W)
    """
    return torch.rot90(x, k=1, dims=(-2, -1))


def apply_d4(x, dummy):
    """
    Apply one of the 8 D4 symmetries.

    x: Tensor (B, C, H, W)
    idx:
        0: rotate 90°
        1: rotate 180°
        2: rotate 270°
        3: vertical flip
        4: horizontal flip
        5: main diagonal flip
        6: anti-diagonal flip
    """
    idx = dummy[0]
    
    if idx == 0:
        # r
        return apply_rot90(x, dummy)

    elif idx == 1:
        # r^2
        return apply_rot90(apply_rot90(x, dummy), dummy)

    elif idx == 2:
        # r^3
        return apply_rot90(
            apply_rot90(
                apply_rot90(x, dummy), dummy
            ), dummy
        )

    elif idx == 3:
        # vertical reflection
        return apply_vflip(x, dummy)

    elif idx == 4:
        # horizontal reflection
        return apply_hflip(x, dummy)

    elif idx == 5:
        # main diagonal reflection
        # d = r90 ∘ vertical_flip
        return apply_rot90(apply_vflip(x, dummy), dummy)

    elif idx == 6:
        # anti-diagonal reflection
        # a = r270 ∘ vertical_flip
        y = apply_vflip(x, dummy)
        y = apply_rot90(y, dummy)
        y = apply_rot90(y, dummy)
        y = apply_rot90(y, dummy)
        return y

    else:
        raise ValueError("idx must be in [0,7]")