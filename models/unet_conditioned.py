# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 11:38:15 2026

@author: benja
"""

import torch
import torch.nn as nn


class CondUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, residual=True, circular_padding=True, cat=True):
        super(CondUNet, self).__init__()

        self.name = "conditional_unet"
        self.residual = residual
        self.cat = cat

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bild + Maske
        self.Conv1 = conv_block(ch_in=in_channels + 1, ch_out=64, circular_padding=circular_padding)
        self.Conv2 = conv_block(ch_in=64, ch_out=128)
        self.Conv3 = conv_block(ch_in=128, ch_out=256)
        self.Conv4 = conv_block(ch_in=256, ch_out=512)
        self.Conv5 = conv_block(ch_in=512, ch_out=1024)

        self.Up5 = up_conv(ch_in=1024, ch_out=512)
        self.Up_conv5 = conv_block(ch_in=1024, ch_out=512)

        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Up_conv4 = conv_block(ch_in=512, ch_out=256)

        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Up_conv3 = conv_block(ch_in=256, ch_out=128)

        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Up_conv2 = conv_block(ch_in=128, ch_out=64)

        self.Conv_1x1 = nn.Conv2d(in_channels=64, out_channels=out_channels, kernel_size=1)


    def forward(self, x, mask):
        return self.forward_compact4(x, mask)


    def forward_compact4(self, x, mask):

        original = x

        # Bild + Maske
        x = torch.cat((x, mask), dim=1)

        # Encoder
        x1 = self.Conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)


        d5 = self.Up5(x5)
        if self.cat:
            d5 = self.Up_conv5(torch.cat((x4,d5),dim=1))

        d4 = self.Up4(d5)
        if self.cat:
            d4 = self.Up_conv4(torch.cat((x3,d4),dim=1))

        d3 = self.Up3(d4)
        if self.cat:
            d3 = self.Up_conv3(torch.cat((x2,d3),dim=1))

        d2 = self.Up2(d3)
        if self.cat:
            d2 = self.Up_conv2(torch.cat((x1,d2),dim=1))

        out = self.Conv_1x1(d2)

        if self.residual:
            out = out + original

        return out



class conv_block(nn.Module):
    def __init__(self, ch_in, ch_out, circular_padding=True):
        super(conv_block, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                ch_in,
                ch_out,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True,
                padding_mode='circular' if circular_padding else 'zeros'
            ),
            nn.GroupNorm(8, ch_out),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                ch_out,
                ch_out,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True
            ),
            nn.GroupNorm(8, ch_out),
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        return self.conv(x)



class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()

        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(
                ch_in,
                ch_out,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True
            ),
            nn.GroupNorm(8, ch_out),
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        return self.up(x)
