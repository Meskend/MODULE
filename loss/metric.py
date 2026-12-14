from math import exp

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIM(nn.Module):
    def __init__(self):
        super().__init__()
        self.window_size = 11

    def create_window(self, window_size, channel):
        window_1d = self.gaussian(window_size, 1.5).unsqueeze(1)
        window_2d = window_1d.mm(window_1d.t()).float().unsqueeze(0).unsqueeze(0)
        return window_2d.expand(channel, 1, window_size, window_size).contiguous()

    def gaussian(self, window_size, sigma):
        values = torch.tensor(
            [
                exp(-((index - window_size // 2) ** 2) / float(2 * sigma**2))
                for index in range(window_size)
            ]
        )
        return values / values.sum()

    def _ssim(self, im1, im2, window, window_size, channel, average):
        mu1 = F.conv2d(im1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(im2, window, padding=window_size // 2, groups=channel)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = (
            F.conv2d(im1 * im1, window, padding=window_size // 2, groups=channel)
            - mu1_sq
        )
        sigma2_sq = (
            F.conv2d(im2 * im2, window, padding=window_size // 2, groups=channel)
            - mu2_sq
        )
        sigma12 = (
            F.conv2d(im1 * im2, window, padding=window_size // 2, groups=channel)
            - mu1_mu2
        )
        c1 = 0.01**2
        c2 = 0.03**2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        )
        return ssim_map.mean() if average else ssim_map

    def forward(self, im1, im2, average=True):
        channel = im1.size(1)
        window = self.create_window(self.window_size, channel)
        if im1.is_cuda:
            window = window.cuda(im1.get_device())
        return self._ssim(
            im1, im2, window.type_as(im1), self.window_size, channel, average
        )
