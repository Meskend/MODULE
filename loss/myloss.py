import torch
import torch.nn as nn
import torch.nn.functional as F

from loss.metric import SSIM


class intensity_loss(nn.Module):
    def forward(self, image_fused, image_infrared, image_visible):
        gray_visible = torch.mean(image_visible, dim=1, keepdim=True)
        gray_infrared = torch.mean(image_infrared, dim=1, keepdim=True)
        mask = (gray_infrared > gray_visible).float()
        fused_image = mask * image_infrared + (1 - mask) * image_visible
        return F.l1_loss(fused_image, image_fused)


class grad_loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel_x = nn.Parameter(
            torch.FloatTensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3),
            requires_grad=False,
        ).cuda()
        self.sobel_y = nn.Parameter(
            torch.FloatTensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3),
            requires_grad=False,
        ).cuda()
        self.padding = (1, 1, 1, 1)

    def forward(self, image_fused, image_infrared, image_visible):
        gray_visible = self.tensor_RGB2GRAY(image_visible)
        gray_infrared = self.tensor_RGB2GRAY(image_infrared)
        gray_fused = self.tensor_RGB2GRAY(image_fused)
        d1 = self.gradient(gray_visible)
        d2 = self.gradient(gray_infrared)
        df = self.gradient(gray_fused)
        return F.l1_loss(torch.max(d1, d2), df)

    def gradient(self, image):
        image = F.pad(image, self.padding, mode="replicate")
        gradient_x = F.conv2d(image, self.sobel_x, padding=0)
        gradient_y = F.conv2d(image, self.sobel_y, padding=0)
        return torch.abs(gradient_x) + torch.abs(gradient_y)

    def tensor_RGB2GRAY(self, image):
        _, channels, _, _ = image.size()
        if channels == 1:
            return image
        gray = (
            0.299 * image[:, 0, :, :]
            + 0.587 * image[:, 1, :, :]
            + 0.114 * image[:, 2, :, :]
        )
        return gray.unsqueeze(dim=1)


class color_loss(nn.Module):
    def forward(self, image_fused, image_visible):
        ycbcr_visible = self.rgb_to_ycbcr(image_visible)
        ycbcr_fused = self.rgb_to_ycbcr(image_fused)
        loss_cb = F.l1_loss(ycbcr_visible[:, 1, :, :], ycbcr_fused[:, 1, :, :])
        loss_cr = F.l1_loss(ycbcr_visible[:, 2, :, :], ycbcr_fused[:, 2, :, :])
        return loss_cb + loss_cr

    def rgb_to_ycbcr(self, image):
        red = image[:, 0, :, :]
        green = image[:, 1, :, :]
        blue = image[:, 2, :, :]
        y = 0.299 * red + 0.587 * green + 0.114 * blue
        cb = -0.168736 * red - 0.331264 * green + 0.5 * blue
        cr = 0.5 * red - 0.418688 * green - 0.081312 * blue
        return torch.stack((y, cb, cr), dim=1)


class SSIM_loss(nn.Module):
    def forward(self, x, y):
        return 1 - SSIM()(x, y, average=True)
