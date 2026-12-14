import torch.nn as nn

from mynetwork.Net_Base import FusionModel, MyTransformerBlock, SEBlock
from mynetwork.Net_NAF import NAFUNetWithPrompt


class Di(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = NAFUNetWithPrompt(
            in_channels=1,
            out_channels=1,
            embed_channels=48,
            depth=3,
            prompt_len=[2, 2, 2],
            prompt_size=[64, 48, 48],
            num_encoder_blocks=[2, 3],
            num_bottleneck_blocks=3,
            num_decoder_blocks=[2, 3],
        )

    def forward(self, yi):
        return self.net(yi)


class Dv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = NAFUNetWithPrompt(
            in_channels=3,
            out_channels=3,
            embed_channels=48,
            depth=3,
            prompt_len=[3, 3, 3],
            prompt_size=[64, 48, 48],
            num_encoder_blocks=[3, 3],
            num_bottleneck_blocks=3,
            num_decoder_blocks=[3, 3],
        )

    def forward(self, yv):
        return self.net(yv)


class ResidualSequential(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            identity = x
            output = layer(x)
            x = output + identity if output.shape == identity.shape else output
        return x


class Gi(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_conv = nn.Conv2d(3, 48, kernel_size=1)
        self.mid_block = ResidualSequential(
            SEBlock(48),
            MyTransformerBlock(48),
            MyTransformerBlock(48),
            SEBlock(48),
        )
        self.out_conv = nn.Conv2d(48, 1, kernel_size=1)
        self.global_skip = nn.Conv2d(3, 1, kernel_size=1)

    def forward(self, xf):
        identity = self.global_skip(xf)
        output = self.out_conv(self.mid_block(self.in_conv(xf)))
        return output + identity


class Gv(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_conv = nn.Conv2d(3, 48, kernel_size=1)
        self.mid_block = ResidualSequential(
            SEBlock(48),
            MyTransformerBlock(48),
            MyTransformerBlock(48),
            MyTransformerBlock(48),
            SEBlock(48),
        )
        self.out_conv = nn.Conv2d(48, 3, kernel_size=1)
        self.global_skip = nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, xf):
        identity = self.global_skip(xf)
        output = self.out_conv(self.mid_block(self.in_conv(xf)))
        return output + identity


class Ni(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 1, kernel_size=1),
        )

    def forward(self, ui):
        return self.block(ui)


class Nv(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 3, kernel_size=1),
        )

    def forward(self, uv):
        return self.block(uv)


class Init_Zi(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 1, kernel_size=1),
        )

    def forward(self, uv):
        return self.block(uv)


class Init_Zv(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=1),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            SEBlock(48),
            nn.Conv2d(48, 3, kernel_size=1),
        )

    def forward(self, uv):
        return self.block(uv)


class Fuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = FusionModel()

    def forward(self, zi, zv, xf_last):
        return self.net(zi, zv, xf_last)
