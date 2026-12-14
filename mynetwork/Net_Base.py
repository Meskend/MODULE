import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class DepthConvBlock(nn.Module):
    def __init__(self, channels, num_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GroupNorm(num_groups=num_groups, num_channels=channels),
            nn.GELU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, groups=channels),
            nn.GroupNorm(num_groups=num_groups, num_channels=channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
            nn.Unflatten(1, (channels, 1, 1)),
        )
        self.conv = DepthConvBlock(channels)

    def forward(self, x):
        return self.conv(x * self.se(x))


class DenseBlockWithSE(nn.Module):
    def __init__(self, in_channels, growth_rate=16, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        self.se_blocks = nn.ModuleList()
        channels = in_channels

        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(channels, 32, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(32, growth_rate, kernel_size=3, padding=1),
                )
            )
            self.se_blocks.append(SEBlock(growth_rate))
            channels += growth_rate

    def forward(self, x):
        features = [x]
        for layer, se_block in zip(self.layers, self.se_blocks):
            features.append(se_block(layer(torch.cat(features, dim=1))))
        return torch.cat(features, dim=1)


class FusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(4, 32, kernel_size=1)
        self.blocks = DenseBlockWithSE(in_channels=32, growth_rate=16, num_layers=4)
        self.out = nn.Sequential(
            SEBlock(32 + 16 * 4),
            nn.Conv2d(32 + 16 * 4, 64, kernel_size=1),
            SEBlock(64),
            nn.Conv2d(64, 32, kernel_size=1),
            SEBlock(32),
            nn.Conv2d(32, 3, kernel_size=1),
        )
        self.linear = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(self, zi, zv, xf_last):
        features = self.blocks(self.embed(torch.cat([zi, zv], dim=1)))
        return self.out(features) + self.linear(xf_last)


def to_3d(x):
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x, height, width):
    return rearrange(x, "b (h w) c -> b c h w", h=height, w=width)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = torch.Size(normalized_shape)
        if len(self.normalized_shape) != 1:
            raise ValueError("normalized_shape must contain one dimension")
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x):
        variance = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(variance + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = torch.Size(normalized_shape)
        if len(self.normalized_shape) != 1:
            raise ValueError("normalized_shape must contain one dimension")
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        variance = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(variance + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, layer_norm_type):
        super().__init__()
        if layer_norm_type == "BiasFree":
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        height, width = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), height, width)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3,
            dim * 3,
            kernel_size=3,
            padding=1,
            groups=dim * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        batch, channels, height, width = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attention = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        output = attention @ v
        output = rearrange(
            output,
            "b head c (h w) -> b (head c) h w",
            head=self.num_heads,
            h=height,
            w=width,
        )
        return self.project_out(output)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, layer_norm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, layer_norm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class MyTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=3, ffn_expansion_factor=2.66):
        super().__init__()
        self.block = TransformerBlock(
            dim,
            num_heads,
            ffn_expansion_factor,
            bias=False,
            layer_norm_type="WithBias",
        )

    def forward(self, x):
        return self.block(x)
