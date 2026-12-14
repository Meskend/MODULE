import torch
import torch.nn as nn
import torch.nn.functional as F

class Ui(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, diyi, zi, gixf, gammai, betai):

        epsilon=1e-8

        gammai_pos = F.softplus(gammai) + epsilon
        betai_pos = F.softplus(betai) + epsilon

        return (diyi + gammai_pos*zi + betai_pos*gixf) / (1 + betai_pos + gammai_pos)

# class Ui(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, diyi, zi, gixf, gammai, betai):

#         epsilon=1e-8

#         gammai_pos = F.softplus(gammai) + epsilon
#         betai_pos = F.softplus(betai) + epsilon

#         return (diyi + gammai_pos*zi) / (1 + gammai_pos)

class Uv(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, dvyv, zv, gvxf, gammav, betav):
        epsilon=1e-8
        gammav_pos = F.softplus(gammav)+ epsilon
        betav_pos = F.softplus(betav)+ epsilon

        return (dvyv + gammav_pos*zv + betav_pos*gvxf) / (1 + betav_pos + gammav_pos)

# class Uv(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, dvyv, zv, gvxf, gammav, betav):
#         epsilon=1e-8
#         gammav_pos = F.softplus(gammav)+ epsilon
#         betav_pos = F.softplus(betav)+ epsilon

#         return (dvyv + gammav_pos*zv) / (1 + gammav_pos)