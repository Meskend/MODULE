
import torch
import torch.nn as nn
import torch.nn.functional as F
# from basicsr.models.archs.arch_util import LayerNorm2d
# from basicsr.models.archs.local_arch import Local_Base
class LayerNorm2d(nn.Module):
    """
    2D Layer Normalization
    在通道维度上进行归一化，保持 (B, C, H, W) 的维度不变
    """
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.channels = channels
        self.eps = eps
        
        # 可学习的缩放参数（gamma）和偏移参数（beta）
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
    
    def forward(self, x):
        # 在通道维度上计算均值和方差
        mean = x.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        var = x.var(dim=1, keepdim=True)    # [B, 1, H, W]
        
        # 归一化
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # 缩放和偏移
        x_norm = self.weight * x_norm + self.bias
        
        return x_norm
        
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma

class PromptGenBlock(nn.Module):
    def __init__(self,prompt_dim=64, prompt_len=5, prompt_size = 96, lin_dim = 96):
        super(PromptGenBlock,self).__init__()
        self.prompt_param = nn.Parameter(torch.rand(1,prompt_len,prompt_dim,prompt_size,prompt_size))
        self.linear_layer = nn.Linear(lin_dim,prompt_len)
        self.conv3x3 = nn.Conv2d(prompt_dim,prompt_dim,kernel_size=3,stride=1,padding=1,bias=False)

    def forward(self,x):
        B,C,H,W = x.shape
        emb = x.mean(dim=(-2,-1))
        prompt_weights = F.softmax(self.linear_layer(emb),dim=1)
        prompt = prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.prompt_param.unsqueeze(0).repeat(B,1,1,1,1,1).squeeze(1)
        prompt = torch.sum(prompt,dim=1)
        prompt = F.interpolate(prompt,(H,W),mode="bilinear")
        prompt = self.conv3x3(prompt)

        return prompt

class NAFBlockWithPrompt(nn.Module):
    """
    带prompt的NAFBlock
    参考SEBlockWithPrompt的设计思路，但用NAFBlock替换SEBlock
    """
    def __init__(self, chs, p_len, p_size, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        
        # 生成prompt
        self.prompt = PromptGenBlock(
            prompt_dim=chs, 
            prompt_len=p_len, 
            prompt_size=p_size, 
            lin_dim=chs
        )
        
        # 用于处理拼接后特征的NAFBlock
        # 输入通道是 chs*2 (x + prompt)
        self.naf_block = NAFBlock(
            c=chs * 2,  # 因为要处理拼接后的特征
            DW_Expand=DW_Expand,
            FFN_Expand=FFN_Expand,
            drop_out_rate=drop_out_rate
        )
        
        # 降维卷积，将通道数从 chs*2 降到 chs
        self.reduction = nn.Conv2d(chs * 2, chs, kernel_size=1)

    def forward(self, x):
        # 生成prompt
        p = self.prompt(x)
        
        # 将prompt与输入特征拼接
        y = torch.cat([x, p], dim=1)  # [B, chs*2, H, W]
        
        # 通过NAFBlock处理拼接后的特征
        y = self.naf_block(y)
        
        # 降维回原始通道数
        y = self.reduction(y)
        
        return y

class UpBlock(nn.Module):
    def __init__(self, chs, p_len, p_size):
        super().__init__()
        self.reduction = nn.Conv2d(chs, chs//2, kernel_size=1)
        self.block = NAFBlockWithPrompt(chs//2, p_len, p_size)
    
    def forward(self, x, skip):
        x = torch.cat([x, skip], dim=1)
        return self.block(self.reduction(x))

class DownSample(nn.Module):
    def __init__(self, chs):
        super().__init__()
        self.down = nn.PixelUnshuffle(downscale_factor=2)
        self.conv = nn.Conv2d(chs*4, chs*2, kernel_size=1)

    def forward(self, x):
        x = self.down(x)
        return self.conv(x)

class UpSample(nn.Module):
    def __init__(self, chs):
        super().__init__()
        self.conv = nn.Conv2d(chs, chs*2, kernel_size=1)
        self.up = nn.PixelShuffle(upscale_factor=2)

    def forward(self, x):
        x = self.conv(x)
        return self.up(x)

class NAFUNetWithPrompt(nn.Module):
    """
    基于NAFNet的U-Net，带有Prompt机制
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_channels: int,
        depth: int,  # 总的 stage 数量
        prompt_len: list,           # 长度 = depth (瓶颈 + 解码器)
        prompt_size: list,          # 同上
        num_encoder_blocks: list,   # 每个编码器 stage 的 block 数量
        num_bottleneck_blocks: int, # 瓶颈层数量
        num_decoder_blocks: list,   # 每个解码器 stage 的 block 数量
        DW_Expand: int = 2,
        FFN_Expand: int = 2,
        drop_out_rate: float = 0.0
    ):
        super().__init__()

        if depth < 2:
            raise ValueError("Depth must be at least 2.")
        
        # 参数校验
        assert len(num_encoder_blocks) == depth - 1, f"num_encoder_blocks长度错误: {len(num_encoder_blocks)} != {depth - 1}"
        assert len(num_decoder_blocks) == depth - 1, f"num_decoder_blocks长度错误: {len(num_decoder_blocks)} != {depth - 1}"
        
        total_prompt_stages = 1 + (depth - 1)  # bottleneck + 解码器
        assert len(prompt_len) == total_prompt_stages, f"prompt_len长度错误: {len(prompt_len)} != {total_prompt_stages}"
        assert len(prompt_size) == total_prompt_stages, f"prompt_size长度错误: {len(prompt_size)} != {total_prompt_stages}"

        self.embed_chs = embed_channels
        self.depth = depth
        self.channel_num = [self.embed_chs * (2 ** i) for i in range(depth)]

        # 输入输出层
        self.embed = nn.Conv2d(in_channels, embed_channels, kernel_size=3, padding=1)
        self.out = nn.Conv2d(embed_channels, out_channels, kernel_size=1)

        # 编码器 (Down path) - 无prompt
        self.encoder_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        for stage in range(depth - 1):
            ch = self.channel_num[stage]
            blocks = nn.ModuleList()
            for _ in range(num_encoder_blocks[stage]):
                blocks.append(NAFBlock(ch, DW_Expand, FFN_Expand, drop_out_rate))
            self.encoder_blocks.append(blocks)
            self.down_samples.append(DownSample(ch))

        # 瓶颈层
        self.bottle_neck = nn.ModuleList()
        ch_bottle = self.channel_num[-1]
        prompt_idx = 0  # 第一个prompt用于瓶颈层
        
        # 瓶颈层的前几个块无prompt，最后一个块带prompt
        for b in range(num_bottleneck_blocks):
            if b == num_bottleneck_blocks - 1:
                self.bottle_neck.append(
                    NAFBlockWithPrompt(ch_bottle, prompt_len[prompt_idx], 
                                      prompt_size[prompt_idx], DW_Expand, FFN_Expand, drop_out_rate)
                )
            else:
                self.bottle_neck.append(NAFBlock(ch_bottle, DW_Expand, FFN_Expand, drop_out_rate))
        prompt_idx += 1  # 移动到解码器的prompt

        # 解码器 (Up path) - 每个块都带prompt
        self.up_samples = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        for stage in range(depth - 1):
            up_ch_in = self.channel_num[-(stage + 1)]
            up_ch_out = self.channel_num[-(stage + 2)]
            self.up_samples.append(UpSample(up_ch_in))
            
            # 每个解码器stage的blocks
            blocks = nn.ModuleList()
            for _ in range(num_decoder_blocks[stage]):
                # 注意：UpBlock接收的通道数是skip和上采样特征拼接后的通道数
                blocks.append(UpBlock(2 * up_ch_out, prompt_len[prompt_idx], prompt_size[prompt_idx]))
            self.decoder_blocks.append(blocks)
            prompt_idx += 1

    def forward(self, x):
        # 输入嵌入
        x = self.embed(x)

        skip_connections = []
        
        # 编码器
        for stage in range(self.depth - 1):
            for block in self.encoder_blocks[stage]:
                x = block(x)
            skip_connections.append(x)
            x = self.down_samples[stage](x)

        # 瓶颈层
        for block in self.bottle_neck:
            x = block(x)

        # 解码器
        for stage in range(self.depth - 1):
            x = self.up_samples[stage](x)
            skip = skip_connections[self.depth - 2 - stage]
            
            # 确保尺寸匹配
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            # 应用解码器blocks
            for block in self.decoder_blocks[stage]:
                x = block(x, skip)

        return self.out(x)



