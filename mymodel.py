import itertools
import os

import torch
import torch.nn as nn

from loss.myloss import color_loss, grad_loss, intensity_loss, SSIM_loss
from mynetwork.Math_Module import Ui, Uv
from mynetwork.Net_Module import Di, Dv, Fuse, Gi, Gv, Init_Zi, Init_Zv, Ni, Nv


def initialize_learnable_scalars(opts):
    """
    根据 opts.round 从标准正态分布 N(0, 1) 初始化可学习的标量参数.

    Args:
        opts: 一个包含 'round' 属性的对象，该属性指定了要初始化的标量参数个数。

    Returns:
        nn.ParameterList: 包含 'opts.round' 个可学习标量参数的列表。
                         每个标量参数都从 N(0, 1) 随机初始化。
    """
    learnable_scalars = nn.ParameterList()

    for _ in range(opts.round - 1):
        # 从标准正态分布 N(0, 1) 随机初始化一个标量
        initial_value = torch.randn(1) 
        scalar_param = nn.Parameter(initial_value)
        learnable_scalars.append(scalar_param)

    return learnable_scalars

class UnfoldingModel(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        # define model
        self.model_Di = Di()
        self.model_Dv = Dv()
        self.model_Gi = Gi()
        self.model_Gv = Gv()
        self.model_Ni = Ni()
        self.model_Nv = Nv()
        # self.model_sf = SF()
        self.model_F = Fuse()
        self.Init_Zi = Init_Zi()
        self.Init_Zv = Init_Zv()

        # self.apply(weights_init_orthogonal)
        # print("Success: All sub-networks initialized with Orthogonal weights.")

        self.Ui = Ui()
        self.Uv = Uv()

        self.gammas_i = initialize_learnable_scalars(opts)
        self.betas_i = initialize_learnable_scalars(opts)
        self.gammas_v = initialize_learnable_scalars(opts)
        self.betas_v = initialize_learnable_scalars(opts)

        print(len(self.gammas_i))

        self.training_params = itertools.chain(
            self.model_Di.parameters(), 
            self.model_Dv.parameters(),
            self.model_Gi.parameters(), 
            self.model_Gv.parameters(),            
            self.model_Ni.parameters(), 
            self.model_Nv.parameters(),
            # self.model_sf.parameters(),
            self.model_F.parameters(), 
            self.Init_Zi.parameters(),
            self.Init_Zv.parameters(),
            self.gammas_i, self.betas_i,self.gammas_v, self.betas_v,
        )

        self.optimizer_G = torch.optim.Adam(
            self.training_params,
            lr = self.opts.lr, 
            betas = (0.9, 0.999),
            weight_decay = 0,
        )
        self.scheduler = self.define_multistep_scheduler()

        # --- 新增：加载预训练模型 ---
        self.load_pretrained_model()

    def load_model_parameters(self, model_path):
        """
        只加载模型参数，其他一概不需要
        
        Args:
            model_path: 检查点文件路径
        """
        if not os.path.isfile(model_path):
            print(f"Warning: Checkpoint file does not exist: {model_path}")
            return False
        
        try:
            print(f"Loading model parameters from: {model_path}")
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 检查检查点格式
            if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
                print(f"Error: Invalid checkpoint format in {model_path}")
                return False
            
            # 获取检查点中的状态字典
            checkpoint_state_dict = checkpoint['state_dict']
            
            # 检查检查点格式：如果是按子模型组织的，需要展开
            if 'model_Di' in checkpoint_state_dict and isinstance(checkpoint_state_dict['model_Di'], dict):
                print("Checkpoint uses sub-model organization, expanding parameters...")
                # 展开子模型参数
                expanded_state_dict = {}
                for submodel_name, submodel_params in checkpoint_state_dict.items():
                    if isinstance(submodel_params, dict):
                        for param_name, param in submodel_params.items():
                            expanded_key = f"{submodel_name}.{param_name}"
                            expanded_state_dict[expanded_key] = param
                    else:
                        # 如果不是字典，直接保留
                        expanded_state_dict[submodel_name] = submodel_params
                
                state_dict = expanded_state_dict
            else:
                # 如果已经是展开的格式，直接使用
                state_dict = checkpoint_state_dict
            
            # 加载模型参数（允许部分不匹配）
            incompatible_keys = self.load_state_dict(state_dict, strict=False)
            
            # 打印加载结果
            if not incompatible_keys.missing_keys and not incompatible_keys.unexpected_keys:
                print("All model parameters loaded successfully.")
            else:
                print(f"Model loaded with some issues:")
                if incompatible_keys.missing_keys:
                    print(f"  Missing keys: {len(incompatible_keys.missing_keys)}")
                    # 只显示前几个缺失的键
                    for i, key in enumerate(incompatible_keys.missing_keys[:5]):
                        print(f"    {i+1}. {key}")
                if incompatible_keys.unexpected_keys:
                    print(f"  Unexpected keys: {len(incompatible_keys.unexpected_keys)}")
                    # 只显示前几个意外的键
                    for i, key in enumerate(incompatible_keys.unexpected_keys[:5]):
                        print(f"    {i+1}. {key}")
                
                # 统计成功加载的参数数量
                loaded_count = len(state_dict) - len(incompatible_keys.missing_keys) - len(incompatible_keys.unexpected_keys)
                print(f"Successfully loaded {loaded_count}/{len(state_dict)} parameters.")
            
            return True
            
        except Exception as e:
            print(f"Error loading model parameters from {model_path}: {e}")
            return False

    def load_pretrained_model(self):
        """
        加载预训练模型参数
        """
        pretrain_path = getattr(self.opts, 'pretrain_unfolding_model_path', None)
        if pretrain_path:
            success = self.load_model_parameters(pretrain_path)
            if not success:
                print("Failed to load pre-trained model parameters.")
        else:
            print("No pre-trained model path specified in opts.")

    def define_multistep_scheduler(self):
        """ milestones update step """
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer = self.optimizer_G,
            milestones = self.opts.milestones,
            gamma = 0.1,
        )
        return scheduler

    def init_paras(self, input_low_ir, input_low_vi):
        """
        初始化参数，在YCbCr空间进行融合
        
        Args:
            input_low_ir: 低质量红外图像 [B, 1, H, W]
            input_low_vi: 低质量可见光图像 [B, 3, H, W]
        
        Returns:
            xf: 初始化的融合图像 [B, 3, H, W]
            zi: 初始化的红外图像 [B, 1, H, W] 
            zv: 初始化的可见光图像 [B, 3, H, W]
        """
        # 1. zi 初始化为红外图像
        zi = input_low_ir.clone()
        
        # 2. zv 初始化为可见光图像
        zv = input_low_vi.clone()
        
        # 3. 在YCbCr空间进行融合初始化
        # RGB to YCbCr 转换
        R = input_low_vi[:, 0:1, :, :]
        G = input_low_vi[:, 1:2, :, :]
        B = input_low_vi[:, 2:3, :, :]
        
        # RGB to YCbCr
        Y_vi = 0.299 * R + 0.587 * G + 0.114 * B
        Cb_vi = -0.1687 * R - 0.3313 * G + 0.5 * B + 0.5
        Cr_vi = 0.5 * R - 0.4187 * G - 0.0813 * B + 0.5
        
        # 将红外图像作为亮度通道的最大值融合
        Y_fused = torch.max(input_low_ir, Y_vi)  # 取红外和可见光亮度的最大值
        
        # YCbCr to RGB 转换
        R_fused = Y_fused + 1.402 * (Cr_vi - 0.5)
        G_fused = Y_fused - 0.34414 * (Cb_vi - 0.5) - 0.71414 * (Cr_vi - 0.5)
        B_fused = Y_fused + 1.772 * (Cb_vi - 0.5)
        
        # 合并RGB通道并限制范围
        xf = torch.cat([R_fused, G_fused, B_fused], dim=1)
        xf = torch.clamp(xf, 0, 1)  # 确保在有效范围内
        
        return xf, zi, zv

    def forward(self, batch, mode="train"):
        # ===============  feed data ====================
        input_low_ir = batch["low_ir"]
        input_low_vi = batch["low_vi"]
        input_high_ir = batch["high_ir"]
        input_high_vi = batch["high_vi"]

        bi, ci, hi, wi = input_low_ir.shape
        bv, cv, hv, wv = input_low_vi.shape

        if torch.cuda.is_available():
            input_low_ir = input_low_ir.cuda()
            input_low_vi = input_low_vi.cuda()
            input_high_ir = input_high_ir.cuda()
            input_high_vi = input_high_vi.cuda()
        
        if mode == "eval":
            self.eval()
            [Ui_results, Uv_results, Zi_results, Zv_results, F_results] = [[], [], [], [], []]
            # 新增：初始化中间变量存储列表
            [Diyi_results, Dvyv_results, Gixf_results, Gvxf_results] = [[], [], [], []]
            with torch.no_grad():       
                for t in range(self.opts.round):
                    w_gi = (self.opts.gammai + self.opts.gamma_offset * t)
                    w_bi = (self.opts.betai + self.opts.beta_offset * t)
                    w_gv = (self.opts.gammav + self.opts.gamma_offset * t)
                    w_bv = (self.opts.betav + self.opts.beta_offset * t)
                    if t == 0:  # init xf, zi, zv
                        [xf, zi, zv] = self.init_paras(input_low_ir, input_low_vi)
                        ui = torch.zeros_like(input_low_ir)  # 初始化ui
                        uv = torch.zeros_like(input_low_vi)  # 初始化uv
                        # zi = self.Init_Zi(input_low_ir)
                        # zv = self.Init_Zv(input_low_vi)

                        # xf = self.model_F(zi,zv,xf)
                        Ui_results.append(ui)           
                        Uv_results.append(uv)           
                    else:  # update P, Q
                        diyi = self.model_Di(input_low_ir)
                        dvyv = self.model_Dv(input_low_vi)
                        gixf = self.model_Gi(xf)
                        gvxf = self.model_Gv(xf)  # 修复：使用Gv而不是Gi
                        ui = self.Ui(diyi, zi, gixf, self.gammas_i[t - 1], self.betas_i[t - 1])
                        uv = self.Uv(dvyv, zv, gvxf, self.gammas_v[t - 1], self.betas_v[t - 1])
                        zi = self.model_Ni(ui)
                        zv = self.model_Nv(uv)
                        xf = self.model_F(zi, zv, xf)

                        Diyi_results.append(diyi)
                        Dvyv_results.append(dvyv)
                        Gixf_results.append(gixf)
                        Gvxf_results.append(gvxf)

                        Ui_results.append(ui)           
                        Uv_results.append(uv)           
                    # save internal results
                    Zi_results.append(zi)       
                    Zv_results.append(zv)      
                    F_results.append(xf)           

                self.train()
                # return {'results': [Ui_results, Uv_results, Zi_results, Zv_results, F_results]}
                return {'results': [Ui_results, Uv_results, Zi_results, Zv_results, F_results, 
                                    Diyi_results, Dvyv_results, Gixf_results, Gvxf_results]}
        else: 
            self.optimizer_G.zero_grad()
            return_imgs = {}
            [zi_loss, zv_loss] = [0., 0.]
            [w_p, w_q] = [0.5, 0.5]
            losses = {}
            
            total_loss = 0.0
            
            # 新增：累积每个 stage 的融合损失
            total_fusion_loss = 0.0
            
            # 记录每个 stage 的细粒度损失（可选）
            stage_losses = {
                'proj_consist_gi': [],
                'proj_consist_gv': [],
                'prox_align_ui': [],
                'prox_align_uv': [],
                'res_fidelity_zi': [],
                'res_fidelity_zv': [],
                'fusion_loss': [],          # 新增
            }

            for t in range(self.opts.round):
                w_gi = (self.opts.gammai + self.opts.gamma_offset * t)
                w_bi = (self.opts.betai + self.opts.beta_offset * t)
                w_gv = (self.opts.gammav + self.opts.gamma_offset * t)
                w_bv = (self.opts.betav + self.opts.beta_offset * t)
                
                if t == 0:  # init xf, zi, zv
                    [xf, zi, zv] = self.init_paras(input_low_ir, input_low_vi)
                    ui = torch.zeros_like(input_low_ir)
                    uv = torch.zeros_like(input_low_vi)
                else:
                    diyi = self.model_Di(input_low_ir)
                    dvyv = self.model_Dv(input_low_vi)
                    gixf = self.model_Gi(xf)
                    gvxf = self.model_Gv(xf)

                    # 投影一致性损失
                    proj_consist_gi = 1 * w_gi * nn.L1Loss()(gixf, zi)
                    proj_consist_gv = 1 * w_gv * nn.L1Loss()(gvxf, zv)
                    stage_losses['proj_consist_gi'].append(proj_consist_gi.item())
                    stage_losses['proj_consist_gv'].append(proj_consist_gv.item())

                    ui = self.Ui(diyi, zi, gixf, self.gammas_i[t-1], self.betas_i[t-1])
                    uv = self.Uv(dvyv, zv, gvxf, self.gammas_v[t-1], self.betas_v[t-1])
                    zi = self.model_Ni(ui)
                    zv = self.model_Nv(uv)
                    xf = self.model_F(zi, zv, xf)

                    # 近端对齐损失
                    prox_align_ui = nn.L1Loss()(ui, zi)
                    prox_align_uv = nn.L1Loss()(uv, zv)
                    stage_losses['prox_align_ui'].append(prox_align_ui.item())
                    stage_losses['prox_align_uv'].append(prox_align_uv.item())

                    zi_loss = zi_loss + prox_align_ui * 1 * w_gi + proj_consist_gi
                    zv_loss = zv_loss + prox_align_uv * 1 * w_gv + proj_consist_gv

                    # 恢复保真度损失
                    res_fidelity_zi = nn.L1Loss()(zi, input_high_ir)
                    res_fidelity_zv = nn.L1Loss()(zv, input_high_vi)
                    stage_losses['res_fidelity_zi'].append(res_fidelity_zi.item())
                    stage_losses['res_fidelity_zv'].append(res_fidelity_zv.item())

                    zi_loss = zi_loss + res_fidelity_zi * 2 * w_bi 
                    zv_loss = zv_loss + res_fidelity_zv * 2 * w_bv + 2*w_bv*color_loss()(zv, input_high_vi)

                    # ========== 新增：当前 stage 的融合损失 ==========
                    input_high_ir_3ch = input_high_ir.repeat(1, 3, 1, 1)
                    fusion_loss_stage = (
                        6 * intensity_loss()(xf, input_high_ir, input_high_vi) +
                        7 * grad_loss()(xf, input_high_ir, input_high_vi) +
                        12 * color_loss()(xf, input_high_vi) +
                        4 * SSIM_loss()(xf, input_high_ir_3ch) +
                        4 * SSIM_loss()(xf, input_high_vi)
                    )
                    total_fusion_loss += fusion_loss_stage * 0.2 * t
                    stage_losses['fusion_loss'].append(fusion_loss_stage.item())
                    # ================================================

            # 记录每个 stage 的独立损失到 losses 字典（用于日志）
            num_stages = len(stage_losses['proj_consist_gi'])
            for k in range(num_stages):
                losses[f'proj_consist_gi_stage{k+1}'] = stage_losses['proj_consist_gi'][k]
                losses[f'proj_consist_gv_stage{k+1}'] = stage_losses['proj_consist_gv'][k]
                losses[f'prox_align_ui_stage{k+1}'] = stage_losses['prox_align_ui'][k]
                losses[f'prox_align_uv_stage{k+1}'] = stage_losses['prox_align_uv'][k]
                losses[f'res_fidelity_zi_stage{k+1}'] = stage_losses['res_fidelity_zi'][k]
                losses[f'res_fidelity_zv_stage{k+1}'] = stage_losses['res_fidelity_zv'][k]
                losses[f'fusion_loss_stage{k+1}'] = stage_losses['fusion_loss'][k]   # 新增

            # 平均值
            if num_stages > 0:
                losses['proj_consist_gi_avg'] = sum(stage_losses['proj_consist_gi']) / num_stages
                losses['proj_consist_gv_avg'] = sum(stage_losses['proj_consist_gv']) / num_stages
                losses['prox_align_ui_avg'] = sum(stage_losses['prox_align_ui']) / num_stages
                losses['prox_align_uv_avg'] = sum(stage_losses['prox_align_uv']) / num_stages
                losses['res_fidelity_zi_avg'] = sum(stage_losses['res_fidelity_zi']) / num_stages
                losses['res_fidelity_zv_avg'] = sum(stage_losses['res_fidelity_zv']) / num_stages
                losses['fusion_loss_avg'] = sum(stage_losses['fusion_loss']) / num_stages   # 新增

            # 总损失 = 约束损失（累积的 zi_loss + zv_loss） + 累积的融合损失
            total_loss = 0.0
            if self.opts.round > 1:
                total_loss += zi_loss + zv_loss
            total_loss += total_fusion_loss   # 加入每个 stage 的融合损失

            # 可选：是否还需要最终的高质量图像损失？原代码中还有 ih_loss, vh_loss，它们也是基于最终 zi,zv 计算的。
            # 如果希望保留最终恢复损失，可以继续添加，但注意不要重复计算融合损失。
            # 这里保留原逻辑（基于最后一次迭代的 zi,zv 计算恢复损失）
            losses["ih_loss"] = 4*nn.L1Loss()(zi, input_high_ir) + 4*SSIM_loss()(zi, input_high_ir)
            losses["vh_loss"] = 5*nn.L1Loss()(zv, input_high_vi) + 5*SSIM_loss()(zv, input_high_vi) + 12 * color_loss()(zv, input_high_vi)
            total_loss += (losses["ih_loss"] + losses["vh_loss"])

            losses["zi_loss"] = zi_loss
            losses["zv_loss"] = zv_loss
            losses["total_loss"] = total_loss

            # 反向传播与优化
            total_loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.training_params, max_norm=1.0)
            self.optimizer_G.step()
            self.scheduler.step()
            
            current_lr = self.optimizer_G.param_groups[0]['lr']
            
            # 返回图像
            return_imgs["input_low_ir"] = input_low_ir
            return_imgs["input_low_vi"] = input_low_vi
            return_imgs["pred_high_ir"] = zi
            return_imgs["pred_high_vi"] = zv
            return_imgs["pred_fusion"] = xf
            return_imgs["input_high_ir"] = input_high_ir
            return_imgs["input_high_vi"] = input_high_vi
            
            return return_imgs, losses, current_lr
        # else: 
        #     self.optimizer_G.zero_grad()
        #     return_imgs = {}
        #     [zi_loss, zv_loss] = [0., 0.]
        #     [w_p, w_q] = [0.5, 0.5]
        #     losses = {}
            
        #     # 只在t >= 1时计算loss，所以初始化为0
        #     total_loss = 0.0
            
class UnfoldingModel_Test(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        
        # 定义模型组件
        self.model_Di = Di()
        self.model_Dv = Dv()
        self.model_Gi = Gi()
        self.model_Gv = Gv()
        self.model_Ni = Ni()
        self.model_Nv = Nv()
        self.model_F = Fuse()
        self.Init_Zi = Init_Zi()
        self.Init_Zv = Init_Zv()

        # self.apply(weights_init_orthogonal)
        # print("Success: All sub-networks initialized with Orthogonal weights.")

        self.Ui = Ui()
        self.Uv = Uv()

        # 初始化可学习参数
        self.gammas_i = initialize_learnable_scalars(opts)
        self.betas_i = initialize_learnable_scalars(opts)
        self.gammas_v = initialize_learnable_scalars(opts)
        self.betas_v = initialize_learnable_scalars(opts)

        print(f"Initialized UnfoldingModel_Test with {len(self.gammas_i)} learnable scalars")

    def load_model_parameters(self, model_path):
        """
        加载训练好的模型参数
        """
        if not os.path.isfile(model_path):
            print(f"Error: Model file does not exist: {model_path}")
            return False
        
        try:
            print(f"Loading model parameters from: {model_path}")
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 检查检查点格式
            if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
                print(f"Error: Invalid checkpoint format in {model_path}")
                return False
            
            # 获取检查点中的状态字典
            checkpoint_state_dict = checkpoint['state_dict']
            
            # 展开子模型参数
            expanded_state_dict = {}
            for submodel_name, submodel_params in checkpoint_state_dict.items():
                if isinstance(submodel_params, dict):
                    for param_name, param in submodel_params.items():
                        expanded_key = f"{submodel_name}.{param_name}"
                        expanded_state_dict[expanded_key] = param
                else:
                    expanded_state_dict[submodel_name] = submodel_params
            
            # 加载模型参数（允许部分不匹配）
            incompatible_keys = self.load_state_dict(expanded_state_dict, strict=False)
            
            # 打印加载结果
            if not incompatible_keys.missing_keys and not incompatible_keys.unexpected_keys:
                print("All model parameters loaded successfully.")
            else:
                print(f"Model loaded with some issues:")
                if incompatible_keys.missing_keys:
                    print(f"  Missing keys: {len(incompatible_keys.missing_keys)}")
                    for i, key in enumerate(incompatible_keys.missing_keys[:5]):
                        print(f"    {i+1}. {key}")
                if incompatible_keys.unexpected_keys:
                    print(f"  Unexpected keys: {len(incompatible_keys.unexpected_keys)}")
                    for i, key in enumerate(incompatible_keys.unexpected_keys[:5]):
                        print(f"    {i+1}. {key}")
                
                loaded_count = len(expanded_state_dict) - len(incompatible_keys.missing_keys) - len(incompatible_keys.unexpected_keys)
                print(f"Successfully loaded {loaded_count}/{len(expanded_state_dict)} parameters.")
            
            return True
            
        except Exception as e:
            print(f"Error loading model parameters from {model_path}: {e}")
            return False

    def init_paras(self, input_low_ir, input_low_vi):
        """
        初始化参数，在YCbCr空间进行融合
        """
        # 1. zi 初始化为红外图像
        zi = input_low_ir.clone()
        
        # 2. zv 初始化为可见光图像
        zv = input_low_vi.clone()
        
        # 3. 在YCbCr空间进行融合初始化
        # RGB to YCbCr 转换
        R = input_low_vi[:, 0:1, :, :]
        G = input_low_vi[:, 1:2, :, :]
        B = input_low_vi[:, 2:3, :, :]
        
        # RGB to YCbCr
        Y_vi = 0.299 * R + 0.587 * G + 0.114 * B
        Cb_vi = -0.1687 * R - 0.3313 * G + 0.5 * B + 0.5
        Cr_vi = 0.5 * R - 0.4187 * G - 0.0813 * B + 0.5
        
        # 将红外图像作为亮度通道的最大值融合
        Y_fused = torch.max(input_low_ir, Y_vi)
        
        # YCbCr to RGB 转换
        R_fused = Y_fused + 1.402 * (Cr_vi - 0.5)
        G_fused = Y_fused - 0.34414 * (Cb_vi - 0.5) - 0.71414 * (Cr_vi - 0.5)
        B_fused = Y_fused + 1.772 * (Cb_vi - 0.5)
        
        # 合并RGB通道并限制范围
        xf = torch.cat([R_fused, G_fused, B_fused], dim=1)
        xf = torch.clamp(xf, 0, 1)
        
        return xf, zi, zv

    def forward(self, batch):
        """
        测试模式的前向传播
        只支持eval模式，返回所有中间结果用于分析和可视化
        """
        # =============== 输入数据 ====================
        input_low_ir = batch["low_ir"]
        input_low_vi = batch["low_vi"]
        
        # 测试模式下可能没有high quality图像
        input_high_ir = batch.get("high_ir", None)
        input_high_vi = batch.get("high_vi", None)

        # 移动到GPU
        if torch.cuda.is_available():
            input_low_ir = input_low_ir.cuda()
            input_low_vi = input_low_vi.cuda()
            if input_high_ir is not None:
                input_high_ir = input_high_ir.cuda()
            if input_high_vi is not None:
                input_high_vi = input_high_vi.cuda()
        
        # 设置为评估模式
        self.eval()
        
        # 初始化结果存储列表
        Ui_results, Uv_results, Zi_results, Zv_results, F_results = [], [], [], [], []
        Diyi_results, Dvyv_results, Gixf_results, Gvxf_results = [], [], [], []
        
        with torch.no_grad():       
            for t in range(self.opts.round):
                if t == 0:  # 初始化 xf, zi, zv
                    xf, zi, zv = self.init_paras(input_low_ir, input_low_vi)
                    ui = torch.zeros_like(input_low_ir)
                    uv = torch.zeros_like(input_low_vi)
                    # zi = self.Init_Zi(input_low_ir)
                    # zv = self.Init_Zv(input_low_vi)

                    Ui_results.append(ui)           
                    Uv_results.append(uv)           
                else:  # 更新 P, Q
                    diyi = self.model_Di(input_low_ir)
                    dvyv = self.model_Dv(input_low_vi)
                    gixf = self.model_Gi(xf)
                    gvxf = self.model_Gv(xf)
                    
                    ui = self.Ui(diyi, zi, gixf, self.gammas_i[t - 1], self.betas_i[t - 1])
                    uv = self.Uv(dvyv, zv, gvxf, self.gammas_v[t - 1], self.betas_v[t - 1])
                    
                    zi = self.model_Ni(ui)
                    zv = self.model_Nv(uv)
                    xf = self.model_F(zi, zv, xf)

                    Diyi_results.append(diyi)
                    Dvyv_results.append(dvyv)
                    Gixf_results.append(gixf)
                    Gvxf_results.append(gvxf)

                    Ui_results.append(ui)           
                    Uv_results.append(uv)           
                
                # 保存中间结果
                Zi_results.append(zi)       
                Zv_results.append(zv)      
                F_results.append(xf)           

        # 返回所有中间结果
        return {
            'results': [
                Ui_results, Uv_results, Zi_results, Zv_results, F_results,
                Diyi_results, Dvyv_results, Gixf_results, Gvxf_results
            ],
            'final_fusion': F_results[-1],  # 最终融合结果
            'final_zi': Zi_results[-1],     # 最终红外增强结果
            'final_zv': Zv_results[-1]      # 最终可见光增强结果
        }