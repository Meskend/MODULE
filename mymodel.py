import itertools
import os

import torch
import torch.nn as nn

from loss.myloss import color_loss, grad_loss, intensity_loss, SSIM_loss
from mynetwork.Math_Module import Ui, Uv
from mynetwork.Net_Module import Di, Dv, Fuse, Gi, Gv, Init_Zi, Init_Zv, Ni, Nv


def initialize_learnable_scalars(opts):
    """One trainable scalar per update. Round zero is initialization."""
    return nn.ParameterList(
        nn.Parameter(torch.randn(1)) for _ in range(opts.round - 1)
    )


class _UnfoldingBase(nn.Module):
    """Shared layers and inference for training validation and standalone tests."""

    _test_loader = False

    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        self.model_Di = Di()
        self.model_Dv = Dv()
        self.model_Gi = Gi()
        self.model_Gv = Gv()
        self.model_Ni = Ni()
        self.model_Nv = Nv()
        self.model_F = Fuse()
        self.Init_Zi = Init_Zi()
        self.Init_Zv = Init_Zv()

        self.Ui = Ui()
        self.Uv = Uv()

        self.gammas_i = initialize_learnable_scalars(opts)
        self.betas_i = initialize_learnable_scalars(opts)
        self.gammas_v = initialize_learnable_scalars(opts)
        self.betas_v = initialize_learnable_scalars(opts)

    def load_model_parameters(self, model_path):
        """Accept flat state dictionaries and per-module checkpoints."""
        if not os.path.isfile(model_path):
            if self._test_loader:
                print(f"Error: Model file does not exist: {model_path}")
            else:
                print(f"Warning: Checkpoint file does not exist: {model_path}")
            return False

        try:
            print(f"Loading model parameters from: {model_path}")
            checkpoint = torch.load(model_path, map_location='cpu')

            if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
                print(f"Error: Invalid checkpoint format in {model_path}")
                return False

            state = checkpoint["state_dict"]
            if self._test_loader or ("model_Di" in state and isinstance(state["model_Di"], dict)):
                if not self._test_loader:
                    print("Checkpoint uses sub-model organization, expanding parameters...")
                flat = {}
                for name, params in state.items():
                    if isinstance(params, dict):
                        for key, value in params.items():
                            flat[f"{name}.{key}"] = value
                    else:
                        flat[name] = params
                state = flat

            missing, unexpected = self.load_state_dict(state, strict=False)
            if not missing and not unexpected:
                print("All model parameters loaded successfully.")
            else:
                print("Model loaded with some issues:")
                for label, keys in (("Missing", missing), ("Unexpected", unexpected)):
                    if keys:
                        print(f"  {label} keys: {len(keys)}")
                        for i, key in enumerate(keys[:5], 1):
                            print(f"    {i}. {key}")
                loaded_count = len(state) - len(missing) - len(unexpected)
                print(f"Successfully loaded {loaded_count}/{len(state)} parameters.")
            return True

        except Exception as e:
            print(f"Error loading model parameters from {model_path}: {e}")
            return False

    def init_paras(self, input_low_ir, input_low_vi):
        """Keep visible chroma and use the larger of IR and visible luminance."""
        zi = input_low_ir.clone()
        zv = input_low_vi.clone()

        R = input_low_vi[:, 0:1, :, :]
        G = input_low_vi[:, 1:2, :, :]
        B = input_low_vi[:, 2:3, :, :]

        Y_vi = 0.299 * R + 0.587 * G + 0.114 * B
        Cb_vi = -0.1687 * R - 0.3313 * G + 0.5 * B + 0.5
        Cr_vi = 0.5 * R - 0.4187 * G - 0.0813 * B + 0.5

        Y_fused = torch.max(input_low_ir, Y_vi)

        R_fused = Y_fused + 1.402 * (Cr_vi - 0.5)
        G_fused = Y_fused - 0.34414 * (Cb_vi - 0.5) - 0.71414 * (Cr_vi - 0.5)
        B_fused = Y_fused + 1.772 * (Cb_vi - 0.5)

        xf = torch.cat([R_fused, G_fused, B_fused], dim=1)
        xf = torch.clamp(xf, 0, 1)

        return xf, zi, zv

    def _inference(self, input_low_ir, input_low_vi):
        # D and G outputs start at the first update, one step after initialization.
        ui_seq, uv_seq, zi_seq, zv_seq, fusion = [], [], [], [], []
        di_seq, dv_seq, gi_seq, gv_seq = [], [], [], []
        with torch.no_grad():
            for t in range(self.opts.round):
                if t == 0:
                    xf, zi, zv = self.init_paras(input_low_ir, input_low_vi)
                    ui = torch.zeros_like(input_low_ir)
                    uv = torch.zeros_like(input_low_vi)
                else:
                    diyi = self.model_Di(input_low_ir)
                    dvyv = self.model_Dv(input_low_vi)
                    gixf = self.model_Gi(xf)
                    gvxf = self.model_Gv(xf)

                    ui = self.Ui(diyi, zi, gixf, self.gammas_i[t - 1], self.betas_i[t - 1])
                    uv = self.Uv(dvyv, zv, gvxf, self.gammas_v[t - 1], self.betas_v[t - 1])

                    zi = self.model_Ni(ui)
                    zv = self.model_Nv(uv)
                    xf = self.model_F(zi, zv, xf)

                    di_seq.append(diyi)
                    dv_seq.append(dvyv)
                    gi_seq.append(gixf)
                    gv_seq.append(gvxf)

                ui_seq.append(ui)
                uv_seq.append(uv)
                zi_seq.append(zi)
                zv_seq.append(zv)
                fusion.append(xf)

        return [ui_seq, uv_seq, zi_seq, zv_seq, fusion, di_seq, dv_seq, gi_seq, gv_seq]


class UnfoldingModel(_UnfoldingBase):
    def __init__(self, opts):
        super().__init__(opts)
        print(len(self.gammas_i))

        self.training_params = itertools.chain(
            self.model_Di.parameters(),
            self.model_Dv.parameters(),
            self.model_Gi.parameters(),
            self.model_Gv.parameters(),
            self.model_Ni.parameters(),
            self.model_Nv.parameters(),
            self.model_F.parameters(),
            self.Init_Zi.parameters(),
            self.Init_Zv.parameters(),
            self.gammas_i, self.betas_i, self.gammas_v, self.betas_v,
        )

        self.optimizer_G = torch.optim.Adam(
            self.training_params,
            lr = self.opts.lr,
            betas = (0.9, 0.999),
            weight_decay = 0,
        )
        self.scheduler = self.define_multistep_scheduler()

        self.load_pretrained_model()

    def load_pretrained_model(self):
        pretrain_path = getattr(self.opts, 'pretrain_unfolding_model_path', None)
        if pretrain_path:
            success = self.load_model_parameters(pretrain_path)
            if not success:
                print("Failed to load pre-trained model parameters.")
        else:
            print("No pre-trained model path specified in opts.")

    def define_multistep_scheduler(self):
        """Decay the learning rate at the configured iteration milestones."""
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer = self.optimizer_G,
            milestones = self.opts.milestones,
            gamma = 0.1,
        )
        return scheduler

    def forward(self, batch, mode="train"):
        input_low_ir = batch["low_ir"]
        input_low_vi = batch["low_vi"]
        input_high_ir = batch["high_ir"]
        input_high_vi = batch["high_vi"]

        if torch.cuda.is_available():
            input_low_ir = input_low_ir.cuda()
            input_low_vi = input_low_vi.cuda()
            input_high_ir = input_high_ir.cuda()
            input_high_vi = input_high_vi.cuda()

        if mode == "eval":
            self.eval()
            results = self._inference(input_low_ir, input_low_vi)
            self.train()
            return {"results": results}

        self.optimizer_G.zero_grad()
        return_imgs = {}
        [zi_loss, zv_loss] = [0., 0.]
        losses = {}

        total_fusion_loss = 0.0

        stage_losses = {
            'proj_consist_gi': [],
            'proj_consist_gv': [],
            'prox_align_ui': [],
            'prox_align_uv': [],
            'res_fidelity_zi': [],
            'res_fidelity_zv': [],
            'fusion_loss': [],
        }

        for t in range(self.opts.round):
            w_gi = (self.opts.gammai + self.opts.gamma_offset * t)
            w_bi = (self.opts.betai + self.opts.beta_offset * t)
            w_gv = (self.opts.gammav + self.opts.gamma_offset * t)
            w_bv = (self.opts.betav + self.opts.beta_offset * t)

            if t == 0:
                [xf, zi, zv] = self.init_paras(input_low_ir, input_low_vi)
                ui = torch.zeros_like(input_low_ir)
                uv = torch.zeros_like(input_low_vi)
            else:
                diyi = self.model_Di(input_low_ir)
                dvyv = self.model_Dv(input_low_vi)
                gixf = self.model_Gi(xf)
                gvxf = self.model_Gv(xf)

                # Compare projections with the previous restoration before updating.
                proj_consist_gi = 1 * w_gi * nn.L1Loss()(gixf, zi)
                proj_consist_gv = 1 * w_gv * nn.L1Loss()(gvxf, zv)
                stage_losses['proj_consist_gi'].append(proj_consist_gi.item())
                stage_losses['proj_consist_gv'].append(proj_consist_gv.item())

                ui = self.Ui(diyi, zi, gixf, self.gammas_i[t-1], self.betas_i[t-1])
                uv = self.Uv(dvyv, zv, gvxf, self.gammas_v[t-1], self.betas_v[t-1])
                zi = self.model_Ni(ui)
                zv = self.model_Nv(uv)
                xf = self.model_F(zi, zv, xf)

                # Proximal alignment
                prox_align_ui = nn.L1Loss()(ui, zi)
                prox_align_uv = nn.L1Loss()(uv, zv)
                stage_losses['prox_align_ui'].append(prox_align_ui.item())
                stage_losses['prox_align_uv'].append(prox_align_uv.item())

                zi_loss = zi_loss + prox_align_ui * 1 * w_gi + proj_consist_gi
                zv_loss = zv_loss + prox_align_uv * 1 * w_gv + proj_consist_gv

                # Restoration fidelity
                res_fidelity_zi = nn.L1Loss()(zi, input_high_ir)
                res_fidelity_zv = nn.L1Loss()(zv, input_high_vi)
                stage_losses['res_fidelity_zi'].append(res_fidelity_zi.item())
                stage_losses['res_fidelity_zv'].append(res_fidelity_zv.item())

                zi_loss = zi_loss + res_fidelity_zi * 2 * w_bi
                zv_loss = zv_loss + res_fidelity_zv * 2 * w_bv + 2*w_bv*color_loss()(zv, input_high_vi)

                # Fusion supervision at every learned stage.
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

        num_stages = len(stage_losses['proj_consist_gi'])
        for k in range(num_stages):
            for name, values in stage_losses.items():
                losses[f"{name}_stage{k+1}"] = values[k]
        if num_stages > 0:
            for name, values in stage_losses.items():
                losses[f"{name}_avg"] = sum(values) / num_stages

        total_loss = 0.0
        if self.opts.round > 1:
            total_loss += zi_loss + zv_loss
        total_loss += total_fusion_loss

        losses["ih_loss"] = 4*nn.L1Loss()(zi, input_high_ir) + 4*SSIM_loss()(zi, input_high_ir)
        losses["vh_loss"] = 5*nn.L1Loss()(zv, input_high_vi) + 5*SSIM_loss()(zv, input_high_vi) + 12 * color_loss()(zv, input_high_vi)
        total_loss += (losses["ih_loss"] + losses["vh_loss"])

        losses["zi_loss"] = zi_loss
        losses["zv_loss"] = zv_loss
        losses["total_loss"] = total_loss

        # Optimization
        total_loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(self.training_params, max_norm=1.0)
        self.optimizer_G.step()
        self.scheduler.step()

        current_lr = self.optimizer_G.param_groups[0]['lr']

        return_imgs["input_low_ir"] = input_low_ir
        return_imgs["input_low_vi"] = input_low_vi
        return_imgs["pred_high_ir"] = zi
        return_imgs["pred_high_vi"] = zv
        return_imgs["pred_fusion"] = xf
        return_imgs["input_high_ir"] = input_high_ir
        return_imgs["input_high_vi"] = input_high_vi

        return return_imgs, losses, current_lr


class UnfoldingModel_Test(_UnfoldingBase):
    _test_loader = True

    def __init__(self, opts):
        super().__init__(opts)
        print(f"Initialized UnfoldingModel_Test with {len(self.gammas_i)} learnable scalars")

    def forward(self, batch):
        input_low_ir = batch["low_ir"]
        input_low_vi = batch["low_vi"]

        input_high_ir = batch.get("high_ir", None)
        input_high_vi = batch.get("high_vi", None)

        if torch.cuda.is_available():
            input_low_ir = input_low_ir.cuda()
            input_low_vi = input_low_vi.cuda()
            if input_high_ir is not None:
                input_high_ir = input_high_ir.cuda()
            if input_high_vi is not None:
                input_high_vi = input_high_vi.cuda()

        self.eval()
        results = self._inference(input_low_ir, input_low_vi)
        return {
            "results": results,
            "final_fusion": results[4][-1],
            "final_zi": results[2][-1],
            "final_zv": results[3][-1],
        }
