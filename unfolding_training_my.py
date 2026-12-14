import argparse
import os
import random

import torch
from torch.utils.data import DataLoader

from data.load_mypatch import PatchLoading, EvalLoading
from mymodel import UnfoldingModel
from utils import (
    save_TensorImg,
    save_TensorImg_Normalize,
    write_config,
    write_config_to_file,
    write_loss,
)
from torch.utils.tensorboard import SummaryWriter

def make_patch(batch, opts, use_patch=True):
    input_low_ir = batch["low_ir_img"]
    ref_high_ir = batch["high_ir_img"]
    input_low_vi = batch["low_vi_img"]
    ref_high_vi = batch["high_vi_img"]

    if use_patch:
        bs, c_v, h, w = input_low_vi.shape
        bs, c_i, h_i, w_i = input_low_ir.shape

        assert h >= opts.size and w >= opts.size
        assert h_i >= opts.size and w_i >= opts.size

        patch_low_ir = torch.zeros((bs, c_i, opts.size, opts.size), dtype=torch.float32)
        patch_low_vi = torch.zeros((bs, c_v, opts.size, opts.size), dtype=torch.float32)
        patch_high_ir = torch.zeros((bs, c_i, opts.size, opts.size), dtype=torch.float32)
        patch_high_vi = torch.zeros((bs, c_v, opts.size, opts.size), dtype=torch.float32)

        for i in range(bs):
            x = random.randint(0, h - opts.size)
            y = random.randint(0, w - opts.size)
            patch_low_ir[i, :, :, :] = input_low_ir[i, :, x: x+opts.size, y: y+opts.size]
            patch_low_vi[i, :, :, :] = input_low_vi[i, :, x: x+opts.size, y:y+opts.size]
            patch_high_ir[i, :, :, :] = ref_high_ir[i, :, x: x+opts.size, y: y+opts.size]
            patch_high_vi[i, :, :, :] = ref_high_vi[i, :, x: x+opts.size, y:y+opts.size]

        return {
            'low_ir': patch_low_ir,
            'low_vi': patch_low_vi,
            'high_ir': patch_high_ir,
            'high_vi': patch_high_vi
        }
    else:
        return {
            'low_ir': input_low_ir,
            'low_vi': input_low_vi,
            'high_ir': ref_high_ir,
            'high_vi': ref_high_vi
        }

def train(opts, epoch, dataloader, model, writer):
    print("Training the " + str(epoch) + " epoch ...")
    loss = {}
    iter_data_loader = iter(dataloader)
    for iteration, batch in enumerate(dataloader):
        patch_batch = make_patch(batch, opts,use_patch=True)
        return_imgs, losses, lr = model(patch_batch)
        write_loss(writer=writer, loss=losses, epoch=iteration+len(iter_data_loader)*epoch)
        # for key in losses.keys():
        #     if key in loss.keys():
        #         loss[key] = losses[key].cpu().mean().detach().item() + loss[key]
        #     else:
        #         loss[key] = losses[key].cpu().mean().detach().item()
        for key in losses.keys():
            # 判断类型，兼容 float 和 tensor
            if isinstance(losses[key], (float, int)):
                loss_value = float(losses[key])
            else:
                loss_value = losses[key].cpu().mean().detach().item()
            
            if key in loss.keys():
                loss[key] = loss_value + loss[key]
            else:
                loss[key] = loss_value
        if iteration % opts.iteration_to_print == 0:
            str_to_print = "Train: Epoch {}: {}/{} with ".format(
                epoch, iteration, len(dataloader)
            )
            for key in loss.keys():
                str_to_print += " %s : %0.6f | " % (key, loss[key] / float(iteration+1))
            str_to_print += " lr : %0.7f" %lr
            print(str_to_print)
    return return_imgs, {l: loss[l] / float(iteration+1) for l in loss.keys()}



def val(opts, epoch, model, eval_dataloader):
    print("Evaling the " + str(epoch) + " epoch")

    for iteration, batch in enumerate(eval_dataloader):
        # 获取模型输出结果
        results = model(batch, mode="eval")
        
        if isinstance(results, dict) and 'results' in results:
            # 解包结果，现在包含中间变量
            ui_results, uv_results, zi_results, zv_results, f_results, \
            diyi_results, dvyv_results, gixf_results, gvxf_results = results['results']
            
            # 假设所有结果列表的长度相同 (opts.round)
            num_iters = len(f_results) # 通常为 opts.round
            
            for t_idx in range(num_iters):  # 遍历所有迭代轮次 (t=0 到 opts.round-1)
                
                # 保存融合图像 (xf)
                if t_idx < len(f_results):
                    fusion_img = f_results[t_idx]
                    n_samples = fusion_img.size(0)
                    
                    if not os.path.exists(os.path.join(opts.saving_eval_dir, "img")):
                        os.makedirs(os.path.join(opts.saving_eval_dir, "img"))
                    
                    save_TensorImg(fusion_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_fusion_iter{t_idx}.png"), 
                                  nrow=int(n_samples/4))
                
                # 保存红外增强图像 (zi)
                if t_idx < len(zi_results):
                    zi_img = zi_results[t_idx]
                    n_samples = zi_img.size(0)
                    
                    save_TensorImg(zi_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_zi_iter{t_idx}.png"), 
                                  nrow=int(n_samples/4))
                
                # 保存可见光增强图像 (zv)
                if t_idx < len(zv_results):
                    zv_img = zv_results[t_idx]
                    n_samples = zv_img.size(0)
                    
                    save_TensorImg(zv_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_zv_iter{t_idx}.png"), 
                                  nrow=int(n_samples/4))
                
                # 保存ui中间结果（如果需要）
                if t_idx < len(ui_results):
                    ui_img = ui_results[t_idx]
                    n_samples = ui_img.size(0)
                    
                    save_TensorImg_Normalize(ui_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_ui_iter{t_idx}.png"), 
                                  nrow=int(n_samples/4))
                
                # 保存uv中间结果（如果需要）
                if t_idx < len(uv_results):
                    uv_img = uv_results[t_idx]
                    n_samples = uv_img.size(0)
                    
                    save_TensorImg_Normalize(uv_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_uv_iter{t_idx}.png"), 
                                  nrow=int(n_samples/4))
                
                # --- 新增：保存中间变量 ---
                
                # 保存 diyi (model_Di(input_low_ir)) 结果
                if t_idx < len(diyi_results): # t从1开始保存中间变量，所以t_idx=0对应t=1的结果
                    diyi_img = diyi_results[t_idx] # diyi_results[0] 是 t=1 时的结果
                    n_samples = diyi_img.size(0)
                    
                    save_TensorImg_Normalize(diyi_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_diyi_iter{t_idx+1}.png"), # 文件名用 t_idx+1 表示实际的 t
                                  nrow=int(n_samples/4))
                
                # 保存 dvyv (model_Dv(input_low_vi)) 结果
                if t_idx < len(dvyv_results):
                    dvyv_img = dvyv_results[t_idx]
                    n_samples = dvyv_img.size(0)
                    
                    save_TensorImg_Normalize(dvyv_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_dvyv_iter{t_idx+1}.png"),
                                  nrow=int(n_samples/4))
                
                # 保存 gixf (model_Gi(xf)) 结果
                if t_idx < len(gixf_results):
                    gixf_img = gixf_results[t_idx]
                    n_samples = gixf_img.size(0)
                    
                    save_TensorImg_Normalize(gixf_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_gixf_iter{t_idx+1}.png"),
                                  nrow=int(n_samples/4))
                
                # 保存 gvxf (model_Gv(xf)) 结果
                if t_idx < len(gvxf_results):
                    gvxf_img = gvxf_results[t_idx]
                    n_samples = gvxf_img.size(0)
                    
                    save_TensorImg_Normalize(gvxf_img, 
                                  path=os.path.join(opts.saving_eval_dir, "img", 
                                                  f"batch{iteration}_epoch{epoch}_gvxf_iter{t_idx+1}.png"),
                                  nrow=int(n_samples/4))

    print(" =========================================== > evaling done!")

def checkpoint(opts, model, model_path):
    state_dict = {
        "model_Di": model.model_Di.state_dict(),
        "model_Dv": model.model_Dv.state_dict(),
        "model_Gi": model.model_Gi.state_dict(),
        "model_Gv": model.model_Gv.state_dict(),
        "model_Ni": model.model_Ni.state_dict(),
        "model_Nv": model.model_Nv.state_dict(),
        "model_F": model.model_F.state_dict(),
        "Init_Zi": model.Init_Zi.state_dict(),
        "Init_Zv": model.Init_Zv.state_dict(),
        "gammas_i":model.gammas_i.state_dict(),
        "gammas_v":model.gammas_v.state_dict(),
        "betas_i":model.betas_i.state_dict(),
        "betas_v":model.betas_v.state_dict(),
    }
        
    checkpoint_state = {
        "state_dict": state_dict,
        "optimizerG": model.optimizer_G.state_dict(),
        "epoch": model.epoch + 1,
        "opts": model.opts,
    }
    torch.save(checkpoint_state, model_path)
    print("saving to: ", model_path)

def create_suffix(opts):
    RLC_suffix = "IsPretrained-" + opts.second_stage + "-" + opts.R_model + "_R" + "-" + opts.L_model + "_L" + "--"
    one_step_model_suffix = "+t_" + str(opts.round) + "-Loss:[" + opts.loss_options + \
        "]+_gamma" + str(opts.gammai) + "_lamda" + str(opts.lamda) + "-"  + "offset_" + str(opts.Loffset)
    one_step_model_suffix += "--Ltv:" + str(opts.l_Ltv)
    model_suffix = RLC_suffix + one_step_model_suffix
    return one_step_model_suffix, model_suffix


def run(opts, model):
    train_dataset = PatchLoading(opts,use_augmentation=True)
    train_dataloader = DataLoader(
                    train_dataset, 
                    batch_size=opts.batch_size,
                    shuffle=True,
                    drop_last = True,
                    num_workers=opts.n_cpu)

    eval_dataset = EvalLoading(opts)
    eval_dataloader = DataLoader(
                    eval_dataset, 
                    batch_size=1,
                    shuffle=False,
                    drop_last = False,
                    num_workers=opts.n_cpu)
    print(len(iter(train_dataloader)))
    print(len(iter(eval_dataloader)))
    if not os.path.exists(opts.unfolding_model_dir):
        os.makedirs(opts.unfolding_model_dir)

    # ============== define save model path_suffix ====================
    one_step_model_suffix, model_suffix = create_suffix(opts)
    suffix = model_suffix + "--" + "pami---one_step_model.pth"
    model_path = os.path.join(opts.unfolding_model_dir, suffix)
    # ============== suffix define end
    opts.model_path = model_path
    print(" ")
    print("the current runing model: %s"%opts.model_path)

    # ============== define event files ==============================
    logdir_suffix = model_suffix
    writer = SummaryWriter(log_dir=os.path.join(opts.log_dir, logdir_suffix), filename_suffix=model_suffix)
    opts.saving_eval_dir = os.path.join(opts.saving_eval_dir, model_suffix)
    if not os.path.exists(opts.saving_eval_dir):
        os.makedirs(opts.saving_eval_dir)
    # write config to tensorboard
    write_config(writer, vars(opts))
    # =============== end

    write_config_to_file(vars(opts), os.path.join(opts.saving_eval_dir, "config.txt"))
    model.train()
    for epoch in range(opts.current_epoch, opts.epoch):
        model.epoch = epoch
        opts.current_epoch = epoch
        imgs, _ = train(opts, epoch=epoch, dataloader=train_dataloader, model=model, writer=writer)
        checkpoint(opts, model, model_path)
        # if (epoch+1) % opts.eval_epoch == 0:
        #     checkpoint(opts, model, model_path + "ep%d" % (epoch+1))
        # if (epoch+1) % opts.eval_epoch == 0:
        #     metric = val(opts, epoch+1, model, eval_dataloader)

        if (epoch+1) % opts.eval_epoch == 0:
            checkpoint(opts, model, model_path + "ep%d" % (epoch+1))
        if (epoch+1) % opts.eval_epoch == 0:
            val(opts, epoch+1, model, eval_dataloader)
    writer.close()

if __name__ == "__main__":
    torch.backends.cudnn.enabled = False
    parser = argparse.ArgumentParser(description='Configure')
    # training config
    parser.add_argument('--batch_size', type=int, default=24)
    parser.add_argument('--n_cpu', type=int, default=8)
    parser.add_argument('--epoch', type=int, default=1200)
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--iteration_to_print', type=int, default=1)
    parser.add_argument('--current_epoch', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--round', type=int, default=4)   #迭代次数为round-1
    parser.add_argument('--Roffset', type=float, default=0.0)
    parser.add_argument('--Loffset', type=float, default=0.0)
    parser.add_argument('--eval_epoch', type=int, default=200)
    parser.add_argument('--freeze_decom', action="store_true")
    parser.add_argument('--second_stage', type=str, default="False")
    parser.add_argument('--concat_L', default=True, action='store_false')
    parser.add_argument('--gpu_id', type=str, default="1")
    
    # dataset dir
    parser.add_argument('--patch_low_ir', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/train/ir_lq")
    parser.add_argument('--patch_low_vi', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/train/vi_lq")
    parser.add_argument('--patch_high_ir', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/train/ir_hq")
    parser.add_argument('--patch_high_vi', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/train/vi_hq")

    parser.add_argument('--eval_low_ir', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/val/ir_lq")
    parser.add_argument('--eval_low_vi', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/val/vi_lq")
    parser.add_argument('--eval_high_ir', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/val/ir_hq")
    parser.add_argument('--eval_high_vi', type=str, default="/home/luchen/DYF/URetinex-Net-PLUS_2/dataset/LLVIP_2/val/vi_hq")
    parser.add_argument('--saving_eval_dir', type=str, default="./result/fusionloss_in_middle")

    # math model penalty
    parser.add_argument('--gammai', type=float, default=1e-1)
    parser.add_argument('--gammav', type=float, default=1e-1)
    parser.add_argument('--betai', type=float, default=1e-1)
    parser.add_argument('--betav', type=float, default=1e-1)
    parser.add_argument('--lamda', type=float, default=1e-2)
    parser.add_argument('--gamma_offset', type=float, default=1e-1)
    parser.add_argument('--beta_offset', type=float, default=1e-1)
    
    # model config  
    parser.add_argument('--R_model', type=str, default="naive")
    parser.add_argument('--L_model', type=str, default="naive")
    parser.add_argument('--init', type=str, default="normal")
    parser.add_argument('--milestones', nargs='+', type=int, default=[15000, 25000])

    # loss function weights
    parser.add_argument('--loss_options', type=str, default="")
    parser.add_argument('--l_Pconstraint', type=float, default=0.0)
    parser.add_argument('--l_Qconstraint', type=float, default=0.0)
    parser.add_argument('--l_Ltv', type=float, default=0.0)
    # ----------------- loss arg for R ------------------------
    parser.add_argument('--l_R_l2', type=float, default=0.0)
    parser.add_argument('--l_R_ssim', type=float, default=0.0)
    parser.add_argument('--l_R_vgg', type=float, default=0.0)
    
    parser.add_argument('--unfolding_model_dir', type=str, default="./model_ckpt/unfolding/fusionloss_in_middle")
    parser.add_argument('--model_path', type=str, default="")
    parser.add_argument('--Decom_model_low_path', type=str, default="")
    parser.add_argument('--Decom_model_high_path', type=str, default="")
    parser.add_argument('--pretrain_unfolding_model_path', type=str, default="")
    # log config
    parser.add_argument('--log_dir', type=str, default="./log/fusionloss_in_middle")
    parser.add_argument('--write_imgs', type=int, default=5)
    opts = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id

    for k, v in vars(opts).items():
        print(k, v)
    
    model = UnfoldingModel(opts).cuda()
    run(opts, model)