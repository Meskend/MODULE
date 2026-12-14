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

    image_dir = os.path.join(opts.saving_eval_dir, "img")
    for iteration, batch in enumerate(eval_dataloader):
        results = model(batch, mode="eval")
        if not isinstance(results, dict) or "results" not in results:
            continue

        ui, uv, zi, zv, fusion, diyi, dvyv, gixf, gvxf = results["results"]
        # The D and G sequences omit the initialization stage.
        outputs = (
            ("fusion", fusion, save_TensorImg, 0),
            ("zi", zi, save_TensorImg, 0),
            ("zv", zv, save_TensorImg, 0),
            ("ui", ui, save_TensorImg_Normalize, 0),
            ("uv", uv, save_TensorImg_Normalize, 0),
            ("diyi", diyi, save_TensorImg_Normalize, 1),
            ("dvyv", dvyv, save_TensorImg_Normalize, 1),
            ("gixf", gixf, save_TensorImg_Normalize, 1),
            ("gvxf", gvxf, save_TensorImg_Normalize, 1),
        )
        for t in range(len(fusion)):
            if not os.path.exists(image_dir):
                os.makedirs(image_dir)
            for name, images, save, offset in outputs:
                if t < len(images):
                    image = images[t]
                    filename = f"batch{iteration}_epoch{epoch}_{name}_iter{t+offset}.png"
                    save(image, path=os.path.join(image_dir, filename), nrow=int(image.size(0)/4))

    print(" =========================================== > evaling done!")


def checkpoint(opts, model, model_path):
    modules = (
        "model_Di", "model_Dv", "model_Gi", "model_Gv", "model_Ni", "model_Nv",
        "model_F", "Init_Zi", "Init_Zv", "gammas_i", "gammas_v", "betas_i", "betas_v",
    )
    state_dict = {name: getattr(model, name).state_dict() for name in modules}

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

    one_step_model_suffix, model_suffix = create_suffix(opts)
    suffix = model_suffix + "--" + "pami---one_step_model.pth"
    model_path = os.path.join(opts.unfolding_model_dir, suffix)
    opts.model_path = model_path
    print(" ")
    print("the current runing model: %s"%opts.model_path)

    logdir_suffix = model_suffix
    writer = SummaryWriter(log_dir=os.path.join(opts.log_dir, logdir_suffix), filename_suffix=model_suffix)
    opts.saving_eval_dir = os.path.join(opts.saving_eval_dir, model_suffix)
    if not os.path.exists(opts.saving_eval_dir):
        os.makedirs(opts.saving_eval_dir)
    write_config(writer, vars(opts))

    write_config_to_file(vars(opts), os.path.join(opts.saving_eval_dir, "config.txt"))
    model.train()
    for epoch in range(opts.current_epoch, opts.epoch):
        model.epoch = epoch
        opts.current_epoch = epoch
        imgs, _ = train(opts, epoch=epoch, dataloader=train_dataloader, model=model, writer=writer)
        checkpoint(opts, model, model_path)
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

    # Stage-dependent training loss weights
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
    # Legacy CLI options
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
