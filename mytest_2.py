import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from data.load_mypatch import TestLoading
from utils import save_TensorImg
import torchvision
from mymodel import UnfoldingModel_Test


def load_test_model(opts, model_path):
    """加载测试模型"""
    model = UnfoldingModel_Test(opts).cuda()

    if os.path.exists(model_path):
        print(f"Loading test model from {model_path}")
        success = model.load_model_parameters(model_path)
        if not success:
            print("Failed to load model parameters!")
            return None
        print("Test model loaded successfully!")
    else:
        print(f"Model file {model_path} not found!")
        return None

    model.eval()
    return model


def prepare_batch_for_test(low_ir_tensor, low_vi_tensor):
    return {
        "low_ir": low_ir_tensor,
        "low_vi": low_vi_tensor
    }


_FINAL_OUTPUTS = ("fusion", "zi", "zv")
_STAGE_OUTPUTS = ("Ui", "Uv", "Zi", "Zv", "Fusion_Iter", "Diyi", "Dvyv", "Gixf", "Gvxf")


def _prepare_output_dirs(output_dir):
    for name in _FINAL_OUTPUTS:
        os.makedirs(os.path.join(output_dir, name), exist_ok=True)


def _save_results(opts, results, output_dir, filenames):
    for i, filename in enumerate(filenames):
        for name in _FINAL_OUTPUTS:
            path = os.path.join(output_dir, name, f"{filename}.png")
            save_TensorImg(results[f"final_{name}"][i:i+1], path=path)

    if not getattr(opts, "save_all_iterations", False):
        return
    for name, images in zip(_STAGE_OUTPUTS, results["results"]):
        directory = os.path.join(output_dir, name)
        os.makedirs(directory, exist_ok=True)
        for t, image in enumerate(images):
            for i, filename in enumerate(filenames):
                path = os.path.join(directory, f"{filename}_iter{t}.png")
                torchvision.utils.save_image(image[i:i+1], path, normalize=True)


def test_single_image(opts, model, low_ir_path, low_vi_path, output_dir, image_name):
    """测试单张图像，保存到子文件夹"""
    from PIL import Image
    import torchvision.transforms as transforms

    _prepare_output_dirs(output_dir)
    transform = transforms.Compose([transforms.ToTensor()])

    try:
        low_ir_img = Image.open(low_ir_path).convert('L')
        low_vi_img = Image.open(low_vi_path).convert('RGB')

        if hasattr(opts, 'resize_test') and opts.resize_test:
            target_size = getattr(opts, 'test_size', 256)
            low_ir_img = low_ir_img.resize((target_size, target_size))
            low_vi_img = low_vi_img.resize((target_size, target_size))

        low_ir_tensor = transform(low_ir_img).unsqueeze(0).cuda()
        low_vi_tensor = transform(low_vi_img).unsqueeze(0).cuda()

        batch = prepare_batch_for_test(low_ir_tensor, low_vi_tensor)

        start_time = time.time()
        results = model(batch)
        inference_time = time.time() - start_time
        print(f"Inference time for {image_name}: {inference_time:.3f}s")

        _save_results(opts, results, output_dir, [image_name])
        print(f"Test results saved for {image_name}")
        return True

    except Exception as e:
        print(f"Error processing {image_name}: {e}")
        return False


def test_batch(opts, model, test_dataloader, output_dir):
    """批量测试，使用原始文件名保存最终结果到子文件夹，所有迭代保存到各自的子文件夹"""
    print("Starting batch testing with per-image saving...")

    _prepare_output_dirs(output_dir)
    total_time = 0
    total_images = 0

    for iteration, batch in enumerate(test_dataloader):
        print(f"Processing batch {iteration + 1}/{len(test_dataloader)}")

        filenames = batch['filename']   # list of str
        batch_size = len(filenames)

        test_batch = {
            "low_ir": batch["low_ir"].cuda(),
            "low_vi": batch["low_vi"].cuda()
        }

        start_time = time.time()
        results = model(test_batch)
        batch_time = time.time() - start_time

        total_time += batch_time
        total_images += batch_size

        _save_results(opts, results, output_dir, filenames)
        print(f"Batch {iteration + 1} processed in {batch_time:.3f}s")

    if total_images > 0:
        avg_time_per_image = total_time / total_images
        print(f"\nTesting completed! Results saved in {output_dir}")
        print(f"Total images: {total_images}, Avg time: {avg_time_per_image:.3f}s")


def run_test(opts, model):
    """运行测试"""
    if hasattr(opts, 'test_low_ir') and opts.test_low_ir:
        opts.eval_low_ir = opts.test_low_ir
    if hasattr(opts, 'test_low_vi') and opts.test_low_vi:
        opts.eval_low_vi = opts.test_low_vi
    if hasattr(opts, 'test_high_ir') and opts.test_high_vi:
        opts.eval_high_ir = opts.test_high_ir
        opts.eval_high_vi = opts.test_high_vi

    test_dataset = TestLoading(opts)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=opts.test_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=opts.n_cpu
    )

    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Test dataloader batches: {len(test_dataloader)}")

    if not os.path.exists(opts.test_output_dir):
        os.makedirs(opts.test_output_dir)

    test_batch(opts, model, test_dataloader, opts.test_output_dir)

    if hasattr(opts, 'single_test_ir') and hasattr(opts, 'single_test_vi') and opts.single_test_ir and opts.single_test_vi:
        image_name = os.path.splitext(os.path.basename(opts.single_test_ir))[0]
        test_single_image(opts, model, opts.single_test_ir, opts.single_test_vi,
                         opts.test_output_dir, image_name)


if __name__ == "__main__":
    torch.backends.cudnn.enabled = False

    parser = argparse.ArgumentParser(description='Test Configuration')

    # 测试模式配置
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--test_batch_size', type=int, default=1, help='Batch size for testing')
    parser.add_argument('--test_output_dir', type=str, default="./test_results", help='Output directory for test results')

    # 测试数据路径
    parser.add_argument('--test_low_ir', type=str, default="", help='Test IR low quality images')
    parser.add_argument('--test_low_vi', type=str, default="", help='Test VI low quality images')
    parser.add_argument('--test_high_ir', type=str, default="", help='Test IR high quality images (optional)')
    parser.add_argument('--test_high_vi', type=str, default="", help='Test VI high quality images (optional)')

    # 单张图像测试
    parser.add_argument('--single_test_ir', type=str, default="", help='Single IR image path for testing')
    parser.add_argument('--single_test_vi', type=str, default="", help='Single VI image path for testing')

    # 测试选项
    parser.add_argument('--save_all_iterations', action='store_true', default=False, help='Save all iteration results')
    parser.add_argument('--resize_test', action='store_true', default=False, help='Resize test images')
    parser.add_argument('--test_size', type=int, default=256, help='Size for test images if resizing')

    # Use the checkpoint round count. Keep legacy flags for compatibility.
    parser.add_argument('--round', type=int, default=4, help='Number of iterations')
    parser.add_argument('--gammai', type=float, default=1e-1)
    parser.add_argument('--gammav', type=float, default=3e-1)
    parser.add_argument('--betai', type=float, default=5e-1)
    parser.add_argument('--betav', type=float, default=5e-1)
    parser.add_argument('--lamda', type=float, default=1e-2)
    parser.add_argument('--Roffset', type=float, default=0.0)
    parser.add_argument('--Loffset', type=float, default=0.0)
    parser.add_argument('--gamma_offset', type=float, default=5e-2)
    parser.add_argument('--beta_offset', type=float, default=2e-2)

    # 模型配置
    parser.add_argument('--R_model', type=str, default="naive")
    parser.add_argument('--L_model', type=str, default="naive")
    parser.add_argument('--init', type=str, default="normal")
    parser.add_argument('--concat_L', action='store_true', default=True)

    # 系统配置
    parser.add_argument('--n_cpu', type=int, default=1)
    parser.add_argument('--gpu_id', type=str, default="4")

    opts = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id

    print("Test Configuration:")
    for k, v in vars(opts).items():
        print(f"  {k}: {v}")

    model = load_test_model(opts, opts.model_path)
    if model is None:
        exit(1)

    run_test(opts, model)
