# MODULE: A Mutual-Promoting Deep Unfolding Framework Towards Degradation-Robust Multi-modal Image Fusion

## Abstract

Multi-modal image fusion is crucial for comprehensive scene representation, yet real-world degradations compromise its efficacy, necessitating degradation-robust fusion paradigms. Existing degradation-robust multi-modal image fusion methods are often hindered by cascaded sub-optimal solution or black-box opacity. To address these challenges, we propose a theory-inspired mutual-promoting deep unfolding framework. It reformulates degradation-robust image fusion as a joint optimization problem, utilizing the degradation model and modality generation mechanism to explicitly model both single-task priors and cross-task dependencies. By decomposing the complex multi-task optimization problem into task-related iterative subproblems, the framework establishes a bidirectional reciprocal information flow between restoration and fusion. This process is further unfolded into a multi-stage deep neural network, where each component explicitly corresponds to a specific mathematical operation. In our framework, the fused cross-modal prior actively regularizes the ill-posed restoration, while the purified modality features continuously refine the fusion output. It ensures a transparent architecture that combines the merits of both model-based and data-driven methodologies. Extensive experiments demonstrate that our paradigm achieves state-of-the-art performance while providing superior interpretability.

![Overall architecture of MODULE showing how infrared restoration, visible restoration, and fusion interact across stages](assets/framework.png)

## Environment

Run the following commands from the repository root on a Linux machine with a CUDA-compatible NVIDIA GPU.

```bash
conda create -n module -y -c pytorch -c nvidia -c conda-forge \
  python=3.10.16 pytorch=2.5.1 torchvision=0.20.1 pytorch-cuda=12.4 \
  numpy=1.26.4 pillow=11.1.0 einops=0.8.1 tensorboard=2.19.0
conda activate module
```

## Checkpoint

Download `test.pth` from [Google Drive](https://drive.google.com/file/d/1uARdc-atUDmZMDLyveTl0X1jkj1_7TTG/view?usp=sharing) or [Baidu Netdisk](https://pan.baidu.com/s/11Fc-kBHYW7imiToDgTdHSw) (extraction code `5uue`) and save it as `./model_ckpt/test.pth`.

## Dataset preparation

Organize aligned infrared (`ir`) and visible (`vi`) images as shown below. Use identical filenames and dimensions for each scene. Prepare degraded inputs (`lq`) and their clean references (`hq`) for training and validation. Testing requires only the input pair.

```text
dataset/
├── train/
│   ├── ir_lq/
│   ├── vi_lq/
│   ├── ir_hq/
│   └── vi_hq/
├── val/
│   ├── ir_lq/
│   ├── vi_lq/
│   ├── ir_hq/
│   └── vi_hq/
└── test/
    ├── ir_lq/
    └── vi_lq/
```

Use a common image size of at least 64 × 64 for training. For validation and testing, both height and width must be divisible by 4.

## Training

```bash
python unfolding_training_my.py --gpu_id 0 \
  --patch_low_ir ./dataset/train/ir_lq --patch_low_vi ./dataset/train/vi_lq \
  --patch_high_ir ./dataset/train/ir_hq --patch_high_vi ./dataset/train/vi_hq \
  --eval_low_ir ./dataset/val/ir_lq --eval_low_vi ./dataset/val/vi_lq \
  --eval_high_ir ./dataset/val/ir_hq --eval_high_vi ./dataset/val/vi_hq \
  --batch_size 24 --size 64 --epoch 1200 --round 4 \
  --gammai 0.3 --gammav 0.5 --betai 0.3 --betav 0.5 \
  --unfolding_model_dir ./model_ckpt/train
```

## Testing

```bash
python mytest_2.py --gpu_id 0 --round 4 \
  --model_path ./model_ckpt/test.pth \
  --test_low_ir ./dataset/test/ir_lq --test_low_vi ./dataset/test/vi_lq \
  --test_output_dir ./test_results
```

Find fused images in `test_results/fusion/` and restored infrared and visible images in `test_results/zi/` and `test_results/zv/`, respectively.
