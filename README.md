# Haze-Aware Adaptive Diffusion Dehazing Model (JRTIP Submission)

This repository contains the official PyTorch implementation of the inference pipeline for the paper: **"Haze-Aware Adaptive Diffusion Dehazing Model"**.

## Directory Structure

To run the evaluation, please download the pre-trained weights from [Anonymous Cloud Storage Link (Google Drive / OneDrive)] and organize the files as follows:

```text
project/
├── model/
│   ├── __init__.py
│   ├── mamba_block.py
│   └── dual_branch_fusion.py
├── testing/
│   └── test_modular.py
├── checkpoints/
│   └── best_model.pt   # Downloaded checkpoint
└── hazy_inputs/        # Put your hazy images here
```

## Setup

Create the environment and install the core dependencies:

```bash
pip install -r requirements.txt
```

> **Note on `mamba-ssm`:** If you wish to evaluate the model using the native Mamba architecture on GPU, please ensure that you install the `mamba-ssm` library according to your local CUDA environment. If `mamba-ssm` is not installed, the pipeline will automatically fall back to a dummy convolutional model to allow standard code dry-runs and evaluation on non-Linux/non-GPU environments.

## Evaluation

Run the following script to perform difficulty-adaptive single-image or batch testing. 

To perform basic inference (saving dehazed images):
```bash
python testing/test_modular.py --model_path checkpoints/best_model.pt --hazy_dir hazy_inputs/ --output_dir test_out/
```

To run inference and compute full academic metrics (PSNR, SSIM, LPIPS, DISTS) compared against Ground Truth:
```bash
python testing/test_modular.py --model_path checkpoints/best_model.pt --hazy_dir hazy_inputs/ --gt_dir ground_truth_inputs/ --output_dir test_out/
```

After metrics evaluation, the script will automatically output a `final_metrics_500.json` file inside the target `--output_dir`.
