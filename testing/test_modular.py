import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image
from torchvision import transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm
import os
import sys
import argparse
import random
import json
import numpy as np
from PIL import Image

# Setup paths to ensure importing from local model directory
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from model import ModularUNet, ModularGaussianDiffusion

class TestDataset(Dataset):
    """Dataset for loading hazy images for evaluation."""
    def __init__(self, hazy_dir, image_size=None):
        self.hazy_dir = hazy_dir
        self.image_size = image_size
        self.hazy_files = sorted([
            f for f in os.listdir(hazy_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.hazy_files)

    def __getitem__(self, idx):
        hazy_name = self.hazy_files[idx]
        hazy_path = os.path.join(self.hazy_dir, hazy_name)
        hazy_img = Image.open(hazy_path).convert('RGB')
        
        # Test images should maintain their original resolution; optional resizing can be applied
        if self.image_size is not None:
            hazy_img = hazy_img.resize((self.image_size, self.image_size), Image.BILINEAR)
            
        hazy_tensor = self.transform(hazy_img)
        return {'hazy': hazy_tensor, 'filename': hazy_name}


class DehazeEvaluator:
    """Evaluates dehazing outputs against ground truth using standard and deep-learning perceptual metrics."""
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.psnr = None
        self.ssim = None
        self.lpips = None
        self.dists = None
        
        try:
            import pyiqa
            print("Loading evaluation metrics via PyIQA...")
            self.psnr = pyiqa.create_metric('psnr', device=self.device)
            self.ssim = pyiqa.create_metric('ssim', device=self.device)
            try:
                self.lpips = pyiqa.create_metric('lpips', device=self.device)
            except Exception as e:
                print(f"Warning: Failed to load LPIPS metric (could be due to network issue for downloading weights): {e}")
            try:
                self.dists = pyiqa.create_metric('dists', device=self.device)
            except Exception as e:
                print(f"Warning: Failed to load DISTS metric: {e}")
            print("Evaluation metrics initialized.")
        except ImportError:
            print("Warning: 'pyiqa' is not installed. Full academic metrics evaluation will be skipped.")

    def find_gt_file(self, pred_filename, gt_dir):
        """Matches prediction filename with ground-truth images across datasets (SOTS, ITS, NH-Haze, etc.)"""
        # 1. Exact match
        gt_path = os.path.join(gt_dir, pred_filename)
        if os.path.exists(gt_path):
            return gt_path

        # 2. Base prefix match (e.g. 0001_1.png -> 0001.png)
        base_name = os.path.splitext(pred_filename)[0].split('_')[0]
        for ext in ['.png', '.jpg', '.jpeg']:
            gt_path = os.path.join(gt_dir, base_name + ext)
            if os.path.exists(gt_path):
                return gt_path
            
        # 3. Tag replacement (e.g. 01_hazy.png -> 01_GT.png)
        hazy_prefix = os.path.splitext(pred_filename)[0]
        if 'hazy' in hazy_prefix:
            for suffix in ['.png', '.jpg', '.jpeg']:
                for gt_tag in ['GT', 'gt', 'clear', 'target']:
                    gt_f = hazy_prefix.replace('hazy', gt_tag) + suffix
                    gt_path = os.path.join(gt_dir, gt_f)
                    if os.path.exists(gt_path):
                        return gt_path

        # 4. Fuzzy prefix match in folder
        try:
            for f in os.listdir(gt_dir):
                if f.startswith(base_name) and ('gt' in f.lower() or 'clear' in f.lower() or f.startswith(base_name + '.')):
                    return os.path.join(gt_dir, f)
        except Exception:
            pass

        return None

    def evaluate_single(self, pred_path, gt_path):
        pred_img = Image.open(pred_path).convert('RGB')
        gt_img = Image.open(gt_path).convert('RGB')

        # Handle size mismatches by center-cropping to the minimal intersection size
        if pred_img.size != gt_img.size:
            min_w = min(pred_img.width, gt_img.width)
            min_h = min(pred_img.height, gt_img.height)
            
            left_gt = (gt_img.width - min_w) // 2
            top_gt = (gt_img.height - min_h) // 2
            gt_img = gt_img.crop((left_gt, top_gt, left_gt + min_w, top_gt + min_h))
            
            left_pred = (pred_img.width - min_w) // 2
            top_pred = (pred_img.height - min_h) // 2
            pred_img = pred_img.crop((left_pred, top_pred, left_pred + min_w, top_pred + min_h))

        transform = transforms.ToTensor()
        pred_tensor = transform(pred_img).unsqueeze(0).to(self.device)
        gt_tensor = transform(gt_img).unsqueeze(0).to(self.device)

        results = {}
        with torch.no_grad():
            if self.psnr is not None:
                results['PSNR'] = self.psnr(pred_tensor, gt_tensor).item()
            if self.ssim is not None:
                results['SSIM'] = self.ssim(pred_tensor, gt_tensor).item()
            if self.lpips is not None:
                try:
                    results['LPIPS'] = self.lpips(pred_tensor, gt_tensor).item()
                except Exception:
                    pass
            if self.dists is not None:
                try:
                    results['DISTS'] = self.dists(pred_tensor, gt_tensor).item()
                except Exception:
                    pass
        return results

    def evaluate_folder(self, pred_dir, gt_dir, save_path):
        if self.psnr is None and self.ssim is None:
            print("Metrics evaluator not fully loaded. Skipping evaluation.")
            return None

        pred_files = sorted([
            f for f in os.listdir(pred_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        
        all_results = {}
        
        print(f"Starting evaluation of {len(pred_files)} images...")
        matched_count = 0

        for pred_file in tqdm(pred_files, desc="Evaluation"):
            pred_path = os.path.join(pred_dir, pred_file)
            gt_path = self.find_gt_file(pred_file, gt_dir)

            if not gt_path:
                continue

            results = self.evaluate_single(pred_path, gt_path)
            if not results:
                continue

            matched_count += 1
            all_results[pred_file] = results

        if matched_count == 0:
            print("No matching ground-truth files found in gt_dir. Skipping metric calculation.")
            return None

        # Compute averages
        metrics_keys = list(all_results[list(all_results.keys())[0]].keys())
        avg_results = {}
        for k in metrics_keys:
            vals = [res[k] for res in all_results.values() if k in res]
            if vals:
                avg_results[k] = np.mean(vals)

        print("\n" + "="*50)
        print("Average Metrics Results:")
        print("="*50)
        for metric, value in avg_results.items():
            direction = "↑" if metric in ['PSNR', 'SSIM'] else "↓"
            print(f"{metric:12s} {direction}: {value:.4f}")
        print("="*50)

        output = {
            'average': avg_results,
            'per_image': all_results
        }
        
        with open(save_path, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"Metrics successfully exported to: {save_path}\n")
        return avg_results


def set_seed(seed=42):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test(args):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model checkpoint
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Checkpoint not found at: {args.model_path}")
        
    checkpoint = torch.load(args.model_path, map_location=device)
    config = checkpoint.get('config', {})

    print("\n=== Model Configuration ===")
    print(f"Fog Estimation   : {'Enabled' if config.get('use_fog_estimation', False) else 'Disabled'}")
    print(f"Mamba Branch     : {'Enabled' if config.get('use_mamba', False) else 'Disabled'}")
    print(f"CAB Branch       : {'Enabled' if config.get('use_cab', False) else 'Disabled'}")
    print(f"Gated Fusion     : {'Enabled' if config.get('use_fusion', False) else 'Disabled'}")
    print(f"Adaptive Sampler : {'Enabled' if config.get('use_adaptive_sampling', False) else 'Disabled'}")
    print("===========================\n")

    # Initialize testing dataset
    test_dataset = TestDataset(
        hazy_dir=args.hazy_dir,
        image_size=args.image_size
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0 if sys.platform.startswith('win') else 4
    )
    print(f"Dataset Size: {len(test_dataset)}")

    # Construct the networks
    unet = ModularUNet(
        image_channels=3,
        time_emb_dim=32,
        use_fog_estimation=config.get('use_fog_estimation', False),
        enable_mamba=config.get('use_mamba', False),
        enable_cab=config.get('use_cab', False),
        enable_fusion=config.get('use_fusion', False)
    )

    diffusion = ModularGaussianDiffusion(
        unet,
        timesteps=1000,
        use_adaptive_sampling=config.get('use_adaptive_sampling', False)
    )
    
    # Load state dict
    diffusion.load_state_dict(checkpoint['model_state_dict'])
    diffusion = diffusion.to(device)
    diffusion.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    processed_count = 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Dehazing"):
            if args.num_images is not None and processed_count >= args.num_images:
                break
                
            hazy = batch['hazy'].to(device)
            filenames = batch['filename']
            
            # Check if all files in the current batch have already been processed
            all_exist = all(os.path.exists(os.path.join(args.output_dir, f)) for f in filenames)
            if all_exist:
                processed_count += len(filenames)
                continue

            # Handle dynamic UNet padding to align dimensions to multiples of 16
            _, _, h, w = hazy.shape
            pad_h = (16 - h % 16) % 16
            pad_w = (16 - w % 16) % 16
            
            if pad_h > 0 or pad_w > 0:
                hazy = F.pad(hazy, (0, pad_w, 0, pad_h), mode='reflect')

            # Run inference (disable mixed precision as Mamba state matrices can overflow in float16)
            inf_steps = args.inference_steps
            if inf_steps is None and not config.get('use_adaptive_sampling', False):
                inf_steps = 50  # default acceleration steps if adaptive sampling is disabled

            clear = diffusion.sample(
                condition=hazy,
                shape=hazy.shape,
                adaptive_steps=inf_steps
            )
            
            clear = clear.float()

            # Crop padded areas back to original image shape
            if pad_h > 0 or pad_w > 0:
                clear = clear[:, :, :h, :w]

            # Denormalize to [0, 1] range
            clear = (clear + 1) / 2
            clear = torch.clamp(clear, 0, 1)
            
            # Save batch results
            for i in range(hazy.shape[0]):
                save_path = os.path.join(args.output_dir, filenames[i])
                save_image(clear[i], save_path)
                
            processed_count += len(filenames)

    print(f"Dehazing completed! Results saved to: {args.output_dir}")

    # Evaluate metrics if ground-truth directory is provided
    if args.gt_dir is not None:
        evaluator = DehazeEvaluator(device=device)
        metrics_save_path = os.path.join(args.output_dir, 'final_metrics_500.json')
        evaluator.evaluate_folder(
            pred_dir=args.output_dir,
            gt_dir=args.gt_dir,
            save_path=metrics_save_path
        )


if __name__ == "__main__":
    import torch.nn.functional as F
    
    parser = argparse.ArgumentParser(description='Inference and Evaluation Pipeline')
    parser.add_argument('--model_path', type=str, required=True, help='Path to pre-trained model checkpoint (.pt)')
    parser.add_argument('--hazy_dir', type=str, required=True, help='Directory of input hazy images')
    parser.add_argument('--gt_dir', type=str, default=None, help='Directory of ground truth images (optional)')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save output dehazed images')
    parser.add_argument('--image_size', type=int, default=None, help='Optional resize shape (None defaults to original resolution)')
    parser.add_argument('--inference_steps', type=int, default=None, help='DDIM sampling steps (None defaults to adaptive/50 steps)')
    parser.add_argument('--num_images', type=int, default=None, help='Limit the number of images to test')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for inference')

    args = parser.parse_args()
    test(args)
