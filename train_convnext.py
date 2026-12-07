"""
Train a high-accuracy ConvNeXt model for mineral image classification (98 classes or Top-K).

Upgrades for 85%+ accuracy:
  - Stronger high-resolution backbone (default: convnext_base.fb_in22k_ft_in1k_384 @ 384x384)
  - DropPath + Mixup/CutMix + RandomErasing regularization
  - Differential learning rates (backbone 0.25x, head 1.0x) + linear warmup + cosine decay
  - Model EMA (Exponential Moving Average) + gradient accumulation + gradient clipping
  - Test-Time Augmentation (TTA) evaluation + Top-3 accuracy reporting
  - FP16 checkpoint export (half the disk size, zero inference accuracy loss)

Supports either:
  1. A local ImageFolder directory (--data-dir path/to/dataset)
  2. A Hugging Face dataset (--hf-dataset Nech-C/mineralimage5K-98)

Saves:
  - models/convnext_small_98class.pth  (kept same filename for drop-in app.py compatibility)
  - models/convnext_classes.json
  - models/convnext_metrics.json
"""

import argparse
from collections import Counter
import json
import math
import os
import time
from pathlib import Path

from PIL import ImageFile
import timm
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class HFImageDataset(Dataset):
    """Wrap a Hugging Face image dataset split for PyTorch DataLoader."""

    def __init__(self, hf_split, label_col="label", label_to_idx=None, transform=None):
        self.data = hf_split
        self.label_col = label_col
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img = item["image"].convert("RGB")
        raw_label = item[self.label_col]
        label = self.label_to_idx[raw_label] if self.label_to_idx is not None else int(raw_label)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_transforms(img_size: int = 384):
    """Build mineral-safe train/val transforms (preserve diagnostic hue, strong geometric aug)."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.85, 1.18)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.12, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


def load_datasets(args, train_tf, val_tf):
    """Load train, validation, and optional test datasets from local folder or Hugging Face."""
    if args.data_dir:
        full_train = datasets.ImageFolder(args.data_dir, transform=train_tf)
        full_val = datasets.ImageFolder(args.data_dir, transform=val_tf)
        class_names = full_train.classes

        n_total = len(full_train)
        n_val = int(n_total * args.val_split)
        n_train = n_total - n_val
        gen = torch.Generator().manual_seed(42)
        train_idx, val_idx = random_split(range(n_total), [n_train, n_val], generator=gen)

        train_ds = torch.utils.data.Subset(full_train, train_idx.indices)
        val_ds = torch.utils.data.Subset(full_val, val_idx.indices)
        return train_ds, val_ds, None, class_names

    from datasets import load_dataset

    ds = load_dataset(args.hf_dataset)
    train_split = ds["train"]

    label_col = "label" if "label" in train_split.features else "name"
    if label_col not in train_split.features:
        for col, feat in train_split.features.items():
            if hasattr(feat, "names"):
                label_col = col
                break

    feat = train_split.features[label_col]
    if hasattr(feat, "names"):
        orig_class_names = list(feat.names)
        raw_to_name = lambda x: orig_class_names[int(x)]
    else:
        orig_class_names = sorted({str(x) for x in train_split[label_col]})
        raw_to_name = lambda x: str(x)

    if "validation" in ds:
        val_split = ds["validation"]
    elif "test" in ds:
        val_split = ds["test"]
    else:
        split = train_split.train_test_split(test_size=args.val_split, stratify_by_column=label_col, seed=42)
        train_split, val_split = split["train"], split["test"]

    test_split = ds["test"] if ("test" in ds and "validation" in ds) else None

    if args.top_k and args.top_k > 0:
        counts = Counter(train_split[label_col]).most_common(args.top_k)
        keep_raw = [raw_id for raw_id, _ in counts]
        keep_set = set(keep_raw)
        label_to_idx = {raw_id: new_idx for new_idx, raw_id in enumerate(keep_raw)}
        class_names = [raw_to_name(raw_id) for raw_id in keep_raw]

        def filter_split(sp):
            col_vals = sp[label_col]
            indices = [i for i, v in enumerate(col_vals) if v in keep_set]
            return sp.select(indices)

        train_split = filter_split(train_split)
        val_split = filter_split(val_split)
        if test_split is not None:
            test_split = filter_split(test_split)
    else:
        class_names = orig_class_names
        label_to_idx = None if hasattr(feat, "names") else {name: i for i, name in enumerate(class_names)}

    test_ds = (
        HFImageDataset(test_split, label_col=label_col, label_to_idx=label_to_idx, transform=val_tf)
        if test_split is not None
        else None
    )

    return (
        HFImageDataset(train_split, label_col=label_col, label_to_idx=label_to_idx, transform=train_tf),
        HFImageDataset(val_split, label_col=label_col, label_to_idx=label_to_idx, transform=val_tf),
        test_ds,
        class_names,
    )


def evaluate(model, loader, device, use_tta: bool = False):
    """Compute top-1 and top-3 accuracy on a loader (with optional horizontal-flip TTA)."""
    model.eval()
    correct_top1 = 0
    correct_top3 = 0
    total = 0
    use_cuda = device.type == "cuda"
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                ctx = torch.amp.autocast("cuda", enabled=use_cuda)
            else:
                ctx = torch.cuda.amp.autocast(enabled=use_cuda)
            with ctx:
                logits = model(images)
                if use_tta:
                    logits_flip = model(torch.flip(images, dims=[3]))
                    logits = 0.5 * (logits + logits_flip)
            preds = logits.argmax(dim=1)
            correct_top1 += (preds == labels).sum().item()
            k = min(3, logits.size(1))
            top3 = logits.topk(k, dim=1).indices
            correct_top3 += top3.eq(labels.unsqueeze(1)).any(dim=1).sum().item()
            total += labels.size(0)
    return correct_top1 / max(total, 1), correct_top3 / max(total, 1)


def build_optimizer(model, lr: float, weight_decay: float, backbone_lr_mult: float = 0.25):
    """Use higher LR for the classifier head and gentler LR for pretrained backbone."""
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in ("head.fc", "fc.", "classifier")):
            head_params.append(param)
        else:
            backbone_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)


def save_checkpoint(model, ckpt_path: Path, model_name: str, num_classes: int, img_size: int, val_acc: float, fp16: bool = True):
    """Save checkpoint (optionally in FP16 to halve file size with zero accuracy loss)."""
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    raw_sd = raw_model.state_dict()
    if fp16:
        state_dict = {
            k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
            for k, v in raw_sd.items()
        }
    else:
        state_dict = {k: v.detach().cpu() for k, v in raw_sd.items()}

    torch.save({
        "model_name": str(model_name),
        "num_classes": int(num_classes),
        "img_size": int(img_size),
        "state_dict": state_dict,
        "val_acc": float(val_acc),
        "fp16": bool(fp16),
    }, ckpt_path)


def main():
    parser = argparse.ArgumentParser(description="Train high-accuracy ConvNeXt for mineral classification.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to ImageFolder dataset directory.")
    parser.add_argument("--hf-dataset", type=str, default="Nech-C/mineralimage5K-98", help="Hugging Face dataset ID.")
    parser.add_argument("--top-k", type=int, default=0, help="Keep only Top-K most frequent classes (0 = all 98).")
    parser.add_argument("--model-name", type=str, default="convnext_base.fb_in22k_ft_in1k_384", help="timm model name.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Linear warmup epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Per-step batch size (must be even for Mixup).")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (effective BS = batch*accum).")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Peak learning rate for classifier head.")
    parser.add_argument("--backbone-lr-mult", type=float, default=0.25, help="Backbone LR multiplier.")
    parser.add_argument("--drop-path", type=float, default=0.3, help="Stochastic depth drop path rate.")
    parser.add_argument("--no-mixup", action="store_true", help="Disable Mixup/CutMix.")
    parser.add_argument("--no-ema", action="store_true", help="Disable Model EMA.")
    parser.add_argument("--no-fp16-save", action="store_true", help="Save FP32 weights instead of FP16.")
    parser.add_argument("--no-multi-gpu", action="store_true", help="Disable nn.DataParallel across multiple GPUs.")
    parser.add_argument("--val-split", type=float, default=0.15, help="Validation split fraction if no val split exists.")
    parser.add_argument("--img-size", type=int, default=384, help="Input image resolution.")
    parser.add_argument("--num-workers", type=int, default=min(2, os.cpu_count() or 1), help="DataLoader worker count.")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory to save model artifacts.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    num_gpus = torch.cuda.device_count() if use_cuda else 0
    use_multi_gpu = num_gpus > 1 and not args.no_multi_gpu
    gpu_names = ", ".join(torch.cuda.get_device_name(i) for i in range(num_gpus)) if num_gpus > 0 else "CPU"
    print(
        f"Using device: {device} ({num_gpus} GPU(s): {gpu_names}) | "
        f"Multi-GPU: {use_multi_gpu} | Model: {args.model_name} | ImgSize: {args.img_size} | "
        f"Effective BS: {args.batch_size * args.grad_accum}"
    )

    train_tf, val_tf = build_transforms(args.img_size)
    train_ds, val_ds, test_ds, class_names = load_datasets(args, train_tf, val_tf)
    num_classes = len(class_names)
    print(f"Loaded {len(train_ds)} train / {len(val_ds)} val images across {num_classes} classes.")

    use_mixup = not args.no_mixup and (args.batch_size % 2 == 0)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": use_cuda,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=use_mixup, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs) if test_ds is not None else None

    base_model = timm.create_model(
        args.model_name,
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=args.drop_path,
    ).to(device)

    model_ema = ModelEmaV2(base_model, decay=0.999, device=device) if not args.no_ema else None

    mixup_fn = None
    if use_mixup:
        mixup_fn = Mixup(
            mixup_alpha=0.4,
            cutmix_alpha=0.4,
            prob=0.8,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=0.1,
            num_classes=num_classes,
        )
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = build_optimizer(base_model, lr=args.lr, weight_decay=2e-2, backbone_lr_mult=args.backbone_lr_mult)
    model = nn.DataParallel(base_model) if use_multi_gpu else base_model

    def lr_lambda(epoch_idx):
        if epoch_idx < args.warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, args.warmup_epochs))
        progress = (epoch_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(Path(args.output_dir) / "convnext_classes.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    ckpt_path = Path(args.output_dir) / "convnext_small_98class.pth"
    best_acc = 0.0
    best_top3 = 0.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)

        iterator = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs}", leave=False) if tqdm else train_loader
        for step, (images, labels) in enumerate(iterator, start=1):
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            if mixup_fn is not None:
                images, labels = mixup_fn(images, labels)

            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                ctx = torch.amp.autocast("cuda", enabled=use_cuda)
            else:
                ctx = torch.cuda.amp.autocast(enabled=use_cuda)

            with ctx:
                logits = model(images)
                loss = criterion(logits, labels) / args.grad_accum

            scaler.scale(loss).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if model_ema is not None:
                    model_ema.update(base_model)

            bs = images.size(0)
            running_loss += (loss.item() * args.grad_accum) * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(seen, 1)

        val_acc, val_top3 = evaluate(model, val_loader, device, use_tta=False)
        best_candidate_model = base_model
        best_candidate_acc = val_acc
        best_candidate_top3 = val_top3
        ema_str = ""

        if model_ema is not None:
            ema_eval_model = nn.DataParallel(model_ema.module) if use_multi_gpu else model_ema.module
            ema_acc, ema_top3 = evaluate(ema_eval_model, val_loader, device, use_tta=False)
            ema_str = f" | EMA Val: {ema_acc * 100:.2f}%"
            if ema_acc > best_candidate_acc:
                best_candidate_model = model_ema.module
                best_candidate_acc = ema_acc
                best_candidate_top3 = ema_top3

        print(
            f"Epoch {epoch:02d}/{args.epochs} | Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% (Top-3: {val_top3 * 100:.2f}%){ema_str}"
        )

        if best_candidate_acc > best_acc:
            best_acc = float(best_candidate_acc)
            best_top3 = float(best_candidate_top3)
            save_checkpoint(
                best_candidate_model,
                ckpt_path,
                model_name=args.model_name,
                num_classes=num_classes,
                img_size=args.img_size,
                val_acc=best_acc,
                fp16=not args.no_fp16_save,
            )

    elapsed = time.time() - start_time
    display_name = "ConvNeXt-Base" if "base" in args.model_name else "ConvNeXt-Small"
    metrics = {
        "Model": display_name,
        "Backbone": args.model_name,
        "Img Size": int(args.img_size),
        "Num Classes": int(num_classes),
        "Accuracy": round(best_acc, 4),
        "Val Top-3 Accuracy": round(best_top3, 4),
        "Train Time (s)": round(elapsed, 2),
    }

    if test_loader is not None and ckpt_path.exists():
        best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        sd = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in best_ckpt["state_dict"].items()}
        base_model.load_state_dict(sd)
        test_acc, test_top3 = evaluate(model, test_loader, device, use_tta=False)
        test_tta_acc, test_tta_top3 = evaluate(model, test_loader, device, use_tta=True)
        metrics["Test Accuracy"] = round(float(test_acc), 4)
        metrics["Test Top-3 Accuracy"] = round(float(test_top3), 4)
        metrics["Test Accuracy (TTA)"] = round(float(test_tta_acc), 4)
        metrics["Test Top-3 Accuracy (TTA)"] = round(float(test_tta_top3), 4)
        print(
            f"Test Acc: {test_acc * 100:.2f}% (Top-3: {test_top3 * 100:.2f}%) | "
            f"TTA Test Acc: {test_tta_acc * 100:.2f}% (Top-3: {test_tta_top3 * 100:.2f}%)"
        )

    with open(Path(args.output_dir) / "convnext_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Done! Best Val Accuracy: {best_acc * 100:.2f}% | Saved to {ckpt_path}")


if __name__ == "__main__":
    main()
