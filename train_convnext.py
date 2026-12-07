"""
Train a single ConvNeXt-Small model for 98-class mineral image classification.

Supports either:
  1. A local ImageFolder directory (--data-dir path/to/dataset)
  2. A Hugging Face dataset (--hf-dataset dataset_name)

Saves:
  - models/convnext_small_98class.pth
  - models/convnext_classes.json
  - models/convnext_metrics.json
"""

import argparse
import json
import os
import time
from pathlib import Path

from PIL import ImageFile
import timm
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


def build_transforms(img_size: int = 224):
    """Build mineral-safe train/val transforms (avoid heavy hue shifts)."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


def load_datasets(args, train_tf, val_tf):
    """Load train and validation datasets from local folder or Hugging Face."""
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
        class_names = list(feat.names)
        label_to_idx = None
    else:
        class_names = sorted({str(x) for x in train_split[label_col]})
        label_to_idx = {name: i for i, name in enumerate(class_names)}

    if "validation" in ds:
        val_split = ds["validation"]
    elif "test" in ds:
        val_split = ds["test"]
    else:
        split = train_split.train_test_split(test_size=args.val_split, stratify_by_column=label_col, seed=42)
        train_split, val_split = split["train"], split["test"]

    test_ds = (
        HFImageDataset(ds["test"], label_col=label_col, label_to_idx=label_to_idx, transform=val_tf)
        if "test" in ds and "validation" in ds
        else None
    )

    return (
        HFImageDataset(train_split, label_col=label_col, label_to_idx=label_to_idx, transform=train_tf),
        HFImageDataset(val_split, label_col=label_col, label_to_idx=label_to_idx, transform=val_tf),
        test_ds,
        class_names,
    )


def evaluate(model, loader, device):
    """Compute top-1 accuracy on validation loader."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="Train ConvNeXt-Small for 98-class mineral classification.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to ImageFolder dataset directory.")
    parser.add_argument("--hf-dataset", type=str, default="Nech-C/mineralimage5K-98", help="Hugging Face dataset ID.")
    parser.add_argument("--model-name", type=str, default="convnext_small.fb_in22k_ft_in1k", help="timm model name.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate.")
    parser.add_argument("--val-split", type=float, default=0.15, help="Validation split fraction if no val split exists.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image resolution.")
    parser.add_argument("--num-workers", type=int, default=min(2, os.cpu_count() or 1), help="DataLoader worker count.")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory to save model artifacts.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"Using device: {device} | Model: {args.model_name}")

    train_tf, val_tf = build_transforms(args.img_size)
    train_ds, val_ds, test_ds, class_names = load_datasets(args, train_tf, val_tf)
    num_classes = len(class_names)
    print(f"Loaded {len(train_ds)} train / {len(val_ds)} val images across {num_classes} classes.")

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": use_cuda,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs) if test_ds is not None else None

    model = timm.create_model(args.model_name, pretrained=True, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(Path(args.output_dir) / "convnext_classes.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    ckpt_path = Path(args.output_dir) / "convnext_small_98class.pth"
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        iterator = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs}", leave=False) if tqdm else train_loader
        for images, labels in iterator:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                ctx = torch.amp.autocast("cuda", enabled=use_cuda)
            else:
                ctx = torch.cuda.amp.autocast(enabled=use_cuda)
            with ctx:
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / max(len(train_ds), 1)
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc * 100:.2f}%")

        if val_acc > best_acc:
            best_acc = float(val_acc)
            torch.save({
                "model_name": str(args.model_name),
                "num_classes": int(num_classes),
                "img_size": int(args.img_size),
                "state_dict": model.state_dict(),
                "val_acc": float(best_acc),
            }, ckpt_path)

    elapsed = time.time() - start_time
    metrics = {
        "Model": "ConvNeXt-Small",
        "Backbone": args.model_name,
        "Num Classes": num_classes,
        "Accuracy": round(best_acc, 4),
        "Train Time (s)": round(elapsed, 2),
    }

    if test_loader is not None and ckpt_path.exists():
        best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["state_dict"])
        test_acc = evaluate(model, test_loader, device)
        metrics["Test Accuracy"] = round(float(test_acc), 4)
        print(f"Test Accuracy (best checkpoint): {test_acc * 100:.2f}%")

    with open(Path(args.output_dir) / "convnext_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Done! Best Val Accuracy: {best_acc * 100:.2f}% | Saved to {ckpt_path}")


if __name__ == "__main__":
    main()
