from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NOISE_LEVELS = ["control", "1", "2", "3", "4"] #during training make sure root of project has a folder called images with subfolders for each diesease, and each diesease folder has subfolders for control, 1, 2, 3, 4 noise levels.


def collect_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


class OctSampleDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_idx = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), label_idx


def build_resnet18(num_classes: int, device: torch.device, freeze_backbone: bool = False):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def extract_penultimate_features(model: nn.Module, loader: DataLoader, device: torch.device):
    feats = []
    hook_out = []

    def hook_fn(_, __, output):
        hook_out.append(output.flatten(1).detach().cpu())

    handle = model.avgpool.register_forward_hook(hook_fn)
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            _ = model(x)
            feats.append(nn.functional.normalize(hook_out.pop(), dim=1))
    handle.remove()
    if not feats:
        return torch.empty((0, 512))
    return torch.cat(feats, dim=0)


def train_and_evaluate(
    images_root: Path,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 3e-4,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocess = models.ResNet18_Weights.DEFAULT.transforms()

    class_dirs = sorted(
        [d for d in images_root.iterdir() if d.is_dir()],
        key=lambda p: (0 if p.name.upper() == "NORMAL" else 1, p.name.lower()),
    )
    if len(class_dirs) < 2:
        raise RuntimeError(f"Expected at least 2 class folders inside {images_root}")

    classes = [d.name for d in class_dirs]
    class_to_idx = {name: i for i, name in enumerate(classes)}
    print(f"Classes ({len(classes)}): {classes} | Device: {device}")

    train_samples = []
    clean_eval_samples = []

    for c_dir in class_dirs:
        c_idx = class_to_idx[c_dir.name]
        clean_files = collect_images(c_dir / "control")
        if len(clean_files) < 2:
            raise RuntimeError(f"Need at least 2 images in {c_dir / 'control'}")
        shuffled = clean_files.copy()
        rng.shuffle(shuffled)
        split_at = max(1, int(len(shuffled) * val_ratio))
        clean_eval_samples.extend((p, c_idx) for p in shuffled[:split_at])
        train_samples.extend((p, c_idx) for p in shuffled[split_at:])

    train_ds = OctSampleDataset(train_samples, preprocess)
    clean_eval_ds = OctSampleDataset(clean_eval_samples, preprocess)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    clean_eval_loader = DataLoader(clean_eval_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = build_resnet18(num_classes=len(classes), device=device, freeze_backbone=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in clean_eval_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = 100.0 * correct / max(total, 1)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {running_loss / max(len(train_loader), 1):.4f} | "
                f"Clean Val Acc: {acc:.2f}%"
            )

    normal_train_samples = [
        (p, idx) for p, idx in train_samples if classes[idx].upper() == "NORMAL"
    ]
    normal_loader = DataLoader(
        OctSampleDataset(normal_train_samples, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )
    normal_feats = extract_penultimate_features(model, normal_loader, device)
    normal_centroid = nn.functional.normalize(normal_feats.mean(dim=0, keepdim=True), dim=1)

    print("\n--- Noise Level Evaluation ---")
    for level in NOISE_LEVELS:
        level_samples = []
        for c_dir in class_dirs:
            c_idx = class_to_idx[c_dir.name]
            if level == "control":
                eval_pool = {p for p, _ in clean_eval_samples}
                files = [p for p in collect_images(c_dir / "control") if p in eval_pool]
            else:
                files = collect_images(c_dir / level)
            level_samples.extend((p, c_idx) for p in files)

        if not level_samples:
            print(f"Noise '{level}': no images found")
            continue

        ds = OctSampleDataset(level_samples, preprocess)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

        model.eval()
        correct = 0
        total = 0
        per_class_correct = {c: 0 for c in classes}
        per_class_total = {c: 0 for c in classes}

        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                for gt, pr in zip(y.cpu().tolist(), preds.cpu().tolist()):
                    cname = classes[gt]
                    per_class_total[cname] += 1
                    if gt == pr:
                        per_class_correct[cname] += 1

        feats = extract_penultimate_features(model, loader, device)
        cosine_dist = (1.0 - (feats @ normal_centroid.T).squeeze(1)).numpy()
        overall_acc = 100.0 * correct / max(total, 1)

        breakdown = ", ".join(
            f"{c}: {100.0 * per_class_correct[c] / max(per_class_total[c], 1):.1f}%"
            for c in classes
        )
        print(
            f"Level '{level:7s}' (n={total:3d}) | "
            f"Acc: {overall_acc:6.2f}% | "
            f"Mean Cosine Dist to NORMAL/control: {np.mean(cosine_dist):.4f} | "
            f"[{breakdown}]"
        )


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    images_dir = base_dir / "images"
    train_and_evaluate(images_root=images_dir, epochs=15, batch_size=32, lr=3e-4)