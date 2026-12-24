"""
metrics.py
----------
Quantitative evaluation utilities for generative handwriting models:
  - Frechet Inception Distance (FID) with TorchMetrics and Inception-v3/SciPy fallback
  - Downstream SimpleCNN classifier trained purely on synthetic data, tested on real MNIST
  - Intra-class diversity metric (mean pairwise L2 distance per digit class)
  - Balanced synthetic dataset generators for cGAN and Diffusion models
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def _frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Computes Frechet distance between two multivariate Gaussians."""
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


def _to_rgb_01(imgs):
    """Converts (N, 1, H, W) images in [-1, 1] to (N, 3, H, W) in [0, 1]."""
    imgs = imgs.detach().cpu().float()
    if imgs.size(1) == 1:
        imgs = imgs.repeat(1, 3, 1, 1)
    if imgs.min() < 0.0:
        imgs = (imgs + 1.0) / 2.0
    return torch.clamp(imgs, 0.0, 1.0)


@torch.no_grad()
def _extract_inception_features(imgs_rgb, device="cpu", batch_size=64, allow_fallback=True):
    """Extracts 2048-dim Inception-v3 pool3 features (or fallback conv features if offline)."""
    from torchvision.models import inception_v3, Inception_V3_Weights

    use_inception = True
    try:
        net = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
        net.fc = nn.Identity()
        net.aux_logits = False
        net = net.to(device).eval()
    except Exception as exc:
        if not allow_fallback:
            raise
        print(f"[metrics] Pretrained Inception-v3 unavailable ({exc}); using deterministic local feature fallback.")
        use_inception = False
        torch.manual_seed(0)
        net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        ).to(device).eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    feats = []
    for i in range(0, imgs_rgb.size(0), batch_size):
        batch = imgs_rgb[i:i + batch_size].to(device)
        if use_inception:
            batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
            batch = (batch - mean) / std
        out = net(batch)
        if isinstance(out, tuple):
            out = out[0]
        feats.append(out.cpu().numpy())

    return np.concatenate(feats, axis=0)


def compute_fid(real_imgs, fake_imgs, device="cpu", batch_size=128):
    """
    Computes Frechet Inception Distance (FID) between real and generated images.
    Uses TorchMetrics FrechetInceptionDistance when available, falling back cleanly
    to Inception-v3 + SciPy sqrtm.
    """
    real_rgb = _to_rgb_01(real_imgs)
    fake_rgb = _to_rgb_01(fake_imgs)

    # 1. Try TorchMetrics FID (standard on Udacity GPU workspace)
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance

        fid = FrechetInceptionDistance(normalize=True).to(device)
        fid.reset()
        for i in tqdm(range(0, real_rgb.size(0), batch_size), desc="FID real", leave=False):
            fid.update(real_rgb[i:i + batch_size].to(device), real=True)
        for i in tqdm(range(0, fake_rgb.size(0), batch_size), desc="FID fake", leave=False):
            fid.update(fake_rgb[i:i + batch_size].to(device), real=False)
        score = float(fid.compute().item())
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return score
    except Exception:
        pass

    # 2. Fallback: Inception-v3 + SciPy matrix square root
    real_feats = _extract_inception_features(real_rgb, device=device, batch_size=min(batch_size, 64))
    fake_feats = _extract_inception_features(fake_rgb, device=device, batch_size=min(batch_size, 64))

    mu1, sigma1 = np.mean(real_feats, axis=0), np.cov(real_feats, rowvar=False)
    mu2, sigma2 = np.mean(fake_feats, axis=0), np.cov(fake_feats, rowvar=False)
    return _frechet_distance(mu1, sigma1, mu2, sigma2)


class SimpleCNN(nn.Module):
    """Compact 3-block CNN classifier for downstream MNIST utility evaluation."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


def train_classifier(model, loader, device="cpu", epochs=15, lr=1e-3, max_batches=None, verbose=True):
    """Trains SimpleCNN on a (synthetic or real) DataLoader and returns (model, losses)."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch_idx, (imgs, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs)
            loss = criterion(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        losses.append(avg_loss)
        if verbose and ((epoch + 1) % max(1, epochs // 5) == 0 or epoch == 0 or epoch == epochs - 1):
            print(f"  [Classifier Epoch {epoch + 1:02d}/{epochs}] loss = {avg_loss:.4f}")

    return model, losses


@torch.no_grad()
def evaluate_classifier(model, loader, device="cpu", num_classes=10, max_batches=None):
    """
    Evaluates a classifier on the real MNIST test set.
    Returns:
        tuple: (overall_accuracy, per_class_accuracy_dict)
    """
    model.eval()
    correct, total = 0, 0
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    for batch_idx, (imgs, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        for c in range(num_classes):
            mask = labels == c
            if mask.any():
                class_correct[c] += (preds[mask] == labels[mask]).sum().item()
                class_total[c] += mask.sum().item()

    overall_acc = correct / max(total, 1)
    per_class = {
        c: (class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0)
        for c in range(num_classes)
    }
    return overall_acc, per_class


def compute_intra_class_diversity(imgs, labels, num_classes=10, max_per_class=100):
    """
    Measures intra-class diversity as the mean pairwise L2 distance between
    flattened images within each digit class. Higher values (closer to real MNIST)
    indicate richer handwriting variety and less mode collapse.
    """
    imgs_flat = imgs.detach().cpu().float().view(imgs.size(0), -1)
    labels_cpu = labels.detach().cpu()
    per_class_div = {}

    for c in range(num_classes):
        subset = imgs_flat[labels_cpu == c][:max_per_class]
        if subset.size(0) < 2:
            per_class_div[c] = 0.0
            continue
        dists = torch.pdist(subset, p=2)
        per_class_div[c] = float(dists.mean().item())

    mean_div = float(np.mean(list(per_class_div.values())))
    return mean_div, per_class_div


@torch.no_grad()
def generate_balanced_cgan_samples(
    generator,
    num_per_class=200,
    z_dim=100,
    num_classes=10,
    device="cpu",
    batch_size=256,
    seed=42,
):
    """Generates a class-balanced synthetic dataset from the trained cGAN Generator."""
    generator.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    all_labels = torch.arange(num_classes, dtype=torch.long).repeat_interleave(num_per_class)
    out_imgs = []

    for start in range(0, len(all_labels), batch_size):
        batch_labels = all_labels[start:start + batch_size].to(device)
        z = torch.randn(len(batch_labels), z_dim, device=device, generator=g)
        imgs = generator(z, batch_labels).cpu()
        out_imgs.append(imgs)

    return torch.cat(out_imgs, dim=0), all_labels


@torch.no_grad()
def generate_balanced_diffusion_samples(
    model,
    num_per_class=200,
    num_classes=10,
    device="cpu",
    timesteps=200,
    schedule="cosine",
    batch_size=256,
    use_ddim=False,
    sample_steps=50,
):
    """Generates a class-balanced synthetic dataset from the trained Conditional Diffusion UNet."""
    from training.train_diffusion import sample_images, sample_images_ddim

    all_labels = torch.arange(num_classes, dtype=torch.long).repeat_interleave(num_per_class)
    if use_ddim:
        return sample_images_ddim(
            model, device=device, num_samples=len(all_labels), num_classes=num_classes,
            timesteps=timesteps, sample_steps=sample_steps, class_labels=all_labels,
            schedule=schedule, batch_size=batch_size,
        )
    return sample_images(
        model, device=device, num_samples=len(all_labels), num_classes=num_classes,
        timesteps=timesteps, class_labels=all_labels, schedule=schedule, batch_size=batch_size,
    )
