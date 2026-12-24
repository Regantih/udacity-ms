"""
visualize.py
------------
Visualization utilities for MNIST batches, training curves, per-class digit grids,
latent space walks, Real vs cGAN vs Diffusion comparisons, 4-digit CAPTCHA composites,
and FID-vs-timesteps plots.
"""

import os
import math
import numpy as np
import torch
import matplotlib.pyplot as plt


def _to_display(img):
    """Converts a single (1, H, W) or (H, W) tensor in [-1, 1] to numpy [0, 1]."""
    arr = img.detach().cpu().float().squeeze().numpy()
    if arr.min() < 0.0:
        arr = (arr + 1.0) / 2.0
    return np.clip(arr, 0.0, 1.0)


def _maybe_save(fig, save_path):
    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def show_batch(images, labels, n=16, title=None, save_path=None):
    """Visualizes a square grid of up to n MNIST images with digit labels."""
    n = min(n, len(images))
    grid_size = int(math.ceil(n ** 0.5))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 1.4, grid_size * 1.5))
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(_to_display(images[i]), cmap="gray", vmin=0, vmax=1)
            lbl = labels[i].item() if hasattr(labels[i], "item") else labels[i]
            ax.set_title(f"Label: {lbl}", fontsize=9)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)


def plot_training_curves(losses_dict, title="Training Loss", xlabel="Epoch", ylabel="Loss", save_path=None):
    """Plots one or more named loss curves across epochs."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, vals in losses_dict.items():
        ax.plot(range(1, len(vals) + 1), vals, marker="o", markersize=3, linewidth=2, label=name)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)


def plot_per_class_grid(imgs, labels, n_classes=10, n_per_class=8, title="Generated Digits per Class (0-9)", save_path=None):
    """Displays an (n_classes x n_per_class) grid showing multiple diverse samples per digit."""
    labels_cpu = labels.detach().cpu()
    fig, axes = plt.subplots(n_classes, n_per_class, figsize=(n_per_class * 1.1, n_classes * 1.1))
    for c in range(n_classes):
        idxs = (labels_cpu == c).nonzero(as_tuple=True)[0]
        for j in range(n_per_class):
            ax = axes[c, j]
            if j < len(idxs):
                ax.imshow(_to_display(imgs[idxs[j]]), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if j == 0:
                ax.set_ylabel(f"{c}", fontsize=11, fontweight="bold", rotation=0, labelpad=12)
                ax.yaxis.set_visible(True)
                ax.set_xticks([])
                ax.set_yticks([])
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)


@torch.no_grad()
def plot_latent_walk(generator, z_dim=100, device="cpu", digits=(0, 3, 7, 8), steps=10, seed=42, save_path=None):
    """
    Stand-out visualization: smooth latent-space interpolation (z_start -> z_end)
    for selected digit classes, demonstrating continuous style morphing without mode collapse.
    """
    generator.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    alphas = torch.linspace(0.0, 1.0, steps, device=device)

    fig, axes = plt.subplots(len(digits), steps, figsize=(steps * 1.1, len(digits) * 1.2))
    if len(digits) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, digit in enumerate(digits):
        z1 = torch.randn(1, z_dim, device=device, generator=g)
        z2 = torch.randn(1, z_dim, device=device, generator=g)
        zs = torch.cat([(1.0 - a) * z1 + a * z2 for a in alphas], dim=0)
        ys = torch.full((steps,), digit, dtype=torch.long, device=device)
        imgs = generator(zs, ys).cpu()

        for col in range(steps):
            ax = axes[row, col]
            ax.imshow(_to_display(imgs[col]), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if row == 0:
                ax.set_title(f"a={alphas[col].item():.1f}", fontsize=8)
        axes[row, 0].set_title(f"Digit {digit}", fontsize=9, fontweight="bold")

    fig.suptitle("cGAN Latent Space Walk (Intra-Class Style Interpolation)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)


def plot_forward_diffusion_process(sample_img, timesteps=200, schedule="cosine", steps_to_show=(0, 25, 50, 100, 150, 199), save_path=None):
    """Visualizes progressive forward noising q(x_t | x_0) across diffusion timesteps."""
    from training.train_diffusion import get_beta_schedule, q_sample

    betas = get_beta_schedule(timesteps, schedule=schedule)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)

    x0 = sample_img.detach().cpu().unsqueeze(0) if sample_img.dim() == 3 else sample_img.detach().cpu()
    fig, axes = plt.subplots(1, len(steps_to_show), figsize=(len(steps_to_show) * 1.8, 2.2))
    torch.manual_seed(42)
    fixed_noise = torch.randn_like(x0)

    for idx, step in enumerate(steps_to_show):
        step = min(step, timesteps - 1)
        t = torch.tensor([step], dtype=torch.long)
        noisy, _ = q_sample(x0, t, alphas_cumprod, noise=fixed_noise)
        axes[idx].imshow(_to_display(noisy[0]), cmap="gray", vmin=0, vmax=1)
        axes[idx].set_title(f"t = {step}", fontsize=10)
        axes[idx].axis("off")

    fig.suptitle(f"Forward Diffusion Process ({schedule.capitalize()} Schedule, T={timesteps})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)


def plot_real_cgan_diffusion(real_imgs, cgan_imgs, diff_imgs, n_classes=10, save_path=None):
    """Side-by-side 3 x n_classes visual comparison between Ground Truth, cGAN, and Diffusion."""
    fig, axs = plt.subplots(3, n_classes, figsize=(13, 4.4))
    fig.suptitle("Comparison: Real MNIST vs Conditional GAN vs Conditional Diffusion", fontsize=14, fontweight="bold")

    row_titles = ["Ground Truth", "cGAN", "Diffusion"]
    row_colors = ["#1b7837", "#1f77b4", "#d95f02"]

    for row_idx, row_imgs in enumerate([real_imgs, cgan_imgs, diff_imgs]):
        for i in range(n_classes):
            axs[row_idx, i].imshow(_to_display(row_imgs[i]), cmap="gray", vmin=0, vmax=1)
            axs[row_idx, i].axis("off")
            if row_idx == 0:
                axs[row_idx, i].set_title(f"Digit {i}", fontsize=9, fontweight="bold", pad=4)

    for idx, (title, color) in enumerate(zip(row_titles, row_colors)):
        fig.text(
            0.015, 0.77 - idx * 0.295, title,
            fontsize=11, color=color, fontweight="bold", va="center",
        )

    plt.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.04, hspace=0.18, wspace=0.08)
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)


def generate_captcha_strip(digit_imgs, spacing=2, jitter=True, add_noise=0.06, seed=42):
    """
    Composes a sequence of 28x28 digit tensors into a realistic 4-digit CAPTCHA image
    with slight vertical jitter, variable kerning, and subtle background clutter.
    """
    rng = np.random.default_rng(seed)
    digits = [_to_display(img) for img in digit_imgs]
    h, w = digits[0].shape
    canvas_h = h + 10
    canvas_w = len(digits) * (w + spacing) + 8
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    x_cursor = 4
    for d in digits:
        y_off = int(rng.integers(2, 9)) if jitter else 5
        canvas[y_off:y_off + h, x_cursor:x_cursor + w] = np.maximum(
            canvas[y_off:y_off + h, x_cursor:x_cursor + w], d
        )
        x_cursor += w + spacing

    if add_noise > 0:
        canvas = canvas + rng.normal(0.0, add_noise, size=canvas.shape).astype(np.float32)
        # Add 2 faint anti-OCR distraction lines
        for _ in range(2):
            y0, y1 = rng.integers(4, canvas_h - 4, size=2)
            xs = np.arange(canvas_w)
            ys = np.clip(np.round(np.linspace(y0, y1, canvas_w)).astype(int), 0, canvas_h - 1)
            canvas[ys, xs] = np.maximum(canvas[ys, xs], 0.35)

    return np.clip(canvas, 0.0, 1.0)


@torch.no_grad()
def plot_captcha_showcase(
    cgan_gen,
    diff_model,
    device="cpu",
    z_dim=100,
    timesteps=200,
    schedule="cosine",
    codes=("4829", "7035", "1962", "5380"),
    save_path=None,
):
    """
    Stand-out visualization: Generates 4-digit synthetic CAPTCHA composites from
    both cGAN and Conditional Diffusion for the same target codes.
    """
    from training.train_diffusion import sample_images

    cgan_gen.eval()
    diff_model.eval()

    fig, axes = plt.subplots(len(codes), 2, figsize=(9, len(codes) * 1.6))
    if len(codes) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, code in enumerate(codes):
        lbls = torch.tensor([int(ch) for ch in code], dtype=torch.long)

        z = torch.randn(len(lbls), z_dim, device=device)
        cgan_digits = cgan_gen(z, lbls.to(device)).cpu()
        diff_digits, _ = sample_images(
            diff_model, device=device, num_samples=len(lbls),
            class_labels=lbls, timesteps=timesteps, schedule=schedule,
        )

        cgan_strip = generate_captcha_strip(cgan_digits, seed=100 + row)
        diff_strip = generate_captcha_strip(diff_digits, seed=200 + row)

        axes[row, 0].imshow(cgan_strip, cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"cGAN CAPTCHA  (Target: {code})", fontsize=10)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(diff_strip, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"Diffusion CAPTCHA  (Target: {code})", fontsize=10)
        axes[row, 1].axis("off")

    fig.suptitle("4-Digit Synthetic CAPTCHA Composites: cGAN vs Conditional Diffusion", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)


def plot_fid_vs_timesteps(steps_list, fid_scores, cgan_fid=None, save_path=None):
    """
    Stand-out visualization: Plots Diffusion FID as a function of reverse sampling
    steps T, with an optional dashed reference line for cGAN FID.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(steps_list, fid_scores, marker="o", linewidth=2.2, markersize=7, color="#d95f02", label="Conditional Diffusion (FID vs Sampling Steps)")
    for x, y in zip(steps_list, fid_scores):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    if cgan_fid is not None:
        ax.axhline(cgan_fid, linestyle="--", linewidth=1.8, color="#1f77b4", label=f"cGAN Baseline (1-step, FID={cgan_fid:.1f})")

    ax.set_title("Diffusion Quality vs Sampling Steps (FID vs T)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Reverse Sampling Steps (T)")
    ax.set_ylabel("FID (Lower is Better)")
    ax.set_xticks(steps_list)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    plt.close(fig)
