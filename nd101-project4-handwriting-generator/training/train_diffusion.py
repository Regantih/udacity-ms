"""
train_diffusion.py
------------------
Training loop, noise schedules (linear & cosine), forward noising (q_sample),
and reverse DDPM / strided DDIM sampling for the Conditional Diffusion Model.
"""

import math
import torch
import torch.nn.functional as F
from utils.checkpoint import save_checkpoint

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    """Standard DDPM linear variance schedule."""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    """
    Cosine noise schedule from Nichol & Dhariwal (2021), 'Improved Denoising
    Diffusion Probabilistic Models'. Preserves signal longer at early steps
    and yields sharper samples at small T.
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-4, max=0.999).float()


def get_beta_schedule(timesteps, schedule="cosine"):
    """Returns beta schedule tensor of shape (timesteps,)."""
    if schedule == "linear":
        return linear_beta_schedule(timesteps)
    elif schedule == "cosine":
        return cosine_beta_schedule(timesteps)
    else:
        raise ValueError(f"Unknown schedule '{schedule}'. Choose 'linear' or 'cosine'.")


def q_sample(x_0, t, alphas_cumprod, noise=None):
    """
    Forward diffusion process q(x_t | x_0):
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
    """
    if noise is None:
        noise = torch.randn_like(x_0)
    sqrt_alpha_bar = torch.sqrt(alphas_cumprod[t])[:, None, None, None]
    sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alphas_cumprod[t])[:, None, None, None]
    noisy_imgs = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
    return noisy_imgs, noise


@torch.no_grad()
def sample_images(
    model,
    device,
    num_samples=16,
    num_classes=10,
    img_size=(1, 28, 28),
    timesteps=200,
    class_labels=None,
    schedule="cosine",
    batch_size=256,
    clamp=True,
):
    """
    Runs the full reverse DDPM process from t = T-1 down to 0 to generate
    class-conditioned synthetic MNIST digits. Automatically chunks large
    requests into batches of size batch_size to prevent GPU OOM.
    """
    model.eval()
    betas = get_beta_schedule(timesteps, schedule=schedule).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    if class_labels is None:
        all_labels = torch.tensor(
            [i % num_classes for i in range(num_samples)], dtype=torch.long
        )
    else:
        all_labels = class_labels.detach().cpu().long()
        num_samples = len(all_labels)

    out_imgs = []
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        cur_bs = end - start
        labels = all_labels[start:end].to(device)
        imgs = torch.randn(cur_bs, *img_size, device=device)

        for t in reversed(range(timesteps)):
            t_tensor = torch.full((cur_bs,), t, device=device, dtype=torch.long)
            pred_noise = model(imgs, t_tensor, labels)

            alpha = alphas[t]
            alpha_bar = alphas_cumprod[t]
            mean = (1.0 / torch.sqrt(alpha)) * (
                imgs - ((1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)) * pred_noise
            )
            if t > 0:
                noise = torch.randn_like(imgs)
                imgs = mean + torch.sqrt(posterior_variance[t]) * noise
            else:
                imgs = mean

        if clamp:
            imgs = torch.clamp(imgs, -1.0, 1.0)
        out_imgs.append(imgs.cpu())

    return torch.cat(out_imgs, dim=0), all_labels


@torch.no_grad()
def sample_images_ddim(
    model,
    device,
    num_samples=16,
    num_classes=10,
    img_size=(1, 28, 28),
    timesteps=200,
    sample_steps=50,
    eta=0.0,
    class_labels=None,
    schedule="cosine",
    batch_size=256,
    clamp=True,
):
    """
    Strided DDIM reverse sampler (Song et al., 2020) allowing fast sampling
    with arbitrary step budgets sample_steps <= timesteps on the same trained model.
    """
    model.eval()
    betas = get_beta_schedule(timesteps, schedule=schedule).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    step_indices = torch.linspace(0, timesteps - 1, sample_steps).round().long().tolist()
    step_indices = sorted(set(step_indices), reverse=True)

    if class_labels is None:
        all_labels = torch.tensor(
            [i % num_classes for i in range(num_samples)], dtype=torch.long
        )
    else:
        all_labels = class_labels.detach().cpu().long()
        num_samples = len(all_labels)

    out_imgs = []
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        cur_bs = end - start
        labels = all_labels[start:end].to(device)
        imgs = torch.randn(cur_bs, *img_size, device=device)

        for idx, t in enumerate(step_indices):
            t_tensor = torch.full((cur_bs,), t, device=device, dtype=torch.long)
            pred_noise = model(imgs, t_tensor, labels)

            alpha_bar_t = alphas_cumprod[t]
            x0_pred = (imgs - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

            if idx == len(step_indices) - 1:
                imgs = x0_pred
            else:
                t_prev = step_indices[idx + 1]
                alpha_bar_prev = alphas_cumprod[t_prev]
                sigma = eta * torch.sqrt(
                    ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
                    * (1.0 - alpha_bar_t / alpha_bar_prev)
                )
                dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * pred_noise
                noise = torch.randn_like(imgs) if eta > 0.0 else 0.0
                imgs = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma * noise

        if clamp:
            imgs = torch.clamp(imgs, -1.0, 1.0)
        out_imgs.append(imgs.cpu())

    return torch.cat(out_imgs, dim=0), all_labels


def train_diffusion(
    model,
    dataloader,
    device,
    num_classes=10,
    timesteps=200,
    epochs=25,
    lr=2e-4,
    schedule="cosine",
    checkpoint_dir="../checkpoints",
    save_every=5,
    max_batches=None,
):
    """
    Trains the Conditional UNet denoiser using MSE noise-prediction loss.

    Returns:
        dict: {"losses": [...]} average per-epoch MSE loss.
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    betas = get_beta_schedule(timesteps, schedule=schedule).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    epoch_losses = []

    for epoch in range(epochs):
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1:02d}/{epochs}", leave=False)
        for batch_idx, (imgs, labels) in enumerate(pbar):
            if max_batches is not None and batch_idx >= max_batches:
                break

            imgs = imgs.to(device)
            labels = labels.to(device)

            t = torch.randint(0, timesteps, (imgs.size(0),), device=device).long()
            noisy_imgs, noise = q_sample(imgs, t, alphas_cumprod)

            pred_noise = model(noisy_imgs, t, labels)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        epoch_losses.append(avg_loss)
        print(f"[Epoch {epoch + 1:02d}/{epochs}] Diffusion MSE Loss: {avg_loss:.4f} (lr={scheduler.get_last_lr()[0]:.2e})")

        if save_every and (epoch + 1) % save_every == 0:
            save_checkpoint(
                model, optimizer, epoch=epoch + 1, loss=avg_loss,
                name="diffusion_unet", path=checkpoint_dir,
            )

    save_checkpoint(
        model, optimizer, epoch="final", loss=epoch_losses[-1] if epoch_losses else None,
        name="diffusion_unet", path=checkpoint_dir,
    )

    return {"losses": epoch_losses}
