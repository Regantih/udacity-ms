"""
train_cgan.py
-------------
Reusable adversarial training loop for Conditional GAN (cGAN) experiments.
"""

import torch
from utils.checkpoint import save_checkpoint


def train_cgan(
    generator,
    discriminator,
    dataloader,
    optimizer_G,
    optimizer_D,
    criterion,
    device,
    z_dim=100,
    num_classes=10,
    epochs=40,
    checkpoint_dir="../checkpoints",
    save_every=10,
    label_smoothing=0.9,
    max_batches=None,
):
    """
    Trains a Conditional GAN using alternating Discriminator and Generator updates.

    Returns:
        dict: {"d_losses": [...], "g_losses": [...]} average per-epoch losses.
    """
    generator.train()
    discriminator.train()

    d_losses, g_losses = [], []

    for epoch in range(epochs):
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        n_batches = 0

        for batch_idx, (imgs, labels) in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            imgs = imgs.to(device)
            labels = labels.to(device)
            batch_size = imgs.size(0)

            real_targets = torch.full((batch_size, 1), label_smoothing, device=device)
            valid_targets = torch.ones(batch_size, 1, device=device)
            fake_targets = torch.zeros(batch_size, 1, device=device)

            # -------------------------------------------------
            # 1. Train Discriminator: maximize log(D(x|y)) + log(1 - D(G(z|y)))
            # -------------------------------------------------
            optimizer_D.zero_grad()

            real_pred = discriminator(imgs, labels)
            real_loss = criterion(real_pred, real_targets)

            z = torch.randn(batch_size, z_dim, device=device)
            gen_labels = torch.randint(0, num_classes, (batch_size,), device=device)
            fake_imgs = generator(z, gen_labels)
            fake_pred = discriminator(fake_imgs.detach(), gen_labels)
            fake_loss = criterion(fake_pred, fake_targets)

            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            optimizer_D.step()

            # -------------------------------------------------
            # 2. Train Generator: maximize log(D(G(z|y)))
            # -------------------------------------------------
            optimizer_G.zero_grad()

            z = torch.randn(batch_size, z_dim, device=device)
            gen_labels = torch.randint(0, num_classes, (batch_size,), device=device)
            gen_imgs = generator(z, gen_labels)
            g_pred = discriminator(gen_imgs, gen_labels)
            g_loss = criterion(g_pred, valid_targets)
            g_loss.backward()
            optimizer_G.step()

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            n_batches += 1

        avg_d = epoch_d_loss / max(n_batches, 1)
        avg_g = epoch_g_loss / max(n_batches, 1)
        d_losses.append(avg_d)
        g_losses.append(avg_g)

        print(f"[Epoch {epoch + 1:02d}/{epochs}] D loss: {avg_d:.4f} | G loss: {avg_g:.4f}")

        if save_every and (epoch + 1) % save_every == 0:
            save_checkpoint(
                generator, optimizer_G, epoch=epoch + 1, loss=avg_g,
                name="cgan_generator", path=checkpoint_dir,
            )
            save_checkpoint(
                discriminator, optimizer_D, epoch=epoch + 1, loss=avg_d,
                name="cgan_discriminator", path=checkpoint_dir,
            )

    save_checkpoint(
        generator, optimizer_G, epoch="final", loss=g_losses[-1] if g_losses else None,
        name="cgan_generator", path=checkpoint_dir,
    )
    save_checkpoint(
        discriminator, optimizer_D, epoch="final", loss=d_losses[-1] if d_losses else None,
        name="cgan_discriminator", path=checkpoint_dir,
    )

    return {"d_losses": d_losses, "g_losses": g_losses}
