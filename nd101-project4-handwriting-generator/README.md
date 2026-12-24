# nd101 Project 4 — Synthetic Handwriting Generator (cGAN vs. Conditional Diffusion)

Udacity MS in AI (Deep Learning, nd101) — Project 4. Two class-conditional generative models are trained on MNIST (54,000 train / 6,000 validation / 10,000 test, pixels normalized to [-1, 1]) to produce synthetic handwritten digits, then compared on image quality, diversity, generation speed, and downstream usefulness, and showcased as 4-digit synthetic CAPTCHA composites.

## Architectures

| | Conditional GAN (cGAN) | Conditional Diffusion (DDPM) |
|---|---|---|
| Model | Conditional DCGAN: Generator concatenates latent noise z (dim 100) with a learnable class embedding and upsamples with transposed convolutions; Discriminator classifies real/fake with label conditioning | Conditional UNet denoiser with sinusoidal timestep embeddings, class-label conditioning, residual blocks, skip connections, and bottleneck self-attention |
| Objective | Adversarial BCE with one-sided label smoothing (0.9) | MSE noise prediction |
| Schedule | — | Cosine noise schedule (Nichol & Dhariwal, 2021), T = 200 |
| Training | 40 epochs, batch 128, Adam lr 2e-4, betas (0.5, 0.999) | 25 epochs, batch 128, Adam lr 2e-4 |
| Parameters | Generator 2,563,509; Discriminator 440,801 | — |
| Sampling | Single forward pass | Iterative reverse process (DDPM; strided DDIM for step-budget study) |

## Results (verified live GPU run, all notebooks executed with 0 errors)

| Metric | Real MNIST | cGAN | Diffusion |
|---|---|---|---|
| FID (lower is better) | 0.00 | 89.12 | 7.62 |
| Intra-class L2 diversity | 17.87 | 2.47 | 17.40 |
| Generation time / 2,000 images (s) | — | 0.17 | 126.47 |
| SimpleCNN trained on 2k samples, tested on real MNIST test set | 97.57% | 49.01% | 97.05% |

Diffusion FID vs. sampling step budget (strided DDIM, 1,000 images):

| Steps | FID | Time (s) |
|---|---|---|
| T = 20 | 16.39 | 6.39 |
| T = 50 | 15.38 | 15.77 |
| T = 100 | 16.84 | 32.69 |
| T = 200 | 12.29 | 64.34 |

**Takeaway:** The diffusion model closely matches real data on FID (7.62 vs. cGAN 89.12), diversity (17.40 vs. 2.47), and downstream accuracy (97.05% vs. 49.01%; real baseline 97.57%). The cGAN shows clear mode collapse (very low intra-class diversity), but generates samples roughly 700x faster.

## Repository layout

```
00_data_preparation.ipynb / .html     MNIST loading, normalization, splits, class balance
01_cGAN_training.ipynb / .html        cGAN training, loss curves, per-class grid, latent walk
02_diffusion_training.ipynb / .html   DDPM training, forward process, loss curve, per-class grid
03_evaluation.ipynb / .html           FID, diversity, step budget, downstream CNN, CAPTCHA showcase
model/        cgan.py, diffusion.py
training/     train_cgan.py, train_diffusion.py
utils/        checkpoint.py, metrics.py, visualize.py
data_utils/   dataloader.py (imported by all four notebooks)
figures/      11 result plots, including 03_captcha_composites.png
```

The HTML files are static exports of the executed notebooks. Trained checkpoints (`cgan_generator_epochfinal.pt`, `cgan_discriminator_epochfinal.pt`, `diffusion_unet_epochfinal.pt`) and the MNIST data are not included here; MNIST downloads automatically on first run.

## Running

Run the notebooks in order from this directory (which is the notebooks' working directory, with `../checkpoints/`, `../figures/`, and `../data/` created as needed). GPU recommended.
