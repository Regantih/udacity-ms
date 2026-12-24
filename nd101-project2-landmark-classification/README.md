# Landmark Classification & Tagging for Social Media (Udacity Deep Learning — `nd101` Project 2)

CNN-based landmark classification over **50 landmark classes**. The project builds (1) a custom CNN trained from scratch, (2) a transfer-learning model on a pretrained **ResNet-50** backbone, and (3) a small notebook app that loads the exported TorchScript model and predicts the top landmarks for a user-supplied image.

All results below come from the executed notebooks on the **Udacity GPU workspace** (Python 3.12.12, pytest 8.4.2).

## Live GPU Results

| Notebook | Test accuracy | Correct / 1250 | Reloaded TorchScript `predictor_test` accuracy | Test loss | Rubric threshold | Notebook errors |
|---|---:|---:|---:|---:|---:|---:|
| `cnn_from_scratch.ipynb` | **50%** | **629 / 1250** | **0.5032** | **1.868279** | ≥ 50% | 0 |
| `transfer_learning.ipynb` | **76%** | **955 / 1250** | **0.7632** | **0.890872** | ≥ 60% | 0 |
| `app.ipynb` | — | — | loads `checkpoints/transfer_exported.pt` | — | — | **0** |

- Both models clear their rubric thresholds; transfer learning improves test accuracy by **+26 points** (50% → 76%).
- All embedded self-check tests (data loaders, visualization, model construction, loss, optimizer, train/valid/optimize/test loops, predictor, transfer model) report **PASSED**.
- Note on `app.ipynb`: the notebook has 0 error outputs, but its final cell `!python src/create_submit_pkg.py` printed `can't open file '/workspace/code/project/src/create_submit_pkg.py'` because that helper was not present in the workspace. The submission archive `submission_manual.tar.gz` was therefore packaged manually with the same contents (plus `checkpoints/` and `mean_and_std.pt`).

## Architecture

### CNN from scratch (`src/model.py` — `MyModel`)
- Stem: `Conv2d(3→32, 3x3)` + BatchNorm + ReLU + MaxPool (224 → 112).
- Four residual stages (`ResidualBlock` with 1x1 shortcut when channels change), each followed by MaxPool: 32→64 (56), 64→128 (28), 128→256 (14), 256→512 (7).
- `AdaptiveAvgPool2d(1,1)` → classifier head `Dropout → Linear(512→256) → ReLU → Dropout → Linear(256→num_classes)`, returning raw logits (no softmax).

### Transfer learning (`src/transfer.py` — `get_model_transfer_learning`)
- Pretrained **ResNet-50** backbone with all backbone parameters frozen.
- Final fully connected layer replaced with a new `Linear(num_ftrs → 50)` head, which is the only part trained.

### Predictor (`src/predictor.py`)
- Wraps the trained model with the inference transforms and a softmax over logits; exported with `torch.jit.script` to `checkpoints/original_exported.pt` (scratch) and `checkpoints/transfer_exported.pt` (transfer).

## Training Setup

| Setting | CNN from scratch | Transfer learning (ResNet-50) |
|---|---|---|
| Batch size | 64 | 64 |
| Validation split | 0.2 | 0.2 |
| Epochs | 30 | 30 |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.001 |
| Weight decay | 1e-4 | 1e-4 |
| Dropout | 0.4 | — |
| Loss | CrossEntropyLoss | CrossEntropyLoss |
| Scheduler / checkpointing | ReduceLROnPlateau; saves best validation loss (`checkpoints/best_val_loss.pt`) | ReduceLROnPlateau; saves `checkpoints/model_transfer.pt` |

Preprocessing (`src/data.py`): Resize(256), RandomCrop(224) + augmentation for training, CenterCrop(224) for validation/test, ToTensor, Normalize with dataset mean `[0.4638, 0.4725, 0.4687]` and std `[0.2697, 0.2706, 0.3017]` (cached in `mean_and_std.pt`).

## Repository Contents

```
.
├── README.md
├── cnn_from_scratch.ipynb      # Part 1 — executed on GPU
├── transfer_learning.ipynb     # Part 2 — executed on GPU
├── app.ipynb                   # Part 3 — executed on GPU
├── cnn_from_scratch.html       # HTML export
├── transfer_learning.html      # HTML export
├── app.html                    # HTML export
└── src/
    ├── __init__.py
    ├── data.py                 # data loaders, transforms, batch visualization
    ├── helpers.py              # dataset download, mean/std computation
    ├── model.py                # MyModel residual CNN from scratch
    ├── optimization.py         # loss + SGD/Adam optimizers
    ├── predictor.py            # inference wrapper with preprocessing + softmax
    ├── train.py                # train/valid/test loops, optimize with LR scheduling
    └── transfer.py             # frozen pretrained backbone + new head
```

## Model Checkpoints (Google Drive)

The exported TorchScript checkpoints are **not** stored in this repository because of their size:

- `checkpoints/original_exported.pt` — 20,261,451 B
- `checkpoints/transfer_exported.pt` — 94,879,527 B
- `mean_and_std.pt` — 1,462 B

They are archived in Google Drive under **nd101 - Deep Learning / Project 2 - Landmark Classification**, together with the full submission archive `submission_manual.tar.gz`. Place them under `checkpoints/` (and `mean_and_std.pt` in the project root) to re-run the predictor and app cells.

## Submission

Udacity accepts a single `submission_[date].tar.gz` (Zip File upload, 500 MB uncompressed limit). The prepared archive is `submission_manual.tar.gz` (111,638,478 B).
