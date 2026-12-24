"""
checkpoint.py
--------------
Utility functions for saving and loading model checkpoints consistently.
"""

import os
import torch


def save_checkpoint(model, optimizer=None, epoch=None, loss=None, name="model", path="../checkpoints"):
    os.makedirs(path, exist_ok=True)
    epoch_tag = epoch if epoch is not None else "final"
    save_path = os.path.join(path, f"{name}_epoch{epoch_tag}.pt")

    state = {"model_state": model.state_dict()}
    if optimizer is not None:
        state["optimizer_state"] = optimizer.state_dict()
    if epoch is not None:
        state["epoch"] = epoch
    if loss is not None:
        state["loss"] = loss

    torch.save(state, save_path)
    print(f"Saved checkpoint: {save_path}")
    return save_path


def load_checkpoint(model, optimizer=None, path=None, map_location="cpu"):
    if path is None:
        raise ValueError("path must be provided to load_checkpoint")
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)

    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
        if optimizer is not None and "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
    else:
        model.load_state_dict(checkpoint)

    print(f"Loaded model weights from {path}")
    return model
