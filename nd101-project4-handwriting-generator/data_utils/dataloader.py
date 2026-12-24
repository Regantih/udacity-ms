"""
dataloader.py
--------------
Helper functions to load and prepare the MNIST handwriting dataset
normalized to [-1, 1] for Conditional GAN and Conditional Diffusion training.
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def get_default_transform():
    """Standard MNIST transform scaling pixel intensities to [-1, 1]."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def get_mnist_loaders(
    batch_size=128,
    transform=None,
    data_dir="../data",
    val_split=0.0,
    num_workers=0,
    seed=42,
):
    """
    Returns DataLoaders for the MNIST dataset.

    Args:
        batch_size (int): Number of samples per batch.
        transform (torchvision.transforms, optional): Transform pipeline.
            Defaults to ToTensor + Normalize((0.5,), (0.5,)).
        data_dir (str): Directory where MNIST is stored / downloaded.
        val_split (float): Fraction of training data to reserve for validation.
            If 0.0 (default), returns (train_loader, test_loader).
            If > 0.0, returns (train_loader, val_loader, test_loader).
        num_workers (int): DataLoader worker count.
        seed (int): Random seed for deterministic train/val split.
    """
    if transform is None:
        transform = get_default_transform()

    train_data = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_data = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    pin_mem = torch.cuda.is_available()

    if val_split and val_split > 0.0:
        n_total = len(train_data)
        n_val = int(round(n_total * val_split))
        n_train = n_total - n_val
        gen = torch.Generator().manual_seed(seed)
        train_subset, val_subset = random_split(train_data, [n_train, n_val], generator=gen)

        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_mem, drop_last=False,
        )
        val_loader = DataLoader(
            val_subset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_mem,
        )
        test_loader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_mem,
        )
        return train_loader, val_loader, test_loader

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem,
    )
    return train_loader, test_loader


def get_real_examples_per_class(n_classes=10, data_dir="../data", train=False):
    """
    Deterministically extracts one MNIST image per class (0..n_classes-1).
    Returns tensors of shapes (n_classes, 1, 28, 28) and (n_classes,).
    """
    mnist = datasets.MNIST(
        root=data_dir, train=train, download=True, transform=get_default_transform()
    )
    imgs, labels = [], []
    for cls in range(n_classes):
        for idx in range(len(mnist)):
            img, lbl = mnist[idx]
            if lbl == cls:
                imgs.append(img)
                labels.append(cls)
                break
    return torch.stack(imgs), torch.tensor(labels, dtype=torch.long)


def get_mnist_subset(
    num_samples=2000,
    data_dir="../data",
    train=False,
    balanced=True,
    n_classes=10,
    seed=42,
):
    """
    Returns a tensor subset (imgs, labels) of MNIST normalized to [-1, 1].
    When balanced=True, draws num_samples // n_classes examples per digit class.
    """
    mnist = datasets.MNIST(
        root=data_dir, train=train, download=True, transform=get_default_transform()
    )
    g = torch.Generator().manual_seed(seed)

    if not balanced:
        perm = torch.randperm(len(mnist), generator=g)[:num_samples]
        imgs = torch.stack([mnist[int(i)][0] for i in perm])
        labels = torch.tensor([mnist[int(i)][1] for i in perm], dtype=torch.long)
        return imgs, labels

    per_class = num_samples // n_classes
    buckets = {c: [] for c in range(n_classes)}
    perm = torch.randperm(len(mnist), generator=g)
    for idx in perm:
        img, lbl = mnist[int(idx)]
        if len(buckets[lbl]) < per_class:
            buckets[lbl].append(img)
        if all(len(v) >= per_class for v in buckets.values()):
            break

    imgs_list, labels_list = [], []
    for c in range(n_classes):
        imgs_list.extend(buckets[c])
        labels_list.extend([c] * len(buckets[c]))

    return torch.stack(imgs_list), torch.tensor(labels_list, dtype=torch.long)
