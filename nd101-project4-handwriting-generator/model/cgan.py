"""
cgan.py
-------
Defines Conditional DCGAN Generator and Discriminator architectures for 28x28 MNIST.
"""

import torch
import torch.nn as nn


def weights_init_dcgan(module):
    """DCGAN weight initialization: N(0, 0.02) for conv/linear, N(1, 0.02) for BatchNorm."""
    classname = module.__class__.__name__
    if classname.find("Conv") != -1 or classname.find("Linear") != -1:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif classname.find("BatchNorm") != -1:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)


class Generator(nn.Module):
    """
    Conditional DCGAN Generator.
    Concatenates latent noise z with a learnable class embedding and upsamples
    via transposed convolutions to produce a (1, 28, 28) image in [-1, 1].
    """

    def __init__(self, z_dim=100, num_classes=10, img_shape=(1, 28, 28), emb_dim=50, feature_dim=64):
        super().__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.img_shape = img_shape
        self.feature_dim = feature_dim

        self.label_emb = nn.Embedding(num_classes, emb_dim)

        self.fc = nn.Sequential(
            nn.Linear(z_dim + emb_dim, feature_dim * 4 * 7 * 7, bias=False),
            nn.BatchNorm1d(feature_dim * 4 * 7 * 7),
            nn.ReLU(True),
        )

        self.conv_blocks = nn.Sequential(
            # (feature_dim * 4, 7, 7) -> (feature_dim * 2, 14, 14)
            nn.ConvTranspose2d(feature_dim * 4, feature_dim * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_dim * 2),
            nn.ReLU(True),
            # (feature_dim * 2, 14, 14) -> (feature_dim, 28, 28)
            nn.ConvTranspose2d(feature_dim * 2, feature_dim, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(True),
            # (feature_dim, 28, 28) -> (img_channels, 28, 28)
            nn.Conv2d(feature_dim, img_shape[0], kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

        self.apply(weights_init_dcgan)

    def forward(self, noise, labels):
        label_vec = self.label_emb(labels)
        x = torch.cat((noise, label_vec), dim=1)
        x = self.fc(x)
        x = x.view(x.size(0), self.feature_dim * 4, 7, 7)
        img = self.conv_blocks(x)
        return img.view(img.size(0), *self.img_shape)


class Discriminator(nn.Module):
    """
    Conditional DCGAN Discriminator.
    Projects the class label to a spatial conditioning channel concatenated with
    the input image, then classifies real vs. fake via strided convolutions.
    """

    def __init__(self, num_classes=10, img_shape=(1, 28, 28), feature_dim=64):
        super().__init__()
        self.num_classes = num_classes
        self.img_shape = img_shape
        c, h, w = img_shape

        self.label_emb = nn.Embedding(num_classes, h * w)

        self.conv_blocks = nn.Sequential(
            # (c + 1, 28, 28) -> (feature_dim, 14, 14)
            nn.Conv2d(c + 1, feature_dim, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            # (feature_dim, 14, 14) -> (feature_dim * 2, 7, 7)
            nn.Conv2d(feature_dim, feature_dim * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_dim * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            # (feature_dim * 2, 7, 7) -> (feature_dim * 4, 4, 4)
            nn.Conv2d(feature_dim * 2, feature_dim * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_dim * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim * 4 * 4 * 4, 1),
            nn.Sigmoid(),
        )

        self.apply(weights_init_dcgan)

    def forward(self, img, labels):
        b, _, h, w = img.shape
        label_map = self.label_emb(labels).view(b, 1, h, w)
        x = torch.cat((img, label_map), dim=1)
        feat = self.conv_blocks(x)
        validity = self.classifier(feat)
        return validity
