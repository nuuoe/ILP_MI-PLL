import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTPerceptionModule(nn.Module):
    """
    Minimal MNIST perception module for alphaILP.

    alphaILP expects a perception module with attributes:
      - e: number of entities (instances per bag)
      - d: embedding dimension per entity

    And forward(x) returns:
      - zs: Tensor [B, e, d]

    For MI-PLL in this repo, a "bag" is typically a pair of MNIST digit images.
    This module supports two common input formats:
      1) x is a tuple/list (img1, img2), each [B, 1, 28, 28]
      2) x is a Tensor [B, e, 1, 28, 28]
    """

    def __init__(self, e=2, d=64, device=None, train=True):
        super().__init__()
        self.e = e
        self.d = d
        self.device = device
        self.train_ = train

        # Simple shared CNN encoder for each instance image
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, d),
            nn.ReLU(),
        )

        if device is not None:
            self.to(device)

    def forward(self, x):
        # Case 1: tuple/list of (img1, img2, ...)
        if isinstance(x, (tuple, list)):
            imgs = list(x)
            if len(imgs) != self.e:
                raise ValueError(f"Expected {self.e} images in bag, got {len(imgs)}")
            feats = [self.encoder(img.to(next(self.parameters()).device)) for img in imgs]
            zs = torch.stack(feats, dim=1)  # [B, e, d]
            return zs

        # Case 2: tensor [B, e, 1, 28, 28]
        if torch.is_tensor(x) and x.dim() == 5:
            B, e, C, H, W = x.shape
            if e != self.e:
                raise ValueError(f"Expected e={self.e}, got e={e}")
            x = x.to(next(self.parameters()).device)
            x_flat = x.view(B * e, C, H, W)
            z_flat = self.encoder(x_flat)  # [B*e, d]
            zs = z_flat.view(B, e, self.d)
            return zs

        raise TypeError(
            "MNISTPerceptionModule expected input as (img1,img2) or Tensor [B,e,1,28,28]. "
            f"Got type={type(x)} with shape={getattr(x, 'shape', None)}"
        )


