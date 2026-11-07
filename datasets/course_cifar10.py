"""Read the course CIFAR-10 train/validation arrays without changing splits."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CourseCIFAR10(Dataset):
    """Load ``{split}-images-batch.npy`` and ``{split}-labels-batch.npy``.

    ``root`` is supplied by the caller. Only labeled ``train`` and ``val``
    splits are supported; existing row order and split membership are preserved.
    The course files contain 45,000 train and 5,000 validation rows. Smaller
    arrays with the same format are also accepted for fixtures/smoke checks.

    Images must be uint8 NHWC RGB arrays with spatial size 32x32. Labels must
    be a one-dimensional integer array in [0, 9]. Each sample returns a new
    contiguous float32 CHW tensor in [0, 1] and a scalar int64 label. No
    normalization, augmentation, downloading, or splitting happens here.
    """

    def __init__(self, root: str | Path, split: str = "train") -> None:
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'; unlabeled test is unsupported")
        self.root = Path(root).expanduser()
        self.split = split
        self.images = np.load(
            self.root / f"{split}-images-batch.npy", mmap_mode="r", allow_pickle=False
        )
        self.labels = np.load(
            self.root / f"{split}-labels-batch.npy", mmap_mode="r", allow_pickle=False
        )
        if self.images.ndim != 4 or self.images.shape[1:] != (32, 32, 3):
            raise ValueError("images must have shape [N, 32, 32, 3]")
        if self.images.dtype != np.uint8:
            raise TypeError("images must have uint8 dtype with pixels in [0, 255]")
        if self.labels.shape != (len(self.images),) or len(self.images) == 0:
            raise ValueError("labels must have shape [N] matching nonempty images")
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise TypeError("labels must have integer dtype")
        if np.any(self.labels < 0) or np.any(self.labels > 9):
            raise ValueError("labels must be in [0, 9]")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Copy the read-only mmap slice so returned tensors cannot alter data.
        image = torch.from_numpy(np.array(self.images[index], copy=True))
        image = image.permute(2, 0, 1).contiguous().to(torch.float32).div_(255)
        label = torch.tensor(int(self.labels[index]), dtype=torch.int64)
        return image, label
