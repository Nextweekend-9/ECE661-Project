"""The official CIFAR-10 test batch, for final evaluation only.

Kept apart from `datasets.official_cifar10` on purpose. That module is the
training/validation adapter and is guarded by tests that forbid it from ever
opening `test_batch` (tests/test_official_cifar10_isolation.py). Nothing in
training or patch optimization imports this module; only the final-evaluation
scripts do, and only when called with `--split test`.

The batch is read from the verified transport archive when it has not been
extracted, which is the normal state: `prepare_dataset` extracts the training
batches only. Either way, the raw bytes are checked against torchvision's
published MD5 before they are unpickled.
"""

from __future__ import annotations

import hashlib
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity

from datasets.official_cifar10 import CLASS_NAMES

TEST_FILENAME, TEST_MD5 = CIFAR10.test_list[0]
TEST_SIZE = 10000


def _read_test_bytes(root: Path) -> tuple[bytes, str]:
    """Return the raw test_batch bytes and where they came from."""
    extracted = root / CIFAR10.base_folder / TEST_FILENAME
    if extracted.is_file():
        return extracted.read_bytes(), f"extracted file {extracted.name}"
    archive = root / CIFAR10.filename
    if not archive.is_file():
        raise FileNotFoundError(
            f"neither {extracted} nor the archive {archive} exists; the official "
            "test batch cannot be loaded")
    if not check_integrity(str(archive), CIFAR10.tgz_md5):
        raise ValueError("Official archive failed MD5; do not use it")
    with tarfile.open(archive, "r:gz") as handle:
        member = handle.getmember(f"{CIFAR10.base_folder}/{TEST_FILENAME}")
        if not member.isfile():
            raise ValueError("Official test archive member must be a regular file")
        return handle.extractfile(member).read(), f"archive {archive.name}"


class OfficialCIFAR10Test(torch.utils.data.Dataset):
    """The 10,000 official test images in their original order.

    Items match `OfficialCIFAR10`: a float CHW image in [0, 1] and an int64
    label, with no normalization (the models normalize internally) and no
    augmentation.
    """

    def __init__(self, root):
        root = Path(root).resolve()
        raw, source = _read_test_bytes(root)
        digest = hashlib.md5(raw).hexdigest()
        if digest != TEST_MD5:
            raise ValueError(f"Official test batch MD5 {digest} != {TEST_MD5}")
        batch = pickle.loads(raw, encoding="latin1")
        images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
        labels = np.asarray(batch["labels"], dtype=np.int64)
        if images.shape[0] != TEST_SIZE or labels.shape[0] != TEST_SIZE:
            raise ValueError("Official test batch must hold 10,000 images")
        if np.bincount(labels, minlength=10).tolist() != [1000] * 10:
            raise ValueError("Official test batch must hold 1,000 images per class")
        self.images = images
        self.labels = labels
        self.classes = CLASS_NAMES
        self.provenance = {
            "split": "official_test",
            "test_batch_md5": digest,
            "test_batch_source": source,
            "images": TEST_SIZE,
            "order": "original official order",
        }

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).float().div_(255)
        return image, torch.tensor(int(self.labels[index]), dtype=torch.int64)
