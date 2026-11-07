"""Dataset contract checks using tiny local fixtures, without course data."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from datasets import CourseCIFAR10


def write_split(root, split, images, labels):
    np.save(root / f"{split}-images-batch.npy", images)
    np.save(root / f"{split}-labels-batch.npy", labels)


def test_splits_pixel_layout_labels_and_source_preservation(tmp_path):
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    images[0, :, :, :] = [0, 128, 255]
    images[1] = 255
    write_split(tmp_path, "train", images, np.array([9, 0], dtype=np.uint8))
    write_split(tmp_path, "val", images[:1], np.array([3], dtype=np.uint8))
    train = CourseCIFAR10(tmp_path, "train")
    val = CourseCIFAR10(str(tmp_path), "val")
    assert len(train) == 2 and len(val) == 1
    batch, labels = next(iter(DataLoader(train, batch_size=2)))
    assert batch.shape == (2, 3, 32, 32) and batch.dtype == torch.float32
    assert batch.is_contiguous() and 0 <= batch.min() <= batch.max() <= 1
    torch.testing.assert_close(batch[0, :, 0, 0], torch.tensor([0, 128 / 255, 1]))
    assert labels.dtype == torch.int64 and labels.tolist() == [9, 0]
    assert val[0][1].item() == 3
    image, _ = train[0]
    image.fill_(1)
    torch.testing.assert_close(train[0][0], batch[0])
    np.testing.assert_array_equal(np.load(tmp_path / "train-images-batch.npy"), images)


def test_unlabeled_test_is_rejected_before_file_access(tmp_path):
    with pytest.raises(ValueError, match="unlabeled test"):
        CourseCIFAR10(tmp_path, "test")


def test_missing_data_does_not_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        CourseCIFAR10(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("images,labels,error,match", [
    (np.zeros((2, 3, 32, 32), dtype=np.uint8), np.array([0, 1]), ValueError, "images.*shape"),
    (np.zeros((2, 32, 32, 3), dtype=np.float32), np.array([0, 1]), TypeError, "uint8"),
    (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0]), ValueError, "labels.*shape"),
    (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([[0], [1]]), ValueError, "labels.*shape"),
    (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0., 1.]), TypeError, "integer"),
    (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([-1, 1]), ValueError, r"\[0, 9\]"),
    (np.zeros((2, 32, 32, 3), dtype=np.uint8), np.array([0, 10]), ValueError, r"\[0, 9\]"),
])
def test_bad_array_contracts(tmp_path, images, labels, error, match):
    write_split(tmp_path, "train", images, labels)
    with pytest.raises(error, match=match):
        CourseCIFAR10(tmp_path)
