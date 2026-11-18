"""Tests for the portable split content hash.

Why this exists: six result files in artifacts/ record only
`split_file_sha256`, and three distinct values of it appeared across one
machine, one Colab runtime and one teammate's manifest -- for the same
split. The file hash cannot answer "did we evaluate on the same images?",
which is the question every cross-model comparison in this project depends
on. These tests pin the properties the content hash must have for it to
answer that question instead.
"""

import numpy as np
import pytest

from datasets.official_cifar10 import canonical_split_hash, split_content_hash


class TestInvariance:
    """Properties that make the hash portable. Each is a real failure mode."""

    def test_index_order_does_not_change_the_hash(self):
        # np.savez preserves whatever order it was handed; a split rebuilt by
        # a different code path could be permuted while holding the same set.
        train, val = np.arange(10, 20), np.array([3, 1, 2])
        assert (canonical_split_hash(train, val)
                == canonical_split_hash(train[::-1], np.array([1, 2, 3])))

    def test_integer_width_does_not_change_the_hash(self):
        # A NumPy version or platform difference can yield int32 vs int64.
        train, val = np.arange(5), np.arange(5, 8)
        assert (canonical_split_hash(train.astype("int64"), val.astype("int64"))
                == canonical_split_hash(train.astype("int32"), val.astype("int32")))

    def test_python_lists_hash_like_arrays(self):
        assert (canonical_split_hash([1, 2, 3], [4, 5])
                == canonical_split_hash(np.array([1, 2, 3]), np.array([4, 5])))


class TestSensitivity:
    """The hash must still catch a genuinely different split."""

    def test_a_swapped_index_changes_the_hash(self):
        assert (canonical_split_hash([1, 2, 3], [4, 5])
                != canonical_split_hash([1, 2, 4], [3, 5]))

    def test_moving_one_index_between_train_and_val_changes_the_hash(self):
        assert (canonical_split_hash([1, 2, 3], [4, 5])
                != canonical_split_hash([1, 2], [3, 4, 5]))

    def test_the_two_fields_are_not_interchangeable(self):
        """Without the length and name prefixes, concatenation would collide."""
        assert (canonical_split_hash([1, 2], [3])
                != canonical_split_hash([1], [2, 3]))

    def test_a_duplicated_index_changes_the_hash(self):
        assert (canonical_split_hash([1, 2, 2], [3])
                != canonical_split_hash([1, 2], [3]))


class TestOnDisk:
    def test_split_content_hash_reads_the_npz(self, tmp_path):
        train, val = np.arange(100, dtype=np.int64), np.arange(100, 110, dtype=np.int64)
        np.savez(tmp_path / "split_seed42.npz", train=train, val=val)
        assert split_content_hash(tmp_path) == canonical_split_hash(train, val)

    def test_a_missing_split_is_an_error_not_a_hash(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            split_content_hash(tmp_path)
