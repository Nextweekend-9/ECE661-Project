"""Tests for the split diagnosis helper.

The point of the content hash is that it ignores everything about how the
split was stored and depends only on which indices it holds, so these tests
pin exactly that.
"""

import numpy as np
import pytest

from scripts.diagnose_split import canonical_split_hash, file_sha256


class TestCanonicalSplitHash:
    def test_ignores_index_order(self):
        train = np.array([5, 1, 9, 3], dtype=np.int64)
        val = np.array([2, 7], dtype=np.int64)
        assert canonical_split_hash(train, val) == canonical_split_hash(
            train[::-1].copy(), val[::-1].copy()
        )

    def test_ignores_integer_dtype(self):
        train = np.array([5, 1, 9, 3], dtype=np.int64)
        val = np.array([2, 7], dtype=np.int64)
        assert canonical_split_hash(train, val) == canonical_split_hash(
            train.astype(np.int32), val.astype(np.int32)
        )

    def test_ignores_npz_encoding(self, tmp_path):
        # Two files whose bytes differ but whose contents agree must hash the
        # same; this is the whole reason the helper exists.
        train = np.arange(10, dtype=np.int64)
        val = np.arange(10, 14, dtype=np.int64)
        compressed = tmp_path / "c.npz"
        plain = tmp_path / "p.npz"
        np.savez_compressed(compressed, train=train, val=val)
        np.savez(plain, train=train, val=val)
        assert file_sha256(compressed) != file_sha256(plain)

        loaded = []
        for path in (compressed, plain):
            with np.load(path, allow_pickle=False) as saved:
                loaded.append(canonical_split_hash(saved["train"], saved["val"]))
        assert loaded[0] == loaded[1]

    def test_detects_a_single_swapped_index(self):
        train = np.arange(100, dtype=np.int64)
        val = np.arange(100, 110, dtype=np.int64)
        changed = val.copy()
        changed[0] = 999
        assert canonical_split_hash(train, val) != canonical_split_hash(train, changed)

    def test_distinguishes_train_from_val(self):
        # Swapping the two arrays must change the hash, or a split and its
        # mirror image would look identical.
        a = np.arange(10, dtype=np.int64)
        b = np.arange(10, 20, dtype=np.int64)
        assert canonical_split_hash(a, b) != canonical_split_hash(b, a)

    def test_detects_a_size_change_without_content_change(self):
        train = np.arange(10, dtype=np.int64)
        assert canonical_split_hash(train, np.array([1], dtype=np.int64)) != \
            canonical_split_hash(train, np.array([1, 1], dtype=np.int64))


def test_file_sha256_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "blob"
    path.write_bytes(b"split" * 5000)
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
