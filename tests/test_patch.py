"""CPU tests for shared patch application."""

import pytest
import torch

from attacks.patch import apply_patch


@pytest.mark.parametrize("size", [3, 5, 7, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_replacement_boundaries_and_input_preservation(size, dtype):
    images = torch.linspace(0, 1, 5 * 3 * 32 * 32, dtype=dtype).reshape(5, 3, 32, 32)
    patch = torch.linspace(1, 0, 3 * size * size, dtype=dtype).reshape(3, size, size)
    locations = torch.tensor([
        [0, 0], [0, 32 - size], [32 - size, 0],
        [32 - size, 32 - size], [2, 4],
    ])
    originals = [tensor.clone() for tensor in (images, patch, locations)]

    result = apply_patch(images, patch, locations=locations)

    assert result.shape == images.shape
    assert result.dtype == images.dtype
    assert result.device == images.device
    assert result.data_ptr() != images.data_ptr()
    for index, (top, left) in enumerate(locations.tolist()):
        covered = torch.zeros_like(images[index], dtype=torch.bool)
        covered[:, top:top + size, left:left + size] = True
        assert torch.equal(result[index, :, top:top + size, left:left + size], patch)
        assert torch.equal(result[index][~covered], images[index][~covered])
    for actual, original in zip((images, patch, locations), originals):
        assert torch.equal(actual, original)
    assert torch.equal(result, apply_patch(images, patch, locations=locations))


def test_shared_patch_and_image_gradients():
    images = torch.zeros(3, 2, 6, 7, dtype=torch.float64, requires_grad=True)
    patch = torch.full((2, 2, 3), 0.5, dtype=torch.float64, requires_grad=True)
    locations = torch.tensor([[0, 0], [2, 3], [4, 4]])

    apply_patch(images, patch, locations=locations).sum().backward()

    assert torch.equal(patch.grad, torch.full_like(patch, 3))
    expected = torch.ones_like(images)
    for index, (top, left) in enumerate(locations.tolist()):
        expected[index, :, top:top + 2, left:left + 3] = 0
    assert torch.equal(images.grad, expected)


def test_patch_gradients_without_image_gradients():
    patch = torch.ones(3, 2, 2, requires_grad=True)
    result = apply_patch(torch.zeros(2, 3, 4, 4), patch,
                         locations=torch.tensor([[0, 0], [2, 2]]))
    result.sum().backward()
    assert torch.equal(patch.grad, torch.full_like(patch, 2))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
def test_integer_coordinate_dtypes(dtype):
    result = apply_patch(torch.zeros(1, 1, 2, 2), torch.ones(1, 2, 2),
                         locations=torch.tensor([[0, 0]], dtype=dtype))
    assert torch.equal(result, torch.ones_like(result))


@pytest.mark.parametrize("images,patch,locations,error,match", [
    (torch.zeros(3, 4, 4), torch.zeros(3, 2, 2), torch.zeros(1, 2, dtype=torch.long), ValueError, "shape"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 2, 2), torch.zeros(1, 2, dtype=torch.long), ValueError, "shape"),
    (torch.zeros(0, 3, 4, 4), torch.zeros(3, 2, 2), torch.zeros(0, 2, dtype=torch.long), ValueError, "nonzero"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 0, 2), torch.zeros(1, 2, dtype=torch.long), ValueError, "nonzero"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(2, 2, 2), torch.zeros(1, 2, dtype=torch.long), ValueError, "channel"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2), torch.zeros(2, dtype=torch.long), ValueError, "locations"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2), torch.zeros(2, 2, dtype=torch.long), ValueError, "locations"),
    (torch.zeros(1, 3, 4, 4, dtype=torch.long), torch.zeros(3, 2, 2), torch.zeros(1, 2, dtype=torch.long), TypeError, "floating"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2, dtype=torch.long), torch.zeros(1, 2, dtype=torch.long), TypeError, "floating"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.long), ValueError, "dtype"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2), torch.zeros(1, 2), TypeError, "integer"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2), torch.zeros(1, 2, dtype=torch.bool), TypeError, "integer"),
    (torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2), torch.zeros(1, 2, dtype=torch.complex64), TypeError, "integer"),
])
def test_invalid_tensor_contracts(images, patch, locations, error, match):
    with pytest.raises(error, match=match):
        apply_patch(images, patch, locations=locations)


@pytest.mark.parametrize("location", [[-1, 0], [0, -1], [3, 0], [0, 3], [4, 4]])
def test_invalid_placement_bounds(location):
    with pytest.raises(ValueError, match="within"):
        apply_patch(torch.zeros(1, 3, 4, 4), torch.zeros(3, 2, 2),
                    locations=torch.tensor([location]))


def test_oversized_patch():
    with pytest.raises(ValueError, match="within"):
        apply_patch(torch.zeros(1, 3, 4, 4), torch.zeros(3, 5, 5),
                    locations=torch.tensor([[0, 0]]))


def test_device_mismatch_without_accelerator():
    # Meta tensors exercise validation without allocating accelerator memory.
    with pytest.raises(ValueError, match="device"):
        apply_patch(torch.empty(1, 3, 4, 4, device="meta"), torch.zeros(3, 2, 2),
                    locations=torch.tensor([[0, 0]]))


@pytest.mark.parametrize("argument", ["images", "patch", "locations"])
def test_non_tensor_inputs(argument):
    arguments = {"images": torch.zeros(1, 3, 4, 4), "patch": torch.zeros(3, 2, 2),
                 "locations": torch.tensor([[0, 0]])}
    arguments[argument] = None
    with pytest.raises(TypeError, match=argument):
        apply_patch(**arguments)
