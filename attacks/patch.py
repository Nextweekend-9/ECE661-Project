"""Differentiable application of a shared rectangular patch."""

import torch


def apply_patch(
    images: torch.Tensor,
    patch: torch.Tensor,
    *,
    locations: torch.Tensor,
) -> torch.Tensor:
    """Replace image regions with one patch shared across the batch.

    Args:
        images: Floating-point tensor of shape [B, C, H, W].
        patch: Floating-point tensor of shape [C, h, w], with the same
            dtype and device as images.
        locations: Integer tensor of shape [B, 2] containing zero-based
            (top, left) coordinates. Coordinates may reside on CPU or an
            accelerator; reading them on the host may synchronize the device.

    Returns:
        A new tensor with the shape, dtype, and device of images. Gradients
        flow to the shared patch and to uncovered image pixels.

    Raises:
        TypeError: Inputs are not tensors or have unsupported dtypes.
        ValueError: Shapes, image/patch devices or dtypes, or bounds differ
            from the contract. All dimensions must be nonzero.

    Images and patch must contain unnormalized pixels in [0, 1]. This is a
    caller precondition: values are not scanned, normalized, or clipped.
    Neither input is modified. Locations are not differentiable parameters.
    """
    for name, tensor in (("images", images), ("patch", patch),
                         ("locations", locations)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

    if images.ndim != 4 or patch.ndim != 3:
        raise ValueError("images must have shape [B, C, H, W] and patch [C, h, w]")
    if any(size == 0 for size in (*images.shape, *patch.shape)):
        raise ValueError("images and patch dimensions must be nonzero")
    if locations.shape != (images.shape[0], 2):
        raise ValueError("locations must have shape [B, 2]")
    if not images.is_floating_point() or not patch.is_floating_point():
        raise TypeError("images and patch must have floating-point dtypes")
    if locations.dtype == torch.bool:
        raise TypeError("locations must have an integer dtype, excluding bool")
    try:
        torch.iinfo(locations.dtype)
    except TypeError as exc:
        raise TypeError("locations must have an integer dtype") from exc
    if images.dtype != patch.dtype:
        raise ValueError("images and patch must have the same dtype")
    if images.device != patch.device:
        raise ValueError("images and patch must have the same device")
    if images.shape[1] != patch.shape[0]:
        raise ValueError("images and patch must have the same channel count")

    height, width = images.shape[-2:]
    patch_height, patch_width = patch.shape[-2:]
    coordinates = locations.detach().cpu().tolist()
    for top, left in coordinates:
        if (top < 0 or left < 0 or top + patch_height > height
                or left + patch_width > width):
            raise ValueError("patch placement must be entirely within the image")

    result = images.clone()
    for index, (top, left) in enumerate(coordinates):
        result[index, :, top:top + patch_height, left:left + patch_width] = patch
    return result
