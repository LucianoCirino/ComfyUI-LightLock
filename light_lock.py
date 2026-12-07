"""Light Lock: keep a refiner's fine detail, take the broad light and colour back from the original.

    out = result - blur(result) + blur(original)

blur = gaussian, sigma given per 2048 px of the result's short edge, so the same setting
behaves the same at any resolution. The original is resized to the result first.
"""
import math
import torch
import torch.nn.functional as F


def _kernel(sigma, device, dtype):
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum(), r


def gaussian_blur(img, sigma):
    """img: (B, C, H, W) float. Separable gaussian, reflect padding."""
    if sigma <= 0:
        return img
    k, r = _kernel(sigma, img.device, img.dtype)
    c = img.shape[1]
    r = min(r, img.shape[2] - 1, img.shape[3] - 1)
    k = k[k.numel() // 2 - r: k.numel() // 2 + r + 1]; k = k / k.sum()
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    img = F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), ky, groups=c)
    return img


def light_lock(result, original, sigma_at_2048=12.0, strength=1.0):
    """result, original: (B, C, H, W) float in 0..1. original may be any size; batch 1 is reused."""
    h, w = result.shape[2], result.shape[3]
    if original.shape[0] == 1 and result.shape[0] > 1:
        original = original.expand(result.shape[0], -1, -1, -1)
    if original.shape[2:] != result.shape[2:]:
        original = F.interpolate(original, size=(h, w), mode="bicubic", align_corners=False, antialias=True)
    sigma = sigma_at_2048 * min(h, w) / 2048.0
    low_res = gaussian_blur(result, sigma)
    low_org = gaussian_blur(original, sigma)
    out = result + strength * (low_org - low_res)
    return out.clamp(0.0, 1.0)
