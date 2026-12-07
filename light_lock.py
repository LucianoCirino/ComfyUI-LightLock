"""Light Lock: keep a refiner's fine detail, take the broad light and colour back from the original.

edge-aware (default):  out = R - GF(R | R) + GF(A | R)
classic:               out = R - blur(R) + blur(A)

R = refined image, A = original resized to R and aligned to it (affine), GF(x | R) = guided filter
of x with R's luminance as the guide (He et al. 2010), radius 2*sigma. The guided filter
follows R's edges, so the original's light doesn't bleed across edges that moved a little in
the refine (the haze/glow the classic version gets around hair against a bright window).
sigma is given per 2048 px of the result's short edge, so a setting acts the same at any size.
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
    """img: (B, C, H, W). Separable gaussian, reflect padding."""
    if sigma <= 0:
        return img
    k, r = _kernel(sigma, img.device, img.dtype)
    r2 = min(r, img.shape[2] - 1, img.shape[3] - 1)
    if r2 < r:
        k = k[r - r2: r + r2 + 1]; k = k / k.sum(); r = r2
    c = img.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), ky, groups=c)


def _box(x, r):
    """Mean over a (2r+1)^2 window, edges averaged over the part inside the picture."""
    k = 2 * r + 1
    return F.avg_pool2d(x, k, stride=1, padding=r, count_include_pad=False) if r > 0 else x


def guided_filter(guide, src, r, eps):
    """guide: (B, 1, H, W), src: (B, C, H, W). He et al. guided filter."""
    r = int(min(r, (min(guide.shape[2:]) - 1) // 2))
    mI = _box(guide, r)
    vI = _box(guide * guide, r) - mI * mI
    mp = _box(src, r)
    cov = _box(guide * src, r) - mI * mp
    a = cov / (vI + eps)
    b = mp - a * mI
    return _box(a, r) * guide + _box(b, r)


def _luma(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def align_affine(original, result):
    """Warp original (already result-sized) onto result with an ECC affine fit on small grey
    copies. Needs opencv; returns the input unchanged if it isn't there or the fit fails."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return original, False
    H, W = result.shape[2:]
    s = min(1.0, 1024.0 / max(H, W))
    small = lambda t: F.interpolate(_luma(t[:1]), scale_factor=s, mode="area")[0, 0].float().cpu().numpy()
    a, b = small(original), small(result)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(b, a, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
    except cv2.error:
        return original, False
    warp[:, 2] /= s
    # pixel-space map result(x) -> original(warp @ [x, 1]), as a grid_sample grid
    ys, xs = torch.meshgrid(torch.arange(H, device=original.device, dtype=torch.float32),
                            torch.arange(W, device=original.device, dtype=torch.float32), indexing="ij")
    w = torch.from_numpy(warp).to(original.device)
    sx = w[0, 0] * xs + w[0, 1] * ys + w[0, 2]
    sy = w[1, 0] * xs + w[1, 1] * ys + w[1, 2]
    grid = torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1)[None].expand(original.shape[0], -1, -1, -1)
    out = F.grid_sample(original.float(), grid.to(original.dtype) if original.dtype != torch.float32 else grid,
                        mode="bilinear", padding_mode="reflection", align_corners=True)
    return out.to(original.dtype), True


def light_lock(result, original, sigma_at_2048=12.0, strength=1.0, mode="edge-aware", align=True, eps=1e-3):
    """result, original: (B, 3, H, W) in 0..1. original may be any size; batch 1 is reused."""
    h, w = result.shape[2], result.shape[3]
    if original.shape[0] == 1 and result.shape[0] > 1:
        original = original.expand(result.shape[0], -1, -1, -1)
    if original.shape[2:] != result.shape[2:]:
        original = F.interpolate(original, size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    if align:
        original, _ = align_affine(original, result)
    sigma = sigma_at_2048 * min(h, w) / 2048.0
    if mode == "classic":
        low_res, low_org = gaussian_blur(result, sigma), gaussian_blur(original, sigma)
    else:
        g = _luma(result)
        r = max(1, int(round(2 * sigma)))
        low_res, low_org = guided_filter(g, result, r, eps), guided_filter(g, original, r, eps)
    return (result + strength * (low_org - low_res)).clamp(0.0, 1.0)
