"""Light Lock: keep a refiner's fine detail, take the broad light and colour back from the original.

    out = R - blur(R) + blur(A)

R = refined image, A = the original resized to R and lined up with it, blur = gaussian with
sigma given per 2048 px of R's short edge (so a setting acts the same at any size).

The alignment matters: refines move things by a few pixels (sometimes a lot more around hair and
faces). If the original's light is blurred from the wrong place it bleeds over edges and shows
as haze or glow. A is therefore warped onto R with an affine fit plus a smooth dense flow, both
estimated on small structure-only copies, before it is blurred. R itself is never warped or
filtered, so all of its detail stays.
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


def _luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _align_one(org, res):
    """org, res: (1, 3, H, W), same size. Returns org warped onto res, or None if opencv is missing."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    H, W = res.shape[2:]
    s = min(1.0, 1024.0 / max(H, W))
    small = lambda t: F.interpolate(_luma(t), scale_factor=s, mode="area", recompute_scale_factor=True)[0, 0].float().cpu().numpy()
    a, b = small(org), small(res)
    h, w = b.shape
    # 1) affine (ECC), original -> refine
    A = np.eye(2, 3, dtype=np.float32)
    try:
        _, A = cv2.findTransformECC(b, a, A, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
    except cv2.error:
        A = np.eye(2, 3, dtype=np.float32)
    a2 = cv2.warpAffine(a, A, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    # 2) smooth dense flow on structure-only copies (each divided by its own local contrast, so a
    #    change of light between the two pictures doesn't confuse it)
    def prep(g):
        g = g - cv2.GaussianBlur(g, (0, 0), 8)
        g = g / (np.sqrt(cv2.GaussianBlur(g * g, (0, 0), 8)) + 0.02)
        return np.clip(g * 48 + 128, 0, 255).astype(np.uint8)
    fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(prep(b), prep(a2), None)
    fl = cv2.GaussianBlur(fl, (0, 0), 4)            # move shapes, not texture
    # 3) one full-size sampling grid: refine pixel x -> original pixel A @ (x + flow(x))
    dev = org.device
    flt = torch.from_numpy(fl).to(dev).permute(2, 0, 1)[None]
    flt = F.interpolate(flt, size=(H, W), mode="bilinear", align_corners=False) / s
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    px, py = xs + flt[0, 0], ys + flt[0, 1]
    At = torch.from_numpy(A.copy()).to(dev); At[:, 2] /= s
    sx = At[0, 0] * px + At[0, 1] * py + At[0, 2]
    sy = At[1, 0] * px + At[1, 1] * py + At[1, 2]
    grid = torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1)[None]
    return F.grid_sample(org.float(), grid, mode="bilinear", padding_mode="reflection", align_corners=True).to(org.dtype)


def align(original, result):
    """Warp each original (already result-sized) onto its result. Unchanged if opencv is missing."""
    outs = []
    for i in range(result.shape[0]):
        o = _align_one(original[i:i + 1], result[i:i + 1])
        if o is None:
            print("[Light Lock] opencv not found, skipping align (pip install opencv-python-headless)")
            return original
        outs.append(o)
    return torch.cat(outs, 0)


def light_lock(result, original, sigma_at_2048=12.0, strength=1.0, do_align=True):
    """result, original: (B, 3, H, W) in 0..1. original may be any size; batch 1 is reused."""
    h, w = result.shape[2], result.shape[3]
    if original.shape[0] == 1 and result.shape[0] > 1:
        original = original.expand(result.shape[0], -1, -1, -1)
    if original.shape[2:] != result.shape[2:]:
        original = F.interpolate(original, size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    if do_align:
        original = align(original, result)
    sigma = sigma_at_2048 * min(h, w) / 2048.0
    return (result + strength * (gaussian_blur(original, sigma) - gaussian_blur(result, sigma))).clamp(0.0, 1.0)
