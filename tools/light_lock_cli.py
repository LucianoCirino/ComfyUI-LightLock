"""No ComfyUI needed:  python light_lock_cli.py result.png original.png out.png [sigma_at_2048] [strength]
Needs numpy + pillow only."""
import sys
import numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None
res_p, org_p, out_p = sys.argv[1:4]
sig2048 = float(sys.argv[4]) if len(sys.argv) > 4 else 12.0
strength = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
res = Image.open(res_p).convert("RGB")
org = Image.open(org_p).convert("RGB").resize(res.size, Image.LANCZOS)
sigma = sig2048 * min(res.size) / 2048.0
blur = lambda im: np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)), np.float32)
r = np.asarray(res, np.float32)
out = r + strength * (blur(org) - blur(res))
Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(out_p)
print("saved", out_p)
