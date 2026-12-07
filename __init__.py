import torch
from .light_lock import light_lock

try:
    import comfy.model_management as mm
    def _device(): return mm.get_torch_device()
except Exception:
    def _device(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LightLock:
    """Fine detail from the refined image, broad light and colour from the original."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The refined / upscaled result."}),
            "original": ("IMAGE", {"tooltip": "The picture you started from. Any size, it is resized to match."}),
            "sigma_at_2048": ("FLOAT", {"default": 12.0, "min": 0.5, "max": 200.0, "step": 0.5,
                              "tooltip": "Blur size in px per 2048 px of short edge. Smaller = lock only the broadest light; larger = lock more (also locks bigger shapes). 12 is a good start, 30 is strong."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                         "tooltip": "1 = full lock, 0 = image unchanged."}),
        }}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "image/postprocessing"
    DESCRIPTION = "out = image - blur(image) + blur(original). Keeps the refiner's detail, puts the original's light, colour and tone back."

    def run(self, image, original, sigma_at_2048, strength):
        dev = _device()
        res = image.to(dev).permute(0, 3, 1, 2).float()
        org = original.to(dev).permute(0, 3, 1, 2).float()
        out = light_lock(res[:, :3], org[:, :3], sigma_at_2048, strength)
        if res.shape[1] > 3:
            out = torch.cat([out, res[:, 3:]], 1)
        return (out.permute(0, 2, 3, 1).cpu(),)


NODE_CLASS_MAPPINGS = {"LightLock": LightLock}
NODE_DISPLAY_NAME_MAPPINGS = {"LightLock": "Light Lock"}
