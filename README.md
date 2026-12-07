# Light Lock

A tiny ComfyUI node (plus a no-ComfyUI script) for refines and upscales.

AI refiners and edit-model upscalers, H3 Image especially, add great fine detail but tend to drift the overall picture: the exposure moves, skin tone warms up, eye colour darkens, shadows get heavier. Light Lock keeps the **fine detail from the refine** and takes the **broad light and colour back from your original**.

![face](examples/face.jpg)

![eyes](examples/eyes.jpg)

Same render both times, Light Lock is only a post step on it. Look at the eye colour, the brightness of the window light and the skin tone. (Small shape changes between the original and the refine come from the refiner itself; Light Lock doesn't move anything.)

## What it does

Every picture can be split into two layers:

- **light**: a heavily blurred copy. Overall brightness, colour, tone, soft shading.
- **detail**: the picture minus its blurred copy. Edges, pores, hair, texture, sharpness.

Light Lock swaps the light layer:

```
out = refine - blur(refine) + blur(original)
      \______ detail ______/   \___ light ___/
```

![layers](examples/layers.jpg)

The original is resized to the refine's size first, so you can feed it the small input you started from. It needs the two pictures to be lined up, which a refine or upscale of the same picture is. It's not meant for edits that move things around.

## Settings

| setting | default | what it does |
|---|---|---|
| `sigma_at_2048` | 12 | Blur size, in pixels per 2048 px of short edge, so it acts the same at 4 MP or 32 MP. Smaller locks only the broadest light. Bigger locks more, but bigger shapes also start coming from the original (softer). 12 is a good start, 30 is strong. |
| `strength` | 1.0 | 1 = full lock, 0 = untouched, anything in between blends. |

## Install

```
cd ComfyUI/custom_nodes
git clone <this repo>
```

Restart ComfyUI. The node is **Light Lock** under `image/postprocessing`. No extra dependencies.

Wiring: `image` = your refined / upscaled result, `original` = the picture you started from (any size), output goes to Save Image.

## Without ComfyUI

```
pip install numpy pillow
python tools/light_lock_cli.py refine.png original.png out.png 12 1.0
```

## Notes

- Made for H3 Image refines (Alex240z's edit-mode upscale), works on any refine or upscale where the result lines up with the original.
- If the refine fixed a real lighting problem you want to keep, use a lower `strength`.
- If the original is very low resolution, keep `sigma_at_2048` at 12 or above, or you'll lock in its blockiness.

MIT licensed.
