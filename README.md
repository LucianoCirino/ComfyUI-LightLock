# Light Lock

A small ComfyUI node for refines and upscales.

AI refiners and edit-model upscalers (H3 Image especially) add great fine detail, but they also drift the picture's overall look: skin goes redder and darker, a white sky turns grey, the mood light changes. Light Lock keeps the **fine detail from the refine** and puts the **broad light and colour of your original** back.

![pink light](examples/pink.jpg)

![pink light, wide](examples/pink_wide.jpg)

![floral](examples/floral.jpg)

Each row is one render. Light Lock is only a post step on it. The refine's hair and skin detail stays as it is; only the broad light and colour change.

## What it does

Split a picture into two layers:

- **light**: a very smooth version of the picture: brightness, colour, tone, soft shading.
- **detail**: the picture minus its light layer: edges, pores, hair, texture.

Light Lock keeps the refine's detail layer and swaps in the original's light layer:

```
out = refine - light(refine) + light(original)
      \_____ detail _______/   \__ original light __/
```

![layers](examples/layers.jpg)

The light layer is a plain gaussian blur. The one thing that makes it work on real refines is **alignment**. Refines shift, scale and slightly warp the picture by a few pixels. If the original's light is pasted back without lining it up, it bleeds across every edge that moved, which shows as haze or a glow around hair against a bright window.

So before the swap, the original is resized to the refine and lined up with it in two steps: an affine fit (opencv ECC) for the overall shift and scale, then a smooth optical flow (opencv DIS) for the small local warps. Both are measured on small copies and only the original is moved, so the refine's pixels are never resampled.

![align](examples/align.jpg)

With align off, the gold trim gets a pale halo and the finger gets a ghost edge. With align on, both are clean.

## Settings

| setting | default | what it does |
|---|---|---|
| `sigma_at_2048` | 12 | Size of the light layer, in px per 2048 px of short edge, so it acts the same at 4 MP or 32 MP. Smaller locks only the broadest light; larger locks more (bigger shapes start coming from the original). |
| `strength` | 1.0 | 1 = full lock, 0 = untouched, anything between blends. |
| `align` | on | Line the original up with the refine first (affine + smooth flow). Leave it on unless you know the two already match pixel for pixel. |

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/LucianoCirino/ComfyUI-LightLock
```

Restart ComfyUI. The node is **Light Lock** under `image/postprocessing`. Wiring: `image` = your refined / upscaled result, `original` = the picture you started from (any size), output to Save Image. Needs opencv for `align` (most ComfyUI installs already have it, otherwise `pip install opencv-python-headless`). A 32 MP image takes about 1 s on a GPU.

## When not to use it

- It makes the result match your original's light, so it can't be better than that. If the original is flat, hazy or blown out and the refine actually fixed that, use a lower `strength` or skip it.
- It needs the refine to be the same picture. It's not meant for edits that move or change things.

Made for H3 Image refines (Alex240z's edit-mode upscale), works on any refine or upscale that lines up with its input. MIT licensed.
