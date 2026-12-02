"""Turn generated character art into game sprites for docs/demo/pixel.html.

    uv run --with pillow --with numpy python tools/pixel_pipeline.py

Input:  art/raw/<fighter>/<pose>.png, one character on a flat magenta (#FF00FF) background (any size).
Output: docs/demo/sprites/<fighter>_<team>_<pose>.png and docs/demo/sprites/manifest.json.

Steps: key out the magenta (and its pink fringe), crop to the character, shrink to game height, cut alpha to fully
on/off, limit the palette, add a 1px ink outline, and make a blue-team copy by moving the red team colour to blue.
"""
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "art" / "raw", ROOT / "docs" / "demo" / "sprites"
HEIGHT = {"hercules": 58, "gaia": 54, "akira": 52}   # on-screen height in game pixels (heavier fighters stand taller)
KIND = {"hercules": "hercules", "gaia": "gaia", "akira": "akira"}  # which simulator character each one plays
INK = (26, 16, 32)


def key_out(img: Image.Image) -> Image.Image:
    a = np.asarray(img.convert("RGBA")).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    bg = (r > 170) & (b > 170) & (g < 110)                              # magenta and near-magenta
    fringe = (r > 140) & (b > 140) & (g < 140) & (np.abs(r - b) < 70)   # pink anti-aliased edge
    a[..., 3] = np.where(bg | fringe, 0, 255)
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def shrink(img: Image.Image, height: int) -> Image.Image:
    box = img.getbbox()
    img = img.crop(box)
    w = max(1, round(img.width * height / img.height))
    small = img.resize((w, height), Image.Resampling.BOX)
    a = np.asarray(small).copy()
    a[..., 3] = np.where(a[..., 3] >= 128, 255, 0)
    return Image.fromarray(a, "RGBA")


def limit_palette(img: Image.Image, colours=24) -> Image.Image:
    alpha = img.getchannel("A")
    q = img.convert("RGB").quantize(colors=colours, method=Image.Quantize.MEDIANCUT).convert("RGB")
    q.putalpha(alpha)
    return q


def outline(img: Image.Image) -> Image.Image:
    a = np.asarray(img).copy()
    pad = np.pad(a, ((1, 1), (1, 1), (0, 0)))
    on = pad[..., 3] > 0
    near = np.zeros_like(on)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        near |= np.roll(np.roll(on, dy, 0), dx, 1)
    edge = near & ~on
    pad[edge] = (*INK, 255)
    return Image.fromarray(pad, "RGBA")


def to_blue(img: Image.Image) -> Image.Image:
    a = np.asarray(img).astype(np.float32) / 255
    out = a.copy()
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            if a[y, x, 3] == 0:
                continue
            h, s, v = colorsys.rgb_to_hsv(*a[y, x, :3])
            if (h < 0.03 or h > 0.96) and s > 0.6 and v > 0.3:    # the red team colour, not skin or beard
                out[y, x, :3] = colorsys.hsv_to_rgb(0.58, min(1, s * 0.9), v)
    return Image.fromarray((out * 255).astype(np.uint8), "RGBA")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for folder in sorted(p for p in RAW.iterdir() if p.is_dir()):
        name = folder.name
        for src in sorted(folder.glob("*.png")):
            pose = src.stem
            red = outline(limit_palette(shrink(key_out(Image.open(src)), HEIGHT.get(name, 54))))
            for team, im in (("red", red), ("blue", to_blue(red))):
                im.save(OUT / f"{name}_{team}_{pose}.png")
            manifest.setdefault(KIND.get(name, name), {"name": name.upper(), "poses": []})["poses"].append(pose)
            print(f"{name}/{pose}: {red.width}x{red.height}")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("manifest:", manifest)


if __name__ == "__main__":
    main()
