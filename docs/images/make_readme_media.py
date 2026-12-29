"""Make the README banner and the gallery clips from existing SoftFlow media.

    python docs/images/make_readme_media.py

Needs ffmpeg and Pillow. Nothing is simulated here:
- docs/images/gallery/{deformability,drug_release,quasi2d_pancakes}.gif are cut
  from docs/videos/softflow_demo.mp4 (made by make_demo.py);
- docs/images/softflow_banner.png tiles the stills made by make_media.py and
  one frame of the quasi-2D clip under the SoftFlow name;
- docs/images/softflow_social_preview.png is the same at 1280 x 640, the size
  GitHub asks for in Settings > Social preview.
"""
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
VIDEO = os.path.join(ROOT, "docs", "videos", "softflow_demo.mp4")
GALLERY = os.path.join(HERE, "gallery")
BG = (27, 27, 27)                       # background of the demo video and stills
FONTS = "/usr/share/fonts/opentype/inter/"   # Inter; any sans font will do

# (name, start s, length s) of segments in softflow_demo.mp4 (v2.0.2)
CLIPS = [("deformability", 2.6, 5.8), ("drug_release", 14.85, 4.8),
         ("quasi2d_pancakes", 31.1, 6.1)]


def content_box(png):
    """Bounding box of everything that is not the letterbox background."""
    a = np.asarray(Image.open(png).convert("RGB")).astype(int)
    mask = np.abs(a - np.array(BG)).sum(2) > 12
    ys, xs = np.where(mask)
    return xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1


def clips():
    os.makedirs(GALLERY, exist_ok=True)
    for name, ss, t in CLIPS:
        last = os.path.join(GALLERY, f"_{name}_last.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(ss + t - 0.2),
                        "-i", VIDEO, "-frames:v", "1", last], check=True)
        x, y, w, h = content_box(last)
        os.remove(last)
        vf = (f"crop={w}:{h}:{x}:{y},fps=8,scale=480:-1:flags=lanczos,split[a][b];"
              "[a]palettegen=max_colors=96:stats_mode=diff[p];"
              "[b][p]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(ss), "-t", str(t),
                        "-i", VIDEO, "-vf", vf, os.path.join(GALLERY, f"{name}.gif")], check=True)


def domain(im):
    """Crop a still to its simulation panel (the block of full-width rows)."""
    im = im.convert("RGB")
    diff = np.abs(np.asarray(im).astype(float) - np.array(BG)).sum(2) > 30
    rows = diff.mean(1) > 0.9
    best, cur, start = (0, 0), 0, 0
    for i, r in enumerate(rows):
        cur = cur + 1 if r else 0
        if cur == 1:
            start = i
        if cur > best[1] - best[0]:
            best = (start, start + cur)
    xs = np.where(diff[best[0]:best[1]].mean(0) > 0.9)[0]
    return im.crop((xs[0] + 3, best[0] + 3, xs[-1] - 2, best[1] - 2))


def fit(im, w, h, fx=0.5):
    r = max(w / im.width, h / im.height)
    im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
    x0, y0 = int((im.width - w) * fx), (im.height - h) // 2
    return im.crop((x0, y0, x0 + w, y0 + h))


def logo(size):
    """A capsule tank-treading in shear: the SoftFlow mark."""
    s = 4 * size
    m = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(m)
    blue, w = (120, 170, 230), s // 50
    d.line((0.12 * s, 0.10 * s, 0.86 * s, 0.10 * s), fill=blue, width=w)
    d.polygon([(0.92 * s, 0.10 * s), (0.84 * s, 0.06 * s), (0.84 * s, 0.14 * s)], fill=blue)
    d.line((0.14 * s, 0.90 * s, 0.88 * s, 0.90 * s), fill=blue, width=w)
    d.polygon([(0.08 * s, 0.90 * s), (0.16 * s, 0.86 * s), (0.16 * s, 0.94 * s)], fill=blue)
    cap = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    c = ImageDraw.Draw(cap)
    c.ellipse((0.12 * s, 0.30 * s, 0.88 * s, 0.70 * s), fill=(255, 127, 14),
              outline=(255, 255, 255), width=s // 36)
    c.ellipse((0.66 * s, 0.30 * s, 0.74 * s, 0.38 * s), fill=(255, 255, 255))
    m.alpha_composite(cap.rotate(28, resample=Image.BICUBIC))
    return m.resize((size, size), Image.LANCZOS)


def panels():
    q2d = Image.open(os.path.join(GALLERY, "quasi2d_pancakes.gif"))
    frames = [f.convert("RGB") for f in ImageSequence.Iterator(q2d)]
    panels = [(Image.open(os.path.join(HERE, "tank_treading.png")), 0.5),
              (Image.open(os.path.join(HERE, "margination.png")), 0.3),
              (Image.open(os.path.join(HERE, "adhesion.png")), 0.55),
              (frames[-1], 0.55)]
    return [(domain(im), fx) for im, fx in panels]


def rounded(tile):
    m = Image.new("L", tile.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, tile.width - 1, tile.height - 1), radius=14, fill=255)
    return m


def chips(d, x, y, font):
    for t, col in (("2D", (70, 140, 230)), ("quasi-2D", (60, 190, 140)),
                   ("3D fluid · new", (255, 127, 14))):
        w = d.textlength(t, font=font) + 28
        d.rounded_rectangle((x, y, x + w, y + 38), radius=19, outline=col, width=2)
        d.text((x + 14, y + 5), t, font=font, fill=col)
        x += w + 12


def banner(tiles):
    W, H = 1800, 470
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    big = ImageFont.truetype(FONTS + "InterDisplay-Bold.otf", 104)
    sub = ImageFont.truetype(FONTS + "Inter-Regular.otf", 30)
    chip = ImageFont.truetype(FONTS + "Inter-Medium.otf", 22)
    mk = logo(200)
    img.paste(mk, (30, 18), mk)
    d.text((250, 34), "SoftFlow", font=big, fill=(245, 245, 245))
    d.text((256, 160), "Lattice Boltzmann + immersed boundary simulations of soft "
           "particles in microfluidic flow", font=sub, fill=(170, 170, 170))
    chips(d, 1290, 62, chip)
    gap, top, ph = 16, 236, 200
    pw = (W - 80 - 3 * gap) // 4
    for k, (im, fx) in enumerate(tiles):
        tile = fit(im, pw, ph, fx)
        img.paste(tile, (40 + k * (pw + gap), top), rounded(tile))
    img.save(os.path.join(HERE, "softflow_banner.png"), optimize=True)


def social(tiles):
    W, H = 1280, 640
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    big = ImageFont.truetype(FONTS + "InterDisplay-Bold.otf", 92)
    sub = ImageFont.truetype(FONTS + "Inter-Regular.otf", 27)
    chip = ImageFont.truetype(FONTS + "Inter-Medium.otf", 22)
    mk = logo(150)
    img.paste(mk, (48, 30), mk)
    d.text((220, 38), "SoftFlow", font=big, fill=(245, 245, 245))
    d.text((224, 148), "Lattice Boltzmann + immersed boundary simulations",
           font=sub, fill=(170, 170, 170))
    d.text((224, 182), "of soft particles in microfluidic flow", font=sub, fill=(170, 170, 170))
    chips(d, 735, 64, chip)
    gap, left, top = 16, 48, 250
    pw, ph = (W - 2 * left - gap) // 2, (H - top - 40 - gap) // 2
    for k, (im, fx) in enumerate(tiles):
        tile = fit(im, pw, ph, fx)
        img.paste(tile, (left + (k % 2) * (pw + gap), top + (k // 2) * (ph + gap)), rounded(tile))
    img.save(os.path.join(HERE, "softflow_social_preview.png"), optimize=True)


if __name__ == "__main__":
    clips()
    tiles = panels()
    banner(tiles)
    social(tiles)
