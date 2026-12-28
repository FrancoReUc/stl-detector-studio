"""Build docs/studio_demo.gif from a finished job: python scripts/make_gif.py [JOB_DIR]."""

import sys
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import synth  # noqa: E402

WIDTH, TILE, BAR = 960, 320, 56
INK, ORANGE = (30, 30, 30), (230, 159, 0)


def font(size):
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)


def canvas(caption, note=""):
    image = Image.new("RGB", (WIDTH, BAR + TILE), "white")
    draw = ImageDraw.Draw(image)
    draw.text((18, BAR // 2), caption, font=font(24), fill=INK, anchor="lm")
    draw.text((WIDTH - 18, BAR // 2), note, font=font(15), fill=(100, 100, 100), anchor="rm")
    return image


def render_mesh(tris, angle, size=TILE, scale=2):
    """Flat-shaded orthographic view with a depth buffer, so no GL is needed."""
    c, s = np.cos(angle), np.sin(angle)
    spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    c, s = np.cos(np.radians(-55)), np.sin(np.radians(-55))
    tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    points = tris @ (tilt @ spin).T
    side = size * scale
    image = np.full((side, side, 3), 255.0)
    depth = np.full((side, side), -np.inf)
    light = np.array([-0.4, 0.5, 0.77])
    for tri in points:
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = np.linalg.norm(normal)
        if length == 0:
            continue
        normal /= length if normal[2] >= 0 else -length
        xy = np.column_stack([tri[:, 0], -tri[:, 1]]) * side * 0.82 + side / 2
        low = np.maximum(np.floor(xy.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(xy.max(axis=0)).astype(int) + 1, side)
        (x0, y0), (x1, y1), (x2, y2) = xy
        area = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(area) < 1e-9:
            continue
        x, y = np.meshgrid(np.arange(low[0], high[0]) + 0.5, np.arange(low[1], high[1]) + 0.5)
        a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / area
        b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / area
        w = 1 - a - b
        z = a * tri[0, 2] + b * tri[1, 2] + w * tri[2, 2]
        window = (slice(low[1], high[1]), slice(low[0], high[0]))
        hit = (a >= -1e-6) & (b >= -1e-6) & (w >= -1e-6) & (z > depth[window])
        depth[window][hit] = z[hit]
        image[window][hit] = np.array([0, 114, 178]) * (0.45 + 0.65 * max(normal @ light, 0))
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


def training_tiles(data, count):
    """(plain, outlined) pairs of the first labelled training images."""
    tiles = []
    for path in sorted((data / "images" / "train").glob("*.jpg")):
        label = (data / "labels" / "train" / f"{path.stem}.txt").read_text().split()
        if not label:
            continue
        plain = Image.open(path).convert("RGB")
        outlined = plain.copy()
        points = [tuple(p) for p in np.array(label[1:], dtype=float).reshape(-1, 2) * synth.SIZE]
        draw = ImageDraw.Draw(outlined)
        draw.line(points + points[:1], fill=(0, 0, 0), width=11, joint="curve")
        draw.line(points + points[:1], fill=ORANGE, width=6, joint="curve")
        tiles.append(tuple(t.resize((TILE, TILE), Image.LANCZOS) for t in (plain, outlined)))
        if len(tiles) == count:
            break
    return tiles


def main():
    job = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "jobs" / "e62eda77cc0f"
    frames, times, pages = [], [], []

    def add(image, milliseconds):
        pages[-1].append(image.copy())
        times.append(milliseconds)

    tris = synth.read_stl(job / "object.stl")
    pages.append([])
    for angle in np.linspace(0, 2 * np.pi, 36, endpoint=False):
        frame = canvas("1/3  STL gear")
        frame.paste(render_mesh(tris, angle), ((WIDTH - TILE) // 2, BAR))
        add(frame, 80)

    tiles = training_tiles(job / "data", 6)
    for page in (tiles[:3], tiles[3:]):
        pages.append([])
        frame = canvas("2/3  Randomized renders with automatic masks")
        for i, (plain, _) in enumerate(page):
            frame.paste(plain, (i * TILE, BAR))
        add(frame, 700)
        for i, (_, outlined) in enumerate(page):
            frame.paste(outlined, (i * TILE, BAR))
            add(frame, 350)
        add(frame, 1500)

    sheet = Image.open(job / "detections.jpg").convert("RGB")
    sheet = sheet.resize((WIDTH, round(sheet.height * WIDTH / sheet.width)), Image.LANCZOS)
    pages.append([])
    frame = Image.new("RGB", (WIDTH, BAR + sheet.height), "white")
    draw = ImageDraw.Draw(frame)
    draw.text((18, BAR // 2), "3/3  Detections on validation images", font=font(24), fill=INK, anchor="lm")
    draw.text((WIDTH - 18, BAR // 2), "predicted masks and boxes", font=font(15), fill=(100, 100, 100), anchor="rm")
    frame.paste(sheet, (0, BAR))
    add(frame, 3500)

    # One palette per page, without dithering, keeps unchanged pixels identical within a page.
    for page in pages:
        sample = Image.new("RGB", (WIDTH, sum(f.height for f in (page[0], page[-1]))))
        sample.paste(page[0], (0, 0))
        sample.paste(page[-1], (0, page[0].height))
        palette = sample.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        frames += [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in page]
    height = max(f.height for f in frames)
    padded = []
    for f in frames:
        full = Image.new("P", (WIDTH, height), f.getpixel((0, 0)))
        full.putpalette(f.getpalette())
        full.paste(f, (0, 0))
        padded.append(full)
    frames = padded
    out = ROOT / "docs" / "studio_demo.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)
    print(f"{out.name}: {len(frames)} frames, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
