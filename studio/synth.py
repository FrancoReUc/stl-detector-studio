"""Domain-randomized renders of one STL mesh, with YOLO segmentation labels.

The mesh is scaled so that its longest side is 1 m, so STL units do not matter.
"""

import re
import struct
from multiprocessing import get_context
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SIZE = 640
MAX_FACES = 200_000          # MuJoCo limit for one STL mesh
MIN_AREA = 80                # pixels of the object below which an image gets no label
DISTRACTORS = 10
BLOCK = 100                  # images per worker job


def read_stl(path):
    """Triangles (n, 3, 3) of a binary or ASCII STL."""
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        count = struct.unpack("<I", raw[80:84])[0]
        if len(raw) == 84 + 50 * count:
            records = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                    offset=84)
            return records["v"].astype(np.float64)
    text = raw.decode("ascii", errors="ignore")
    values = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    if not values or len(values) % 3:
        raise ValueError("this file is not a readable STL")
    return np.array(values, dtype=np.float64).reshape(-1, 3, 3)


def normalize_stl(source, target):
    """Write a centred binary STL whose longest side is 1."""
    tris = read_stl(source)
    if not len(tris) or not np.isfinite(tris).all():
        raise ValueError("the STL has no valid triangles")
    if len(tris) > MAX_FACES:
        raise ValueError(f"the STL has {len(tris)} triangles; simplify it below {MAX_FACES}")
    low, high = tris.min(axis=(0, 1)), tris.max(axis=(0, 1))
    longest = float((high - low).max())
    if longest <= 0:
        raise ValueError("the STL has zero size")
    tris = (tris - (low + high) / 2) / longest
    records = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    records["v"] = tris
    Path(target).write_bytes(bytes(80) + struct.pack("<I", len(tris)) + records.tobytes())


def scene_xml():
    shapes = ("box", "cylinder", "sphere", "ellipsoid", "capsule")
    bodies = "".join(
        f'<body name="d{i}" mocap="true"><geom name="d{i}" type="{shapes[i % len(shapes)]}" size=".1 .1 .1" '
        f'contype="0" conaffinity="0"/></body>' for i in range(DISTRACTORS))
    return f"""<mujoco>
  <visual><global offwidth="{SIZE}" offheight="{SIZE}" fovy="45"/><quality shadowsize="2048" offsamples="4"/>
    <map znear="0.02" zfar="60"/><headlight ambient="0.3 0.3 0.3" diffuse="0.4 0.4 0.4"/></visual>
  <statistic extent="4" center="0 0 0"/>
  <asset><mesh name="object" file="object.stl"/></asset>
  <worldbody>
    <light name="key" pos="2 1 3" dir="-0.5 -0.3 -1" directional="true"/>
    <light name="fill" pos="-2 -1 2" dir="0.6 0.3 -1" directional="true" castshadow="false"/>
    <geom name="floor" type="plane" size="20 20 0.1" contype="0" conaffinity="0"/>
    <body name="object" mocap="true"><geom name="object" type="mesh" mesh="object" contype="0" conaffinity="0"/></body>
    {bodies}
  </worldbody>
</mujoco>"""


def look_camera(target, distance, azimuth, elevation):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = target
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    return camera


class Studio:
    def __init__(self, mesh_dir):
        stl = (Path(mesh_dir) / "object.stl").read_bytes()
        self.model = m = mujoco.MjModel.from_xml_string(scene_xml(), {"object.stl": stl})
        self.data = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, SIZE, SIZE)
        # Antialiasing blends segmentation ids at edges, so labels need their own context.
        samples, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.seg = mujoco.Renderer(m, SIZE, SIZE)
        self.seg.enable_segmentation_rendering()
        m.vis.quality.offsamples = samples
        self.object_geom = m.geom("object").id
        self.floor_geom = m.geom("floor").id

    def mocap(self, name):
        return self.model.body(name).mocapid[0]

    def pose(self, name, position, quat):
        i = self.mocap(name)
        self.data.mocap_pos[i], self.data.mocap_quat[i] = position, quat

    def randomize(self, rng, upright):
        m, d = self.model, self.data

        def random_quat():
            if upright:     # standing on the floor as modelled, turned about the vertical
                a = rng.uniform(0, 2 * np.pi)
                return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
            q = rng.normal(size=4)
            return q / np.linalg.norm(q)

        quat = random_quat()
        self.pose("object", (0, 0, 0), quat)
        mujoco.mj_forward(m, d)
        geom = self.object_geom
        mesh = m.geom_dataid[geom]
        start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        world = m.mesh_vert[start:start + count] @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]
        self.pose("object", (0, 0, -world[:, 2].min()), quat)
        height = float(world[:, 2].max() - world[:, 2].min())
        radius = float(np.abs(world[:, :2]).max())

        for i in range(DISTRACTORS):
            name = f"d{i}"
            size = rng.uniform(0.04, 0.3, 3)
            g = m.geom(name).id
            m.geom_size[g] = size
            m.geom_rbound[g] = float(np.linalg.norm(size))
            angle, away = rng.uniform(0, 2 * np.pi), rng.uniform(radius + 0.2, 2.6)
            shown = rng.random() < 0.65
            position = (away * np.cos(angle), away * np.sin(angle), rng.uniform(0.0, 0.7) if shown else -30.0)
            q = rng.normal(size=4)
            self.pose(name, position, q / np.linalg.norm(q))
            m.geom_rgba[g] = (*rng.random(3), 1.0)
        m.geom_rgba[self.floor_geom] = (*rng.random(3), 1.0)
        # Any colour: the detector must learn the shape.
        m.geom_rgba[geom] = (*rng.uniform(0.05, 1.0, 3), 1.0)
        m.light_dir[:] = np.column_stack([rng.uniform(-1, 1, (2, 2)), -rng.uniform(0.3, 1.0, 2)])
        m.light_diffuse[:] = rng.uniform(0.2, 0.9, (2, 1)) * rng.uniform(0.8, 1.0, (2, 3))
        m.vis.headlight.ambient[:] = rng.uniform(0.1, 0.55)
        m.vis.headlight.diffuse[:] = rng.uniform(0.1, 0.6)
        mujoco.mj_forward(m, d)
        target = np.array([0, 0, height / 2]) + rng.uniform(-0.35, 0.35, 3)
        return look_camera(target, rng.uniform(1.4, 4.5), rng.uniform(0, 360), -rng.uniform(5, 75))

    def render(self, camera):
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def masks(self, camera):
        """Object pixels and background pixels, from simulator truth."""
        self.seg.update_scene(self.data, camera=camera)
        out = self.seg.render()
        ids, kinds = out[..., 0], out[..., 1]
        is_geom = kinds == int(mujoco.mjtObj.mjOBJ_GEOM)
        return is_geom & (ids == self.object_geom), ~is_geom


def augment(rng, image, mask, background):
    """Noise backgrounds, occluders, exposure, blur and sensor noise."""
    image = image.copy()
    if rng.random() < 0.5:
        cells = rng.integers(0, 256, (*rng.integers(3, 40, 2), 3)).astype(np.uint8)
        mode = cv2.INTER_NEAREST if rng.random() < 0.5 else cv2.INTER_CUBIC
        image[background] = cv2.resize(cells, (SIZE, SIZE), interpolation=mode)[background]
    for _ in range(rng.integers(0, 4)):
        w, h = rng.integers(20, 150, 2)
        x, y = rng.integers(0, SIZE - w), rng.integers(0, SIZE - h)
        image[y:y + h, x:x + w] = rng.integers(0, 256, 3)
        mask[y:y + h, x:x + w] = False
    picture = Image.fromarray(image)
    for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        picture = enhance(picture).enhance(rng.uniform(0.5, 1.5))
    if rng.random() < 0.4:
        picture = picture.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.8)))
    noisy = np.asarray(picture, dtype=np.float32) + rng.normal(0.0, rng.uniform(0.0, 12.0), image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), mask


def polygon_label(mask):
    pieces, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pieces = [p for p in pieces if cv2.contourArea(p) >= MIN_AREA]
    if not pieces:
        return ""
    # A YOLO label is one polygon per object: close each visible piece and chain them.
    points = np.vstack([np.vstack([p, p[:1]]) for p in pieces]).reshape(-1, 2) / SIZE
    return "0 " + " ".join(f"{v:.5f}" for v in points.ravel())


def render_block(job):
    mesh_dir, data, split, start, count, upright, seed = job
    studio, rng = Studio(mesh_dir), np.random.default_rng([seed, start, split == "val"])
    for i in range(start, start + count):
        camera = studio.randomize(rng, upright)
        if rng.random() < 0.08:     # no object at all, to learn what it is not
            studio.pose("object", (0, 0, -40.0), (1, 0, 0, 0))
            mujoco.mj_forward(studio.model, studio.data)
        image = studio.render(camera)
        mask, background = studio.masks(camera)
        image, mask = augment(rng, image, mask, background)
        Image.fromarray(image).save(Path(data) / "images" / split / f"{i:05d}.jpg", quality=90)
        (Path(data) / "labels" / split / f"{i:05d}.txt").write_text(polygon_label(mask))
    return count


def make_dataset(job_dir, name, train, val, upright, workers=8, progress=lambda done, total: None):
    job_dir = Path(job_dir)
    data = job_dir / "data"
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (data / kind / split).mkdir(parents=True, exist_ok=True)
    jobs = [(str(job_dir), str(data), split, start, min(BLOCK, total - start), upright, 0)
            for split, total in (("train", train), ("val", val)) for start in range(0, total, BLOCK)]
    done = 0
    with get_context("spawn").Pool(workers) as pool:
        for count in pool.imap_unordered(render_block, jobs):
            done += count
            progress(done, train + val)
    # Without a "path" key Ultralytics resolves these against the folder of data.yaml.
    (data / "data.yaml").write_text(f"train: images/train\nval: images/val\nnames: ['{name}']\n")
    return data / "data.yaml"


def preview(data, out, count=8):
    """A sheet of training images with their labels drawn."""
    paths = sorted((Path(data) / "images" / "train").glob("*.jpg"))[:count]
    sheet = Image.new("RGB", (4 * 320, 320 * ((len(paths) + 3) // 4)))
    for i, path in enumerate(paths):
        image = np.array(Image.open(path))
        label = (Path(data) / "labels" / "train" / f"{path.stem}.txt").read_text().split()
        if label:
            points = (np.array(label[1:], dtype=float).reshape(-1, 2) * SIZE).astype(np.int32)
            cv2.polylines(image, [points], True, (213, 94, 0), 4)
        sheet.paste(Image.fromarray(image).resize((320, 320)), (i % 4 * 320, i // 4 * 320))
    sheet.save(out)
