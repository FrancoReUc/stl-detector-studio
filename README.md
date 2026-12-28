# STL detector studio

Drop an STL into a web page and get a YOLO11 segmentation model that finds that
object, exported to ONNX. No photos and no hand labelling: MuJoCo renders the
mesh with domain randomization, and its segmentation render provides the masks.

![From an STL gear to randomized renders to detections](docs/studio_demo.gif)

## How it works

1. **Normalize.** The uploaded STL is centred and scaled so its longest side is
   1 m, so the STL units do not matter.
2. **Render.** MuJoCo draws the object with a random pose, colour, camera, lights,
   floor, distracting shapes and background. Occluders, exposure, blur and noise
   are added on top.
3. **Label.** The segmentation render gives the object mask, minus the occluders,
   which becomes a YOLO polygon label.
4. **Train.** YOLO11n-seg is trained on those images at 640 x 640.
5. **Score and export.** The best weights are scored on separately rendered
   validation images and exported to ONNX.

![Training images with their label outlines](docs/gear_samples.jpg)

## Results

The example is the gear written by `tests/make_gear.py`: 2000 training images,
250 validation images and 20 epochs on an NVIDIA GeForce RTX 4070 SUPER (AMD
Ryzen 9 7900X), **2.7 minutes in total** for rendering, training, scoring and
export.

Scores are on **rendered validation images**, not on photos.

| Mask metric | Score |
|-------------|------:|
| Precision   | 0.995 |
| Recall      | 0.995 |
| mAP50       | 0.998 |
| mAP50-95    | 0.968 |

The raw numbers are in `docs/example/status.json`, and the per-epoch values
plotted below are in `docs/example/results.csv`.

![Validation mask metrics and training losses per epoch](docs/training_curves.png)

## Web interface

![Local web interface after a finished training job](docs/studio_ui.png)

## Run

Needs Linux with an NVIDIA GPU (MuJoCo renders through EGL).

```bash
pip install -r requirements.txt
python server.py          # then open http://127.0.0.1:8765
```

Before the first run, download `yolo11n-seg.pt` from
[Ultralytics](https://docs.ultralytics.com/tasks/segment/) into this folder. It
is not stored in git.

To try it without a CAD file, make a gear:

```bash
python tests/make_gear.py gear.stl
```

The server listens on this computer only and runs one job at a time. Each job
keeps its images, log and model in `jobs/`.

### Tests and figures

The tests run on the CPU in a few seconds, without training.

```bash
pip install pytest matplotlib
python -m pytest -q
python scripts/make_figures.py docs/example     # docs/training_curves.png
python scripts/make_gif.py jobs/<job id>        # docs/studio_demo.gif
```

Both scripts overwrite the files in `docs/` with the results of the given job.

## Project layout

```
server.py         local web server, one training job at a time
studio/synth.py   STL handling, randomized rendering, labels
studio/job.py     one job: render, train, score, export
web/index.html    the page
scripts/          chart and GIF for this README
tests/            pytest suite and the example gear generator
docs/             images used in this README
```

## Limitations

- The scores come from images made the same way as the training set. Nothing was
  tested on real photos.
- One object per model.
- STL has no colour or texture, so the model learns shape only. It will not tell
  apart two objects of the same shape.
- Symmetric or featureless parts are easy to confuse with other shapes.

## License

AGPL-3.0 (see `LICENSE`), because it builds on
[Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11.

**Keywords:** synthetic data generation, domain randomization, sim-to-real,
YOLO11, object detection, instance segmentation, STL, CAD to detector, MuJoCo,
ONNX, computer vision.
