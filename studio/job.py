"""One training job: python -m studio.job JOB_DIR. Progress goes to JOB_DIR/status.json."""

import json
import sys
import time
import traceback
from pathlib import Path

from studio import synth

ROOT = Path(__file__).resolve().parents[1]


class Status:
    def __init__(self, job_dir):
        self.path = job_dir / "status.json"
        self.state = json.loads(self.path.read_text())

    def set(self, **changes):
        self.state.update(changes)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.state))
        temp.replace(self.path)


def run(job_dir, status):
    options = status.state
    name = options["name"]
    started = time.time()
    status.set(stage="rendering", progress=0.0)
    data = synth.make_dataset(job_dir, name, options["images"], max(options["images"] // 8, 20), options["upright"],
                              progress=lambda done, total: status.set(progress=done / total))
    synth.preview(data.parent, job_dir / "samples.jpg")

    status.set(stage="training", progress=0.0, samples=True)
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "yolo11n-seg.pt"))
    model.add_callback("on_train_epoch_end",
                       lambda t: status.set(progress=(t.epoch + 1) / t.epochs, epoch=t.epoch + 1))
    model.train(data=str(data), epochs=options["epochs"], imgsz=synth.SIZE, batch=16, workers=4,
                project=str(job_dir / "runs"), name="train", exist_ok=True, seed=0, plots=False)

    status.set(stage="scoring", progress=0.0)
    best = YOLO(str(job_dir / "runs" / "train" / "weights" / "best.pt"))
    metrics = best.val(data=str(data), project=str(job_dir / "runs"), name="score", exist_ok=True, plots=False)
    precision, recall, ap50, ap = metrics.seg.class_result(0)
    images = sorted(str(p) for p in (data.parent / "images" / "val").glob("*.jpg"))[:8]
    from PIL import Image

    sheet = Image.new("RGB", (4 * 320, 2 * 320))
    for i, result in enumerate(best(images, verbose=False, conf=0.4)):
        sheet.paste(Image.fromarray(result.plot()[..., ::-1].copy()).resize((320, 320)), (i % 4 * 320, i // 4 * 320))
    sheet.save(job_dir / "detections.jpg")
    exported = best.export(format="onnx", imgsz=synth.SIZE, simplify=True)
    Path(exported).replace(job_dir / f"{name}.onnx")
    status.set(stage="done", progress=1.0, minutes=round((time.time() - started) / 60, 1),
               metrics={"precision": round(float(precision), 3), "recall": round(float(recall), 3),
                        "mAP50": round(float(ap50), 3), "mAP50-95": round(float(ap), 3)})


def main():
    job_dir = Path(sys.argv[1]).resolve()
    status = Status(job_dir)
    try:
        run(job_dir, status)
    except Exception as error:     # shown in the page
        traceback.print_exc()
        status.set(stage="failed", error=str(error))


if __name__ == "__main__":
    main()
