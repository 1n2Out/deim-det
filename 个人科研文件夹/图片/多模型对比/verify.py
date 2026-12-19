"""Verify BRISC test inputs, compute COCO AP on unfiltered detections and cache boxes."""
import csv
import hashlib
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "dataset/brisc2025_detection"
YOLO = ROOT.parent / "ultralytics-yolo11-main"
OUT = ROOT / "outputs/brisc2025/visual_comparison"
ANNOT = DATA / "annotations/instances_test.json"
SOURCES = {
    "YOLO11n": YOLO / "outputs/brisc2025/yolo11n_test/predictions.json",
    "DEIMv2": ROOT / "outputs/brisc2025/deimv2_hgnetv2_n_eval/pred_bbox.json",
    "RT-DETRv3": ROOT / "outputs/brisc2025/rtdetrv3_r18_eval/pred_bbox.json",
    "DEIM-D-FINE": ROOT / "outputs/brisc2025/baseline_eval/pred_bbox.json",
    "Ours": ROOT / "outputs/brisc2025/full_eval/pred_bbox.json",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(gt, name, path):
    rows = json.loads(path.read_bytes())
    ids = {r["image_id"] for r in rows}
    assert ids <= gt.imgs.keys() and {r["category_id"] for r in rows} == {0, 1, 2}
    if name != "YOLO11n":
        assert len(ids) == 1000 and len(rows) <= 300000
    retained = [{k: r[k] for k in ("image_id","category_id","bbox","score")}
                for r in rows if r["score"] >= .1]
    ev = COCOeval(gt, gt.loadRes(rows), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return [name, len(ids), len(rows), *ev.stats[:3], digest(path)], retained


def main():
    ydata = YOLO / "dataset/brisc2025_detection"
    assert digest(ANNOT) == digest(ROOT.parent / "datasets/det/brisc2025_detection/annotations/instances_test.json")
    assert digest(ANNOT) == json.loads((ydata / "conversion.json").read_text())["test"]["annotation_sha256"]
    gt = COCO(str(ANNOT))
    assert len(gt.imgs) == 1000 and len(gt.anns) == 860
    assert all(len(gt.imgToAnns[i]) <= 1 for i in gt.imgs)
    assert [gt.cats[k]["name"] for k in range(3)] == ["glioma", "meningioma", "pituitary"]
    for im in gt.imgs.values():
        assert (DATA / "images" / im["file_name"]).samefile(ydata / "images" / im["file_name"])
    OUT.mkdir(parents=True, exist_ok=True)
    summary, boxes = [], {}
    for name, path in SOURCES.items():
        print(name, path)
        row, boxes[name] = evaluate(gt, name, path)
        summary.append(row)
    (OUT / "detections_ge_010.json").write_text(json.dumps(boxes))
    with (HERE / "coco_test.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model","ids_with_boxes","raw_boxes","AP","AP50","AP75","prediction_sha256"])
        writer.writerows(summary)


if __name__ == "__main__":
    main()
