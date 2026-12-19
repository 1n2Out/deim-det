"""Per-image screening for BRISC2025, whose positive images each have one GT."""
import csv
import json
from collections import Counter
from verify import ANNOT, HERE, OUT, SOURCES

TEST = json.loads(ANNOT.read_text())
IMAGES = {x["id"]: x for x in TEST["images"]}
GT = {x["image_id"]: x for x in TEST["annotations"]}
CLASSES = [c["name"] for c in TEST["categories"]]
MODELS = list(SOURCES)
PRED = {i: {m: [] for m in MODELS} for i in IMAGES}
for model, rows in json.loads((OUT / "detections_ge_010.json").read_text()).items():
    for box in rows:
        PRED[box["image_id"]][model].append(box)


def iou(a, b):
    x,y,w,h = a
    X,Y,W,H = b
    inter = max(0, min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return inter/(w*h+W*H-inter)


def metrics(i, model, threshold):
    g = GT.get(i)
    boxes = [r for r in PRED[i][model] if r["score"] >= threshold]
    overlaps = [(iou(r["bbox"], g["bbox"]),r) for r in boxes] if g else []
    best = max((v for v,r in overlaps if r["category_id"] == g["category_id"]), default=0)
    tp = int(best >= .5)
    fp = len(boxes)-tp
    fn = int(bool(g))-tp
    if not g:
        status = "FP" if fp else "TN"
    elif tp:
        status = "TP+FP" if fp else "TP"
    elif not boxes:
        status = "miss"
    elif any(v >= .5 for v,r in overlaps):
        status = "wrong_class"
    else:
        status = "unmatched"
    return dict(tp=tp, fp=fp, fn=fn, iou=best, status=status)


def grade(i, threshold, rt_allowance=0.):
    results = [metrics(i,m,threshold) for m in MODELS]
    ours = results[-1]
    errors = sum(bool(r["fp"] or r["fn"]) for r in results[:-1])
    margin = ours["iou"] - max(r["iou"] for r in results[:-1])
    other_best = max(r["iou"] for m,r in zip(MODELS, results) if m not in ("Ours","RT-DETRv3"))
    if ours["fp"] or ours["fn"] or margin < -rt_allowance or ours["iou"] < other_best:
        return None
    if not errors and margin == 0:
        return None
    group = "S" if errors >= 2 else "A" if errors else "B"
    return ("R" if margin < 0 else group),errors,margin,ours["iou"]


def screen():
    candidates = []
    with (OUT / "per_image_metrics.csv").open("w",newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id","file","model","tp","fp","fn","best_same_class_iou","status"])
        for i in IMAGES:
            for m in MODELS:
                writer.writerow([i,IMAGES[i]["file_name"],m,*metrics(i,m,.5).values()])
            result = grade(i,.5,.03)
            if not result:
                continue
            group,errors,margin,quality = result
            robust = all(grade(i,t,.03) for t in [.3,.4,.6,.7])
            label = CLASSES[GT[i]["category_id"]] if i in GT else "negative"
            candidates.append((group,errors,margin,quality,robust,i,label))
    candidates.sort(key=lambda r:("SABR".index(r[0]),-r[1],-r[4],-r[2],-r[3]))
    print(Counter(x[0] for x in candidates))
    with (HERE / "ranked_cases.csv").open("w",newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["grade","baselines_with_errors","iou_margin","ours_iou","also_at_03_04_06_07","id","gt_class","file"] +
                        [s for m in MODELS for s in [m+"_status",m+"_iou"]])
        for *vals,i,label in candidates:
            results = [metrics(i,m,.5) for m in MODELS]
            writer.writerow([*vals,i,label,IMAGES[i]["file_name"]] +
                            [s for r in results for s in [r["status"],r["iou"]]])


if __name__ == "__main__":
    screen()
