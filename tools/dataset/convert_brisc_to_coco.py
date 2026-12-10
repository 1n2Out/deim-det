"""Create a separate, audited COCO detection copy of BRISC without editing it.

No engine/torch imports are required. Images are copied byte-for-byte, never
linked or moved. Each positive image gets ONE box around its entire foreground
mask: semantic mask components are not assumed to be independent instances.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image


CLASS_IDS = {"glioma": 0, "meningioma": 1, "pituitary": 2}
# Match the first three class colors in tools/inference/utils.py without
# importing its torch/cv2 dependencies into this standalone converter.
CLASS_COLORS = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
ALL_CLASSES = tuple(sorted((*CLASS_IDS, "no_tumor")))
CATEGORIES = [
    {"id": category_id, "name": name, "supercategory": "brain_tumor"}
    for name, category_id in CLASS_IDS.items()
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_OUTPUT_DIR = Path("../datasets/det/brisc2025_detection")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_inventory(root: Path) -> dict:
    """Read all source files, including images, masks and original metadata."""
    inventory = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            if path.is_symlink():
                raise ValueError(f"Source symlinks are not supported: {path}")
            inventory[path.relative_to(root).as_posix()] = {
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    return inventory


def validate_source_manifest(root: Path, inventory: dict) -> int:
    """Validate the release manifest if supplied, without modifying it."""
    for name in ("manifest.csv", "manifest.json"):
        checksum = root / f"{name}.sha256"
        if checksum.exists():
            expected = checksum.read_text(encoding="utf-8-sig").split()[0]
            if inventory.get(name, {}).get("sha256") != expected:
                raise ValueError(f"Source metadata checksum mismatch: {name}")
    manifest = root / "manifest.csv"
    if not manifest.exists():
        return 0
    checked = 0
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            relative = Path(row["relative_path"].replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe source manifest path: {relative}")
            actual = inventory.get(relative.as_posix())
            if actual is None or actual["sha256"] != row["sha256"]:
                raise ValueError(f"Source file checksum mismatch: {relative}")
            if actual["size"] != int(row["file_size_bytes"]):
                raise ValueError(f"Source file size mismatch: {relative}")
            checked += 1
    return checked


def mask_bbox(mask_path: Path, expected_size: tuple, threshold: int = 127) -> dict:
    """Use inclusive pixel support but COCO's exclusive right/bottom extent."""
    if not 0 <= threshold < 255:
        raise ValueError("mask threshold must be in [0, 254]")
    with Image.open(mask_path) as mask:
        if mask.size != expected_size:
            raise ValueError(f"Mask/image size mismatch: {mask_path}")
        values = np.asarray(mask)
        if values.ndim != 2 or values.dtype != np.uint8:
            raise ValueError(f"Expected an 8-bit single-channel mask: {mask_path}")
        foreground = values > threshold
        ys, xs = np.nonzero(foreground)
        if not len(xs):
            raise ValueError(f"Empty tumor mask after thresholding: {mask_path}")
        left, top = int(xs.min()), int(ys.min())
        right, bottom = int(xs.max()) + 1, int(ys.max()) + 1
        return {
            "bbox": [left, top, right - left, bottom - top],
            "foreground_pixels": int(foreground.sum()),
            "ignored_low_gray_pixels": int(((values > 0) & ~foreground).sum()),
        }


def discover_samples(root: Path, inventory: dict, threshold: int) -> list[dict]:
    samples = []
    for split in ("train", "test"):
        folder = root / "classification_task" / split
        actual_classes = {p.name for p in folder.iterdir() if p.is_dir()}
        if actual_classes != set(ALL_CLASSES):
            raise ValueError(f"Unexpected {split} class folders: {actual_classes}")
        names = set()
        for class_name in ALL_CLASSES:
            paths = sorted((folder / class_name).rglob("*"))
            images = [p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
            if not images:
                raise ValueError(f"No images in {split}/{class_name}")
            for image_path in images:
                if image_path.name in names:
                    raise ValueError(f"Duplicate output filename in {split}: {image_path.name}")
                names.add(image_path.name)
                relative = image_path.relative_to(root).as_posix()
                with Image.open(image_path) as image:
                    image.load()  # Detect corrupted/truncated images before copying.
                    width, height = image.size
                sample = {
                    "id": len(samples) + 1,
                    "source_split": split,
                    "class_name": class_name,
                    "category_id": CLASS_IDS.get(class_name),
                    "source_image": relative,
                    "file_name": f"{split}/{image_path.name}",
                    "width": width,
                    "height": height,
                    "sha256": inventory[relative]["sha256"],
                    "mask": None,
                    "bbox": None,
                    "foreground_pixels": 0,
                    "ignored_low_gray_pixels": 0,
                }
                mask_path = root / "segmentation_task" / split / "masks" / f"{image_path.stem}.png"
                if class_name != "no_tumor":
                    paired = root / "segmentation_task" / split / "images" / image_path.name
                    paired_relative = paired.relative_to(root).as_posix()
                    if inventory.get(paired_relative, {}).get("sha256") != sample["sha256"]:
                        raise ValueError(f"Missing or different segmentation image: {paired}")
                    if not mask_path.is_file():
                        raise ValueError(f"Missing tumor mask: {mask_path}")
                    sample.update(mask_bbox(mask_path, (width, height), threshold))
                    sample["mask"] = mask_path.relative_to(root).as_posix()
                elif mask_path.exists():
                    raise ValueError(f"Unexpected mask for no_tumor image; review manually: {mask_path}")
                samples.append(sample)
    return samples


def duplicate_groups(samples: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["sha256"]].append(sample)
    for group in groups.values():
        if len({s["class_name"] for s in group}) > 1:
            raise ValueError(f"Conflicting labels for identical images: {[s['source_image'] for s in group]}")
    return [group for _, group in sorted(groups.items()) if len(group) > 1]


def split_samples(samples: list[dict], val_ratio: float, seed: int) -> tuple:
    """Keep official test intact; split train by class and exact-byte hash group."""
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    test = [s for s in samples if s["source_split"] == "test"]
    test_hashes = {s["sha256"] for s in test}
    original_train = [s for s in samples if s["source_split"] == "train"]
    excluded = [s for s in original_train if s["sha256"] in test_hashes]
    candidates = [s for s in original_train if s["sha256"] not in test_hashes]
    rng = random.Random(seed)
    val_ids = set()
    for class_name in ALL_CLASSES:
        groups = defaultdict(list)
        for sample in candidates:
            if sample["class_name"] == class_name:
                groups[sample["sha256"]].append(sample)
        ordered = [group for _, group in sorted(groups.items())]
        if len(ordered) < 2:
            raise ValueError(f"Need at least two independent image hash groups for {class_name}")
        rng.shuffle(ordered)
        target = max(1, round(sum(map(len, ordered)) * val_ratio))
        selected_count = 0
        for group in ordered[:-1]:  # Always leave at least one group for training.
            if selected_count >= target:
                break
            val_ids.update(s["id"] for s in group)
            selected_count += len(group)
    train = [s for s in candidates if s["id"] not in val_ids]
    val = [s for s in candidates if s["id"] in val_ids]
    hashes = [{s["sha256"] for s in subset} for subset in (train, val, test)]
    if any(hashes[i] & hashes[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise AssertionError("Recommended splits contain overlapping exact image hashes")
    return original_train, train, val, test, excluded


def build_coco(samples: list[dict], split_name: str) -> dict:
    result = {
        "info": {
            "description": f"BRISC 2025 derived 2D detection: {split_name}",
            "version": "1.0",
            "bbox_policy": "one bounding box enclosing all thresholded tumor mask foreground",
        },
        "licenses": [],
        "categories": CATEGORIES,
        "images": [],
        "annotations": [],
    }
    for sample in samples:
        result["images"].append({
            key: sample[key] for key in ("id", "file_name", "width", "height")
        })
        if sample["bbox"] is not None:
            box = sample["bbox"]
            result["annotations"].append({
                "id": sample["id"],
                "image_id": sample["id"],
                "category_id": sample["category_id"],
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
                "segmentation": [],
            })
    validate_coco(result)
    return result


def validate_coco(coco: dict) -> None:
    images = {image["id"]: image for image in coco["images"]}
    annotations = coco["annotations"]
    if len(images) != len(coco["images"]):
        raise ValueError("Duplicate COCO image ids")
    if len({a["id"] for a in annotations}) != len(annotations):
        raise ValueError("Duplicate COCO annotation ids")
    for annotation in annotations:
        image = images[annotation["image_id"]]
        x, y, width, height = annotation["bbox"]
        if not (x >= 0 and y >= 0 and width > 0 and height > 0
                and x + width <= image["width"] and y + height <= image["height"]):
            raise ValueError(f"Invalid COCO bbox: {annotation}")
        if annotation["category_id"] not in CLASS_IDS.values():
            raise ValueError(f"Invalid category id: {annotation}")
        if annotation["area"] != width * height:
            raise ValueError(f"Invalid detection area: {annotation}")


def describe_split(samples: list[dict]) -> dict:
    return {
        "images": len(samples),
        "annotations": sum(s["bbox"] is not None for s in samples),
        "negative_images": sum(s["bbox"] is None for s in samples),
        "class_images": {name: sum(s["class_name"] == name for s in samples) for name in ALL_CLASSES},
    }


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_preview(source: Path, output: Path, subsets: dict, threshold: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    figure, axes = plt.subplots(4, 3, figsize=(10, 12))
    selected = []
    for row, class_name in enumerate(ALL_CLASSES):
        for col, split in enumerate(("train", "val", "test")):
            sample = next(s for s in subsets[split] if s["class_name"] == class_name)
            selected.append({"split": split, **sample})
            axis = axes[row, col]
            with Image.open(output / "images" / sample["file_name"]) as image:
                axis.imshow(image.convert("RGB"))
            if sample["mask"]:
                color = CLASS_COLORS[sample["category_id"]]
                with Image.open(source / sample["mask"]) as image:
                    foreground = np.asarray(image) > threshold
                overlay = np.zeros((*foreground.shape, 4), dtype=np.float32)
                overlay[foreground] = (*color, 0.25)
                axis.imshow(overlay)
                x, y, width, height = sample["bbox"]
                axis.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor=color, linewidth=1.4))
                axis.text(x, max(0, y - 2), sample["class_name"], fontsize=7, va="bottom",
                          color="black" if sample["category_id"] == 1 else "white",
                          bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.9, "pad": 1})
            axis.set_title(f"{split}: {class_name}\n{Path(sample['file_name']).name}", fontsize=7)
            axis.axis("off")
    figure.suptitle("BRISC multiclass detection: glioma = red; meningioma = green; pituitary = blue\n"
                   "Translucent regions = source mask; no_tumor = no box", fontsize=11)
    figure.tight_layout()
    figure.savefig(output / "preview.png", dpi=160)
    plt.close(figure)
    write_json(output / "preview_samples.json", selected)


def write_readme(output: Path, report: dict) -> None:
    rows = "\n".join(
        f"| {name} | {stats['images']} | {stats['annotations']} | {stats['negative_images']} |"
        for name, stats in report["splits"].items()
    )
    content = f"""# BRISC 2025：DEIM / COCO 检测数据集

源目录：`{report['source']}`。本目录是独立副本，图像逐字节复制，没有修改、移动或链接源数据。

## 标注规则

- 类别为 `0=glioma`、`1=meningioma`、`2=pituitary`；`no_tumor` 是空标注负样本，不是前景类。
- 科研任务采用多类别目标检测，保留每个框的 `category_id`，不合并为单一 `tumor` 类；框的可视化颜色为胶质瘤红色、脑膜瘤绿色、垂体瘤蓝色，并显示类别名称。颜色只影响展示，不改变标注坐标或训练标签。
- 灰度值 **>{report['mask_threshold']}** 才视为肿瘤前景。源 PNG 存在低灰度背景噪声，不能用 `mask != 0` 提框。
- 每张阳性图像用完整前景掩膜的一个外接水平框；未删除小连通域、未做形态学处理。语义掩膜不提供独立病灶实例 ID，因此不把连通域直接当成独立肿瘤。
- 框使用原图坐标 COCO `[x,y,width,height]`，右下界为最后一个前景像素加 1，`area=width*height`、`iscrowd=0`。
- 图像没有裁剪、缩放、重编码。只生成检测框，`segmentation=[]`，训练须 `return_masks: false`。

## 划分与复现

| 标注集 | 图像数 | 框数 | 负样本数 |
|---|---:|---:|---:|
{rows}

- `annotations/instances_train_original.json`：完整原始 train 划分，保留作对照，不推荐与原始 test 直接混用报告泛化结果。
- `annotations/instances_train.json` / `instances_val.json`：从原始 train 按类别分层、按图像 SHA-256 分组划分，验证比例约 {report['val_ratio']:.0%}，随机种子 {report['seed']}。
- 推荐 train/val 在划分前排除了与原始 test 字节级重复的 {len(report['excluded_train_test_duplicates'])} 条训练记录；这些图像仍保留在本目录副本及 original 标注中。
- `annotations/instances_test.json`：保持原始 test 不变；训练调参使用 val，不使用 test。
- 推荐 train/val/test 间字节级重复交集为 0。这不代表已排除近重复，也不代表患者级独立；源数据未提供可靠患者 ID。
- `images/train/` 放全部原始训练图像，`images/test/` 放原始测试图像；**val JSON 引用 images/train 中的图像**，无需再复制一套。
- 所有 JSON 的 `file_name` 均相对于本目录的 `images/`，各 loader 的 `img_folder` 应设为该共同根目录。

## 审计文件

- `conversion_report.json`：参数、统计、排除条目和完整性检查结果。
- `split_manifest.csv`：每张图像的原始/推荐划分、类别、来源、掩膜、框坐标和校验和。
- `duplicate_groups.json`：相同字节图像分组，包含原始 train/test 重复与组内重复。
- `source_files.sha256`：转换前原始目录全部文件的校验和；转换后重新校验，确认文件清单与内容均未变化。
- `converted_images.sha256`：独立副本的图像校验和，逐一与源图像核对。
- `preview.png` / `preview_samples.json`：有生成预览时，展示各类在 train/val/test 的图像、掩膜前景与框。

## 当前项目中的训练入口

使用默认输出位置 `{DEFAULT_OUTPUT_DIR.as_posix()}/` 时，在 `deim-det` 项目根目录运行：

```text
python train.py -c configs/brisc2025/deim_brisc2025.yml --seed 42
python train.py -c configs/brisc2025/deim_brisc2025_test.yml --test-only -r <训练所得权重路径>
```

训练配置使用 DEIM-D-FINE-N（HGNetv2-B0）。更换数据位置时同时调整 `configs/dataset/brisc2025_detection.yml` 与 `configs/brisc2025/deim_brisc2025_test.yml`。

数据来源及引用请沿用原 BRISC 2025 的论文与数据使用条款。本转换不改变其授权。
"""
    (output / "README.md").write_text(content, encoding="utf-8")


def convert_dataset(source, output, *, val_ratio=0.1, seed=42, mask_threshold=127, preview=False) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Output must be separate from, and not an ancestor/descendant of, the source")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output: {output}")
    print("Reading and hashing all original files...", flush=True)
    before = source_inventory(source)
    manifest_count = validate_source_manifest(source, before)
    print("Checking image/mask alignment and deriving boxes...", flush=True)
    samples = discover_samples(source, before, mask_threshold)
    duplicates = duplicate_groups(samples)
    original_train, train, val, test, excluded = split_samples(samples, val_ratio, seed)
    subsets = {"train_original": original_train, "train": train, "val": val, "test": test}

    output.mkdir(parents=True, exist_ok=False)
    try:
        (output / "annotations").mkdir()
        for split in ("train", "test"):
            (output / "images" / split).mkdir(parents=True)
        copied_checksums = []
        print(f"Copying and verifying {len(samples)} independent image files...", flush=True)
        for sample in samples:
            destination = output / "images" / sample["file_name"]
            shutil.copyfile(source / sample["source_image"], destination)
            if sha256_file(destination) != sample["sha256"]:
                raise ValueError(f"Copied image checksum mismatch: {destination}")
            copied_checksums.append(f"{sample['sha256']}  images/{sample['file_name']}\n")
        for split, subset in subsets.items():
            annotation_path = output / "annotations" / f"instances_{split}.json"
            write_json(annotation_path, build_coco(subset, split))
            validate_coco(json.loads(annotation_path.read_text(encoding="utf-8")))
        assignments = {s["id"]: name for name in ("train", "val", "test") for s in subsets[name]}
        fields = ["id", "source_split", "recommended_split", "class_name", "category_id", "file_name",
                  "source_image", "mask", "sha256", "width", "height", "bbox", "foreground_pixels",
                  "ignored_low_gray_pixels"]
        with (output / "split_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for sample in samples:
                writer.writerow({**sample, "recommended_split": assignments.get(sample["id"], "excluded_train_test_duplicate")})
        write_json(output / "duplicate_groups.json", duplicates)
        (output / "source_files.sha256").write_text(
            "".join(f"{value['sha256']}  {name}\n" for name, value in before.items()), encoding="utf-8"
        )
        (output / "converted_images.sha256").write_text("".join(copied_checksums), encoding="utf-8")
        if preview:
            write_preview(source, output, subsets, mask_threshold)
        print("Rehashing all original files to confirm no changes...", flush=True)
        after = source_inventory(source)
        if before != after:
            raise ValueError("Source inventory changed during conversion; inspect source_files.sha256")
        report = {
            "status": "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": source.as_posix(), "output": output.as_posix(),
            "seed": seed, "val_ratio": val_ratio, "mask_threshold": mask_threshold,
            "categories": CATEGORIES,
            "box_policy": "one box enclosing all mask pixels strictly greater than threshold; no component filtering",
            "area_policy": "bbox width * bbox height",
            "source_manifest_rows_verified": manifest_count,
            "source_file_count": len(before), "source_unchanged": True,
            "copied_images_verified": len(samples),
            "splits": {name: describe_split(subset) for name, subset in subsets.items()},
            "exact_duplicate_groups": len(duplicates),
            "cross_original_train_test_duplicate_groups": sum(len({s['source_split'] for s in g}) > 1 for g in duplicates),
            "excluded_train_test_duplicates": [s["source_image"] for s in excluded],
            "recommended_split_exact_hash_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
            "ignored_low_gray_pixels": sum(s["ignored_low_gray_pixels"] for s in samples),
            "limitations": ["No patient identifiers; patient-disjointness cannot be established", "Near duplicates not removed", "Semantic masks do not establish independent lesion instances"],
        }
        write_json(output / "conversion_report.json", report)
        write_readme(output, report)
        print(json.dumps(report["splits"], ensure_ascii=False, indent=2), flush=True)
        return report
    except Exception as error:
        (output / "CONVERSION_FAILED.txt").write_text(str(error) + "\n", encoding="utf-8")
        raise


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original BRISC root containing both task folders")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-threshold", type=int, default=127, help="Foreground pixels must be strictly above this gray value")
    parser.add_argument("--skip-preview", action="store_true")
    args = parser.parse_args(argv)
    convert_dataset(args.source, args.output, val_ratio=args.val_ratio, seed=args.seed,
                    mask_threshold=args.mask_threshold, preview=not args.skip_preview)


if __name__ == "__main__":
    main()
