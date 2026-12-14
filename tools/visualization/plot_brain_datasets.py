"""Rebuild the two COCO dataset figure sets and their shared-scale comparisons."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "dataset_comparison"
SPLITS = {"train": "训练集", "val": "验证集", "test": "测试集"}
TUMORS = ("胶质瘤", "脑膜瘤", "垂体瘤")
# Map COCO category *names*, not category IDs. Ignore the unused objects parent.
DATASETS = {
    "brisc2025_detection": ("BRISC 2025", ("glioma", "meningioma", "pituitary"), TUMORS),
    "BrainTumor_detr": ("BrainTumor_detr", ("0", "1", "2"), TUMORS),
}
COLORS = ("#b44337", "#13765b", "#285ba1", "#637183")
INK, LINE = "#1d3041", "#98a7b5"
NORM = mpl.colors.PowerNorm(gamma=0.5, vmin=0, vmax=11)


def summarize(folder, names):
    counts = []
    train = [[] for _ in names]
    for split in SPLITS:
        path = ROOT / "dataset" / folder / "annotations" / f"instances_{split}.json"
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        classes = {c["id"]: c["name"] for c in data["categories"]}
        images = {i["id"]: i for i in data["images"]}
        if len(images) != len(data["images"]):
            raise ValueError(f"Duplicate image IDs in {path}")
        # Unannotated images occupy the final segment. Count each image once.
        labels = dict.fromkeys(images, len(names))
        for ann in data["annotations"]:
            idx = names.index(classes[ann["category_id"]])
            key = ann["image_id"]
            if labels[key] not in (idx, len(names)):
                raise ValueError(f"Multiple image classes in {path}, image {key}")
            labels[key] = idx
            if split == "train":
                image = images[key]
                W, H = image["width"], image["height"]
                x, y, w, h = ann["bbox"]
                # Use the original COCO box, including fractional widths and heights.
                train[idx].append(((x + w / 2) / W, (y + h / 2) / H, 100 * w * h / (W * H)))
        counts.append(np.bincount(list(labels.values()), minlength=len(names) + 1))

    quantiles, grids = [], []
    for boxes in train:
        x, y, area = np.array(boxes).T
        quantiles.append(np.percentile(area, [10, 25, 50, 75, 90]))
        hist = np.histogram2d(y, x, bins=20, range=((0, 1), (0, 1)))[0]
        if hist.sum() != len(boxes):
            raise ValueError("Box center outside image")
        grids.append((len(boxes), hist * 100 / len(boxes)))
    if max(q[-1] for q in quantiles) > 15 or max(g.max() for _, g in grids) > NORM.vmax:
        raise ValueError("Increase the shared axes to fit these annotations")
    return np.array(counts), quantiles, grids


def draw_split(fig, labels, counts, quantiles, grids):
    left = fig.add_axes([0.077, 0.26, 0.378, 0.638])
    right = fig.add_axes([0.596, 0.26, 0.378, 0.638])
    for ax in (left, right):
        ax.set_ylim(2.5, -0.5)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.grid(axis="x", color="#dfe7ef", linewidth=0.65)
        ax.set_axisbelow(True)
    left.set_title("（a）各划分的图像类别构成", pad=10)
    left.set_xticks(range(0, 101, 20))
    left.set_xlim(0, 100)
    left.set_xlabel("图像占比（%）")
    totals = counts.sum(axis=1)
    left.set_yticks(range(3), [f"{s}\n({n:,})" for s, n in zip(SPLITS.values(), totals)])
    for row, values in enumerate(100 * counts / totals[:, None]):
        offset = 0
        for share, color in zip(values, COLORS):
            if share:
                left.barh(row, share, left=offset, height=0.53, color=color, edgecolor="white")
                left.text(offset + share / 2, row, f"{share:.1f}", color="white",
                          ha="center", va="center", fontsize=9.5)
            offset += share
    negative = "无肿瘤" if counts[:, -1].sum() else "无肿瘤（0 张）"
    handles = [Patch(color=c, label=l) for c, l in zip(COLORS, (*labels, negative))]
    left.legend(handles=handles, ncol=4, loc="center", bbox_to_anchor=(0.5, -0.302),
                frameon=False, handlelength=1, handletextpad=0.4, columnspacing=1, fontsize=9)

    right.set_title("（b）训练集标注框相对面积分布", pad=10)
    right.set_yticks(range(3), labels)
    right.set_xticks(range(0, 16, 3))
    right.set_xlim(0, 15)
    right.set_xlabel("标注框面积占图像面积的比例（%）")
    for row, (p10, q1, med, q3, p90) in enumerate(quantiles):
        color = COLORS[row]
        right.hlines(row, p10, p90, color=color, lw=1.4)
        right.vlines([p10, p90], row - 0.075, row + 0.075, color=color, lw=1.4)
        right.barh(row, q3 - q1, left=q1, height=0.28, color=color)
        right.scatter(med, row, s=34, facecolor="white", edgecolor=INK, zorder=3)
        right.text(med, row - 0.225, f"{med:.2f}%", ha="center", va="bottom", fontsize=10)
    right.text(0.5, -0.302, "细线为第 10 至 90 百分位，粗条为四分位距，圆点为中位数",
               transform=right.transAxes, ha="center", va="center", fontsize=9)


def draw_centers(fig, labels, counts, quantiles, grids):
    ticks = np.linspace(0, 1, 5)
    edges = np.linspace(0, 1, 21)
    for idx, (label, (n, grid)) in enumerate(zip(labels, grids)):
        ax = fig.add_axes([0.065 + idx * 0.292, 0.17, 0.226, 0.7232])
        im = ax.pcolormesh(edges, edges, grid, norm=NORM, cmap="Blues",
                           edgecolors="face", linewidth=0.08)
        ax.set_ylim(1, 0)
        ax.set_aspect("equal")
        ax.set_title(f"{label}（{n:,} 个框）", pad=10, fontsize=11)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks] if idx == 0 else [])
        ax.tick_params(labelsize=9.5)
        if idx == 0:
            ax.set_ylabel("归一化纵坐标")
        if idx == 1:
            ax.set_xlabel("归一化横坐标", labelpad=3)
    cax = fig.add_axes([0.91, 0.17, 0.012, 0.7232])
    bar = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 2, 5, 8, 11], format="%.1f")
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.solids.set_linewidth(0.08)
    bar.outline.set_visible(False)
    bar.set_label("网格内标注框占该类的比例（%）")


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 12, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": LINE, "axes.linewidth": 0.65,
        "xtick.major.size": 0, "ytick.major.size": 0, "svg.fonttype": "path",
    })
    datasets = [(folder, title, labels, summarize(folder, names))
                for folder, (title, names, labels) in DATASETS.items()]
    for stem, draw, size in [("01_split_and_scale", draw_split, (9.4, 4)),
                             ("02_class_centers", draw_centers, (10, 3.125))]:
        width, height = size
        both = plt.figure(figsize=(width, 2 * (height + 0.36)))
        rows = both.subfigures(2, 1, hspace=0)
        for row, (folder, title, labels, stats) in zip(rows, datasets):
            single = plt.figure(figsize=size)
            draw(single, labels, *stats)
            save(single, OUT / folder / stem)
            heading, body = row.subfigures(2, 1, height_ratios=[0.36, height], hspace=0)
            heading.set_facecolor("#edf2f7")
            caption = f"{title}  ·  训练集" if draw == draw_centers else title
            heading.text(0.5, 0.5, caption, fontsize=12, weight="bold", ha="center", va="center")
            draw(body, labels, *stats)
        (OUT / "preview").mkdir(parents=True, exist_ok=True)
        both.savefig(OUT / "preview" / f"{stem}.png", dpi=120)
        save(both, OUT / stem)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    main()
