"""Assemble six-column figures directly from the test images and saved predictions."""
import csv
import math

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from screen import CLASSES, GT, HERE, IMAGES, MODELS, PRED, grade, metrics
from verify import DATA

mpl.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans"})
SIX_CASES = [5414, 5533, 5162, 5177, 5746, 5879]
COLORS = ["#ff3939", "#31ee71", "#2696ff"]
NAMES = ["Glioma", "Meningioma", "Pituitary"]
PAPER = HERE / "paper"


def panels(i):
    return [[GT[i]]] + [[r for r in PRED[i][m] if r["score"] >= .5] for m in MODELS]


def window(i, zoom):
    w, h = IMAGES[i]["width"], IMAGES[i]["height"]
    if not zoom:
        return 0,0,w,h
    # Keep all visible boxes in the common crop, including false positives.
    xywh = [r["bbox"] for panel in panels(i) for r in panel]
    left, top = min(b[0] for b in xywh),min(b[1] for b in xywh)
    right, bottom = max(b[0]+b[2] for b in xywh),max(b[1]+b[3] for b in xywh)
    d = max(right-left,bottom-top)
    # Use the same tighter view across all six panels for the tall box in 5414.
    scale = 1.4 if i == 5414 else 1.85
    side = min(min(w,h), max(112,math.ceil(d*scale)))
    if side < d+10:
        return 0,0,w,h
    x = max(0,min(w-side,round((left+right-side)/2)))
    y = max(0,min(h-side,round((top+bottom-side)/2)))
    return x,y,x+side,y+side


def render(ids, path, zoom=True, paper=False, clean=False):
    cell, gap, top = 100, 2.2, 17
    step = cell + (gap if clean else 17)
    W, H = 6*cell + 5*gap, top + step*len(ids)
    fig = plt.figure(figsize=(W/72,H/72))
    def label(x,y,s,size=8.6,bold=False):
        fig.text(x/W,1-y/H,s,fontsize=size,ha="center",va="center",
                 fontweight="bold" if bold else "normal",color="#151a20")
    for j,m in enumerate(["GT",*MODELS]):
        label(j*(cell+gap)+cell/2,7.8,m,10.6,m=="Ours")
    for k,i in enumerate(ids):
        assert grade(i,.5,.03) and i in GT
        x,y,X,Y = window(i, zoom)
        with Image.open(DATA / "images" / IMAGES[i]["file_name"]) as im:
            assert im.size == (IMAGES[i]["width"],IMAGES[i]["height"])
            crop = im.convert("RGB").crop((x,y,X,Y))
        side = max(X-x,Y-y)
        dx,dy = (side-X+x)/2,(side-Y+y)/2
        v = top + step*k
        for j,boxes in enumerate(panels(i)):
            u = (cell+gap)*j
            ax = fig.add_axes([u/W,1-(v+cell)/H,cell/W,cell/H])
            ax.set_facecolor("black")
            ax.set(xticks=[],yticks=[],xlim=(x-dx,X+dx),ylim=(Y+dy,y-dy))
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.imshow(crop,extent=(x,X,Y,y),interpolation="none")
            for n,r in enumerate(boxes):
                l,t,w,h = r["bbox"]
                ax.add_patch(Rectangle((l,t),w,h,facecolor="none",
                                       edgecolor=COLORS[r["category_id"]],linewidth=1.06,
                                       linestyle=(0,(3,2)) if n else "solid"))
            if not clean:
                if j==0:
                    text = NAMES[GT[i]["category_id"]]+"  "+str(i)
                else:
                    row = metrics(i,MODELS[j-1],.5)
                    text = f'IoU {row["iou"]:.3f}' if boxes else "No detection"
                    if len(boxes)>1:
                        text += f'  {row["fp"]} FP'
                label(u+cell/2,v+cell+7.6,text,8.2 if len(text)>15 else 8.7,
                      j>0 and metrics(i,MODELS[j-1],.5)["iou"] == max(metrics(i,m,.5)["iou"] for m in MODELS))
    if paper:
        fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"),dpi=400 if paper else 210)
    plt.close(fig)


def render_six_cases():
    PAPER.mkdir(exist_ok=True)
    assert all(grade(i,t) for i in (SIX_CASES[0], SIX_CASES[1], SIX_CASES[-1]) for t in (.3,.4,.5,.6,.7))
    render(SIX_CASES, PAPER/"recommended_6x6", paper=True)
    render(SIX_CASES, PAPER/"recommended_6x6_full", zoom=False, paper=True)
    render(SIX_CASES, PAPER/"recommended_6x6_clean", clean=True, paper=True)


def export_selected():
    with (HERE/"selected.csv").open("w",newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["id","model","class","score","x","y","w","h","crop_x1","crop_y1","crop_x2","crop_y2"])
        for i in SIX_CASES:
            for m,boxes in zip(["GT",*MODELS],panels(i)):
                if not boxes:
                    out.writerow([i,m,"none",*([""]*5),*window(i,True)])
                for r in boxes:
                    out.writerow([i,m,CLASSES[r["category_id"]],r.get("score",""),*r["bbox"],*window(i,True)])


if __name__ == "__main__":
    render_six_cases()
    export_selected()
