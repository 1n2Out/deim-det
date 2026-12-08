"""Before/after pruning bar charts for per-layer FLOPs and parameter counts."""    
   
from __future__ import annotations   

import csv   
from pathlib import Path    
from typing import Any 

from ..logger_module import get_logger     

logger = get_logger(__name__)  
_COLOR_BEFORE, _COLOR_AFTER = "#4682B4", "#E07A5F"     

  
def _reduce_pct(before: float, after: float) -> float:
    return (1.0 - after / before) * 100.0 if before else 0.0     


def _align_layers(     
    before: list[dict[str, Any]], after: list[dict[str, Any]]    
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pair rows by name; structured pruning keeps the same layers in the same order."""    
    after_by_name = {row["name"]: row for row in after}
    if [row["name"] for row in before] != [row["name"] for row in after]:   
        logger.warning(f"Layer rows changed after pruning ({len(before)} -> {len(after)}); aligning by name.")    
    before = [row for row in before if row["name"] in after_by_name]   
    return before, [after_by_name[row["name"]] for row in before]   


def _write_csv(path: Path, before: list[dict[str, Any]], after: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f) 
        writer.writerow([
            "index", "name", "type", "flops_before(G)", "flops_after(G)",
            "params_before", "params_after", "flops_reduce%", "params_reduce%",
        ])
        for b, a in zip(before, after):
            writer.writerow([     
                b["index"], b["name"], b["type"], f"{b['flops']:.6f}", f"{a['flops']:.6f}",   
                b["params"], a["params"],
                f"{_reduce_pct(b['flops'], a['flops']):.2f}", f"{_reduce_pct(b['params'], a['params']):.2f}",
            ])  
        flops_b, flops_a = sum(r["flops"] for r in before), sum(r["flops"] for r in after)
        params_b, params_a = sum(r["params"] for r in before), sum(r["params"] for r in after)     
        writer.writerow([     
            "", "total", "", f"{flops_b:.6f}", f"{flops_a:.6f}", params_b, params_a,   
            f"{_reduce_pct(flops_b, flops_a):.2f}", f"{_reduce_pct(params_b, params_a):.2f}",
        ])
 

def plot_prune_layer_compare(  
    before: list[dict[str, Any]],  
    after: list[dict[str, Any]],
    save_dir: str | Path,
) -> Path:
    """Save grouped bar charts and a CSV of per-layer GFLOPs / params before vs after pruning.    

    Args:   
        before: Rows from ``collect_layer_stats`` on the dense model.
        after: Rows from ``collect_layer_stats`` on the pruned model. 
        save_dir: Directory for ``prune_layer_compare.png`` and ``prune_layer_stats.csv``.
   
    Returns:     
        Path to the saved PNG.  
    """
    import numpy as np
    from matplotlib.figure import Figure  # backend-free, safe on headless servers

    save_dir = Path(save_dir) 
    save_dir.mkdir(parents=True, exist_ok=True)
    before, after = _align_layers(before, after)
    if not before:     
        raise ValueError("No layers to plot.")   

    csv_path = save_dir / "prune_layer_stats.csv"     
    _write_csv(csv_path, before, after)    

    names = [row["name"] for row in before]
    flops_b = np.array([row["flops"] for row in before], dtype=float)     
    flops_a = np.array([row["flops"] for row in after], dtype=float)
    params_b = np.array([row["params"] for row in before], dtype=float) / 1e6 
    params_a = np.array([row["params"] for row in after], dtype=float) / 1e6

    n = len(names)
    x = np.arange(n)
    width = 0.38   
    fig = Figure(figsize=(max(8.0, 0.45 * n), 10.0))
    axes = fig.subplots(2, 1, sharex=True)
    panels = (  
        (axes[0], flops_b, flops_a, "GFLOPs", "Per-layer GFLOPs (before vs after pruning)", "G"),
        (axes[1], params_b, params_a, "Params (M)", "Per-layer Params (before vs after pruning)", "M"),
    )
    for ax, values_b, values_a, ylabel, title, unit in panels:
        ax.bar(x - width / 2, values_b, width, label="Before", color=_COLOR_BEFORE)
        ax.bar(x + width / 2, values_a, width, label="After", color=_COLOR_AFTER)
        total_b, total_a = values_b.sum(), values_a.sum()
        ax.set_title(f"{title}\ntotal {total_b:.3f}{unit} -> {total_a:.3f}{unit} "  
                     f"(-{_reduce_pct(total_b, total_a):.2f}%)")
        ax.set_ylabel(ylabel)  
        ax.legend()  
        ax.grid(axis="y", linestyle="--", alpha=0.4)     
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=60 if n > 6 else 0, ha="right" if n > 6 else "center")
    axes[1].set_xlabel("Layer")   
   
    fig.tight_layout()
    png_path = save_dir / "prune_layer_compare.png"
    fig.savefig(png_path, dpi=200)
    logger.info(f"Prune layer comparison saved to {png_path}")     
    logger.info(f"Prune layer stats CSV saved to {csv_path}")    
    return png_path
