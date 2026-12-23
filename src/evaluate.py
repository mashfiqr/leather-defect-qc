"""Benchmark evaluation and workstation screenshot generator for leather-defect-qc."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.data_gen import generate_hide_panel
from src.qc_pipeline import LeatherDefectDetector


def _bbox_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def _match_boxes(gt_boxes: List[List[int]], pred_boxes: List[List[int]], iou_thr: float = 0.10):
    matched_gt = set()
    tp = 0
    for pb in pred_boxes:
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            # Also allow center-distance match for tiny pinholes
            iou = _bbox_iou(pb, gb)
            pcx, pcy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
            gcx, gcy = (gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2
            dist = np.hypot(pcx - gcx, pcy - gcy)
            score = max(iou, 0.5 if dist <= 18.0 else 0.0)
            if score > best_iou:
                best_iou, best_j = score, j
        if best_iou >= iou_thr and best_j >= 0:
            tp += 1
            matched_gt.add(best_j)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def run_benchmark(out_dir: Path) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_refs = [
        generate_hide_panel(seed=10 + i, num_scratches=0, num_pinholes=0, num_stains=0)[0]
        for i in range(4)
    ]
    detector = LeatherDefectDetector(z_threshold=4.2, min_area_px=18).fit_clean_reference(clean_refs)

    total_tp = total_fp = total_fn = 0
    latencies = []
    yield_errors = []
    pixel_ious = []
    sample_vis = None

    # 30 test hides: 5 clean + 25 defective
    for idx in range(30):
        is_clean = idx < 5
        img, gt_mask, gt_defects = generate_hide_panel(
            seed=200 + idx,
            num_scratches=0 if is_clean else int(1 + (idx % 3)),
            num_pinholes=0 if is_clean else int(2 + (idx % 3)),
            num_stains=0 if is_clean else int(1 + (idx % 2)),
        )
        res = detector.inspect(img)
        latencies.append(res.inference_ms)

        gt_boxes = [d["bbox"] for d in gt_defects]
        pred_boxes = [list(d.bbox) for d in res.defects]
        tp, fp, fn = _match_boxes(gt_boxes, pred_boxes)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        buf_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        gt_yield = float((1.0 - cv2.dilate(gt_mask, buf_kernel, iterations=1).mean()) * 100.0)
        yield_errors.append(abs(res.usable_yield_pct - gt_yield))

        if not is_clean:
            inter = int((gt_mask & res.pred_mask).sum())
            union = int((gt_mask | res.pred_mask).sum())
            pixel_ious.append(inter / max(union, 1))

        if idx == 12:
            sample_vis = (img, gt_mask, gt_defects, res, gt_yield)

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)

    metrics = {
        "test_hides": 30,
        "object_precision": round(precision, 4),
        "object_recall": round(recall, 4),
        "object_f1": round(f1, 4),
        "mean_pixel_iou": round(float(np.mean(pixel_ious)), 4),
        "yield_mae_pct_pts": round(float(np.mean(yield_errors)), 3),
        "median_cpu_latency_ms": round(float(np.median(latencies)), 2),
        "p95_cpu_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }
    (out_dir / "benchmark_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Render crisp factory QC workstation screenshot
    img, gt_mask, gt_defects, res, gt_yield = sample_vis
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig = plt.figure(figsize=(14, 7.8), facecolor="#11161B")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.32, wspace=0.20, left=0.13, right=0.97, top=0.86, bottom=0.08)

    # Top bar title
    fig.text(0.03, 0.935, "LEATHER-DEFECT-QC  |  Cutting-Room Surface Inspection Workstation (CPU Mode)", color="#F1F5F9", fontsize=14, fontweight="bold")
    fig.text(0.03, 0.905, f"Hide Panel #H-212  •  {res.grade}  •  Usable Yield: {res.usable_yield_pct:.1f}% (GT {gt_yield:.1f}%)  •  Inference: {res.inference_ms:.1f} ms", color="#94A3B8", fontsize=10)

    # Panel 1: Raw hide input
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb)
    ax1.set_title("1. Raw Camera Frame (640×512)", color="#E2E8F0", fontsize=10.5, fontweight="bold", pad=8)
    ax1.axis("off")

    # Panel 2: Mahalanobis anomaly heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    im = ax2.imshow(np.clip(res.anomaly_map, 0, 10), cmap="inferno")
    ax2.set_title("2. Gabor + LAB Mahalanobis Anomaly Score", color="#E2E8F0", fontsize=10.5, fontweight="bold", pad=8)
    ax2.axis("off")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.02)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=8)
    cbar.set_label("z-score", color="#CBD5E1", fontsize=8)

    # Panel 3: Detection overlay + bounding boxes
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(rgb)
    color_map = {"scratch_scar": "#F59E0B", "pinhole": "#EF4444", "stain_patch": "#38BDF8"}
    for d in res.defects:
        x1, y1, x2, y2 = d.bbox
        col = color_map.get(d.defect_type, "#22C55E")
        rect = patches.Rectangle((x1 - 3, y1 - 3), (x2 - x1) + 6, (y2 - y1) + 6, linewidth=1.8, edgecolor=col, facecolor="none")
        ax3.add_patch(rect)
        ax3.text(x1 - 2, max(y1 - 8, 12), f"{d.defect_type} ({d.severity_score:.1f}σ)", color=col, fontsize=7.5, fontweight="bold",
                 bbox=dict(facecolor="#0F172A", alpha=0.78, edgecolor="none", pad=1.5))
    ax3.set_title(f"3. Segmented Defects ({res.defect_count} flagged)", color="#E2E8F0", fontsize=10.5, fontweight="bold", pad=8)
    ax3.axis("off")

    # Bottom-left: Benchmark metrics bar chart
    ax4 = fig.add_subplot(gs[1, 0:2], facecolor="#182026")
    metric_names = ["Object Precision", "Object Recall", "Object F1", "Clean-Yield Accuracy"]
    metric_vals = [precision * 100, recall * 100, f1 * 100, max(0.0, 100.0 - float(np.mean(yield_errors)))]
    bars = ax4.barh(metric_names, metric_vals, color=["#38BDF8", "#22C55E", "#A78BFA", "#F59E0B"], height=0.55)
    ax4.set_xlim(0, 112)
    ax4.set_title("30-Hide Benchmark Summary (Zero-GPU CPU Execution)", color="#E2E8F0", fontsize=10.5, fontweight="bold", pad=8)
    ax4.tick_params(colors="#CBD5E1", labelsize=9)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.spines["bottom"].set_color("#334155")
    ax4.spines["left"].set_color("#334155")
    ax4.grid(axis="x", color="#27323C", linestyle="--", linewidth=0.7)
    for b, v in zip(bars, metric_vals):
        ax4.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", color="#F8FAFC", fontsize=9.5, fontweight="bold")

    # Bottom-right: Latency distribution
    ax5 = fig.add_subplot(gs[1, 2], facecolor="#182026")
    ax5.hist(latencies, bins=10, color="#38BDF8", edgecolor="#0F172A", alpha=0.9)
    ax5.axvline(np.median(latencies), color="#F59E0B", linestyle="--", linewidth=1.6, label=f"Median: {np.median(latencies):.1f} ms")
    ax5.set_title("CPU Inference Latency (ms/hide)", color="#E2E8F0", fontsize=10.5, fontweight="bold", pad=8)
    ax5.set_xlabel("Milliseconds", color="#94A3B8", fontsize=9)
    ax5.tick_params(colors="#CBD5E1", labelsize=8.5)
    ax5.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5)
    ax5.spines["top"].set_visible(False)
    ax5.spines["right"].set_visible(False)
    ax5.spines["bottom"].set_color("#334155")
    ax5.spines["left"].set_color("#334155")

    fig.savefig(out_dir / "screenshot_qc_panel.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    m = run_benchmark(Path("docs"))
    print(json.dumps(m, indent=2))
