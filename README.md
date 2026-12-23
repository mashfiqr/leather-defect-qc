# leather-defect-qc

CPU-only computer vision pipeline for leather hide surface defect detection and cutting-yield grading in footwear manufacturing.

![Workstation Inspection Output](docs/screenshot_qc_panel.png)

## Why This Exists
In shoe cutting rooms, supervisors manually chalk-mark scars, pinholes, and dye stains on finished cowhide panels before die-cutting uppers. Under shift fatigue, low-contrast defects slip through and manual usable-area estimates drift between operators. Deploying a GPU-heavy segmentation CNN on a dusty factory floor is rarely economical—this pipeline runs locally on standard CPU hardware with zero GPU dependencies.

## Architecture
1. **Illumination Flattening (LAB Space)**: Subtracts a large-kernel Gaussian background (`sigma=45`) across L/A/B channels to neutralize uneven overhead factory lighting.
2. **Multi-Scale Texture & Blob Features**: Combines an 8-kernel Gabor filter bank (4 orientations × 2 wavelengths), Laplacian-of-Gaussian (LoG) pit response, and local luminance-drop maps.
3. **Empirical Mahalanobis Anomaly Scoring**: Calibrates a median + shrinkage-covariance model on defect-free reference swatches, setting an extreme-value detection threshold automatically (`99.97th` clean percentile × safety margin) so natural pebble grain is ignored.
4. **Geometry-Based Classification & Yield Grading**: Connected-component segmentation classifies `scratch_scar`, `pinhole`, and `stain_patch`, applies a 10px die-cut clearance buffer, and assigns Grade A/B/C/Reject.

## Measured Benchmark (30-Hide Synthetic Evaluation Set)
Reproducible via `PYTHONPATH=. python3 src/evaluate.py` (procedural pebble-grain hides with pixel-accurate ground-truth masks):

| Metric | Measured Result |
| :--- | ---: |
| Object-Level Recall | **91.5%** |
| Object-Level Precision | **79.5%** |
| Object-Level F1 | **85.1%** |
| Mean Pixel IoU | **0.734** |
| Usable Yield MAE | **0.76 pct pts** |
| Median CPU Latency | **159.5 ms/hide** (p95: 166.2 ms) |

> **Trade-off note**: Thresholding intentionally favors recall over precision (~91.5% vs 79.5%) because missing a scar on an export shoe upper costs far more than an operator dismissing an occasional borderline flag.

## Quickstart
```bash
pip install -r requirements.txt
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 src/evaluate.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
