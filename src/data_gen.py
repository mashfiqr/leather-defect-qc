"""Procedural leather hide generator with pixel-accurate ground-truth defect masks.

Generates realistic pebbled cowhide / finished leather panels under slightly uneven
factory overhead lighting, with injected scratches/scars, pinholes, and dye stains.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import Dict, List, Tuple


def _pebble_grain(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Create natural organic pebble grain texture using multi-scale filtered noise."""
    fine = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    fine = cv2.GaussianBlur(fine, (0, 0), sigmaX=1.2)
    med = rng.normal(0.0, 1.0, (h // 2, w // 2)).astype(np.float32)
    med = cv2.resize(cv2.GaussianBlur(med, (0, 0), sigmaX=1.8), (w, h), interpolation=cv2.INTER_CUBIC)
    coarse = rng.normal(0.0, 1.0, (h // 8, w // 8)).astype(np.float32)
    coarse = cv2.resize(cv2.GaussianBlur(coarse, (0, 0), sigmaX=2.0), (w, h), interpolation=cv2.INTER_CUBIC)
    grain = 0.45 * fine + 0.35 * med + 0.20 * coarse
    grain = (grain - grain.mean()) / (grain.std() + 1e-6)
    return grain


def generate_hide_panel(
    seed: int = 42,
    height: int = 512,
    width: int = 640,
    num_scratches: int = 2,
    num_pinholes: int = 3,
    num_stains: int = 1,
    base_bgr: Tuple[int, int, int] = (46, 68, 108),  # rich cognac/tan leather in BGR
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """Return (bgr_image, binary_gt_mask, gt_defect_records)."""
    rng = np.random.default_rng(seed)
    grain = _pebble_grain(height, width, rng)

    # Subtle factory overhead lighting gradient (vignette + directional tilt)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    illum = 1.0 + 0.08 * np.cos((xx / width - 0.35) * np.pi) - 0.06 * ((yy / height - 0.5) ** 2)

    img = np.zeros((height, width, 3), dtype=np.float32)
    for c, base_val in enumerate(base_bgr):
        img[:, :, c] = (base_val + grain * 6.5) * illum

    mask = np.zeros((height, width), dtype=np.uint8)
    defects: List[Dict] = []

    # 1. Scratches / healed scars (elongated bright/dark curvilinear marks)
    for _ in range(num_scratches):
        x0 = int(rng.integers(50, width - 120))
        y0 = int(rng.integers(50, height - 100))
        angle = float(rng.uniform(-0.7, 0.7))
        length = int(rng.integers(55, 130))
        pts = []
        for t in np.linspace(0, 1, 8):
            px = int(np.clip(x0 + t * length * np.cos(angle) + rng.normal(0, 2.5), 10, width - 10))
            py = int(np.clip(y0 + t * length * np.sin(angle) + rng.normal(0, 2.5), 10, height - 10))
            pts.append([px, py])
        pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        thickness = int(rng.integers(2, 4))
        tmp = np.zeros((height, width), dtype=np.uint8)
        cv2.polylines(tmp, [pts_arr], False, 255, thickness=thickness, lineType=cv2.LINE_AA)
        soft = cv2.GaussianBlur(tmp.astype(np.float32) / 255.0, (3, 3), 0.7)
        # Lighter scraped grain look
        delta = np.array([34.0, 42.0, 48.0], dtype=np.float32)
        for c in range(3):
            img[:, :, c] += soft * delta[c]
        mask = np.maximum(mask, (tmp > 0).astype(np.uint8))
        ys, xs = np.where(tmp > 0)
        if len(xs):
            defects.append({
                "type": "scratch_scar",
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            })

    # 2. Pinholes / tick bites (small dark high-contrast circular pits)
    for _ in range(num_pinholes):
        cx = int(rng.integers(35, width - 35))
        cy = int(rng.integers(35, height - 35))
        r = int(rng.integers(3, 6))
        tmp = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(tmp, (cx, cy), r, 255, -1, lineType=cv2.LINE_AA)
        soft = cv2.GaussianBlur(tmp.astype(np.float32) / 255.0, (3, 3), 0.8)
        for c in range(3):
            img[:, :, c] *= (1.0 - 0.72 * soft)
        mask = np.maximum(mask, (tmp > 0).astype(np.uint8))
        defects.append({
            "type": "pinhole",
            "bbox": [cx - r, cy - r, cx + r, cy + r],
        })

    # 3. Dye stains / oil blotches (irregular darker/discolored patches)
    for _ in range(num_stains):
        cx = int(rng.integers(70, width - 70))
        cy = int(rng.integers(70, height - 70))
        ax1 = int(rng.integers(18, 36))
        ax2 = int(rng.integers(12, 26))
        ang = float(rng.uniform(0, 180))
        tmp = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(tmp, (cx, cy), (ax1, ax2), ang, 0, 360, 255, -1)
        soft = cv2.GaussianBlur(tmp.astype(np.float32) / 255.0, (15, 15), 4.0)
        # Shift hue & darken (oil/tannin stain)
        img[:, :, 0] -= soft * 22.0
        img[:, :, 1] -= soft * 30.0
        img[:, :, 2] -= soft * 36.0
        mask = np.maximum(mask, (soft > 0.35).astype(np.uint8))
        ys, xs = np.where(soft > 0.35)
        if len(xs):
            defects.append({
                "type": "stain_patch",
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            })

    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    return img_u8, mask, defects
