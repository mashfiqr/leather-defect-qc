"""CPU-only leather hide defect detection and cutting-yield grading pipeline.

Combines LAB illumination flattening, multi-orientation Gabor texture responses,
Laplacian-of-Gaussian blob detection, and robust Mahalanobis anomaly scoring
calibrated against clean leather grain.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class DefectBox:
    defect_type: str
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    area_px: int
    severity_score: float


@dataclass
class InspectionResult:
    grade: str
    usable_yield_pct: float
    defect_count: int
    defects: List[DefectBox]
    inference_ms: float
    anomaly_map: np.ndarray
    pred_mask: np.ndarray

    def to_summary_dict(self) -> Dict:
        return {
            "grade": self.grade,
            "usable_yield_pct": round(self.usable_yield_pct, 2),
            "defect_count": self.defect_count,
            "inference_ms": round(self.inference_ms, 2),
            "defects": [asdict(d) for d in self.defects],
        }


class LeatherDefectDetector:
    """Unsupervised statistical CV detector calibrated on clean leather grain."""

    def __init__(self, z_threshold: float = 4.2, min_area_px: int = 18):
        self.z_threshold = z_threshold
        self.min_area_px = min_area_px
        self._gabor_kernels = self._build_gabor_bank()
        self.mean_vec: np.ndarray | None = None
        self.inv_cov: np.ndarray | None = None

    @staticmethod
    def _build_gabor_bank() -> List[np.ndarray]:
        kernels = []
        for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            for lam in (5.0, 9.0):
                k = cv2.getGaborKernel((11, 11), sigma=2.2, theta=theta, lambd=lam, gamma=0.5, psi=0)
                k -= k.mean()
                kernels.append(k)
        return kernels

    def _extract_feature_stack(self, bgr: np.ndarray) -> np.ndarray:
        """Extract 6-channel illumination-invariant texture & color deviation features."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

        # Remove slow factory lighting drift via large-kernel low-pass subtraction
        L_bg = cv2.GaussianBlur(L, (0, 0), sigmaX=45.0)
        A_bg = cv2.GaussianBlur(A, (0, 0), sigmaX=45.0)
        B_bg = cv2.GaussianBlur(B, (0, 0), sigmaX=45.0)

        dL = L - L_bg
        dA = A - A_bg
        dB = B - B_bg

        # Multi-orientation Gabor max energy (captures linear scratches/scars)
        gabor_responses = [np.abs(cv2.filter2D(dL, cv2.CV_32F, k)) for k in self._gabor_kernels]
        gabor_max = np.max(gabor_responses, axis=0)

        # Laplacian-of-Gaussian response (captures sharp dark pinholes/pits)
        log_resp = np.abs(cv2.Laplacian(cv2.GaussianBlur(dL, (5, 5), 1.0), cv2.CV_32F))

        # Local smoothed luminance drop (captures broader dye/oil stains)
        stain_resp = np.abs(cv2.GaussianBlur(dL, (15, 15), 4.0))

        return np.stack([dL, dA, dB, gabor_max, log_resp, stain_resp], axis=-1)

    def fit_clean_reference(self, clean_hides: List[np.ndarray]) -> "LeatherDefectDetector":
        """Fit robust mean and shrinkage covariance on defect-free reference panels."""
        samples = []
        for hide in clean_hides:
            feats = self._extract_feature_stack(hide)
            # Subsample border-trimmed pixels for fast calibration
            crop = feats[20:-20:2, 20:-20:2, :].reshape(-1, feats.shape[-1])
            samples.append(crop)
        X = np.vstack(samples).astype(np.float64)
        self.mean_vec = np.median(X, axis=0)
        centered = X - self.mean_vec
        cov = (centered.T @ centered) / max(len(X) - 1, 1)
        # Diagonal shrinkage for numerical stability
        reg = 0.08 * np.diag(np.diag(cov)) + 1e-4 * np.eye(cov.shape[0])
        self.inv_cov = np.linalg.inv(0.92 * cov + reg)
        # Empirically calibrate extreme-value threshold on clean reference panels
        clean_maha = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", centered, self.inv_cov, centered), 0.0))
        self.z_threshold = max(self.z_threshold, float(np.quantile(clean_maha, 0.9997) * 1.18))
        return self

    def inspect(self, bgr: np.ndarray) -> InspectionResult:
        t0 = time.perf_counter()
        if self.mean_vec is None or self.inv_cov is None:
            raise RuntimeError("Detector must be calibrated via fit_clean_reference() first.")

        feats = self._extract_feature_stack(bgr)
        h, w, d = feats.shape
        flat = (feats.reshape(-1, d).astype(np.float64) - self.mean_vec)
        # Mahalanobis distance per pixel
        maha_sq = np.einsum("ij,jk,ik->i", flat, self.inv_cov, flat)
        anomaly_map = np.sqrt(np.maximum(maha_sq, 0.0)).reshape(h, w).astype(np.float32)

        # Hysteresis-style mask: high seed + dilated support
        strong = (anomaly_map >= self.z_threshold).astype(np.uint8)
        weak = (anomaly_map >= self.z_threshold * 0.68).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        grown = cv2.dilate(strong, kernel, iterations=2)
        pred_mask = (grown & weak).astype(np.uint8)
        pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_CLOSE, kernel)

        # Ignore 8px frame border
        pred_mask[:8, :] = 0
        pred_mask[-8:, :] = 0
        pred_mask[:, :8] = 0
        pred_mask[:, -8:] = 0

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_mask, connectivity=8)
        defects: List[DefectBox] = []
        clean_mask = np.zeros_like(pred_mask)

        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_area_px:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            comp = labels == i
            clean_mask[comp] = 1
            peak_score = float(anomaly_map[comp].max())

            aspect = max(bw, bh) / max(min(bw, bh), 1)
            fill_ratio = area / max(bw * bh, 1)
            if area <= 190 and aspect < 2.2:
                dtype = "pinhole"
            elif aspect >= 2.2 or fill_ratio < 0.42:
                dtype = "scratch_scar"
            else:
                dtype = "stain_patch"

            defects.append(DefectBox(
                defect_type=dtype,
                bbox=(x, y, x + bw, y + bh),
                area_px=area,
                severity_score=round(peak_score, 2),
            ))

        # Usable cutting yield penalizes a 10px safety buffer around each defect (die-cut clearance)
        buf_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        unusable = cv2.dilate(clean_mask, buf_kernel, iterations=1)
        usable_yield_pct = float((1.0 - unusable.mean()) * 100.0)

        if usable_yield_pct >= 95.0 and len(defects) <= 1:
            grade = "Grade A (Export Prime)"
        elif usable_yield_pct >= 88.0:
            grade = "Grade B (Standard Upper)"
        elif usable_yield_pct >= 78.0:
            grade = "Grade C (Lining / Small Parts)"
        else:
            grade = "Reject (Re-finish / Scrap)"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InspectionResult(
            grade=grade,
            usable_yield_pct=usable_yield_pct,
            defect_count=len(defects),
            defects=defects,
            inference_ms=elapsed_ms,
            anomaly_map=anomaly_map,
            pred_mask=clean_mask,
        )
