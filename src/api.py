"""FastAPI local inference service for factory cutting-room QC stations."""
from __future__ import annotations

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException

from src.data_gen import generate_hide_panel
from src.qc_pipeline import LeatherDefectDetector

app = FastAPI(title="Leather Defect QC API", version="1.0.0")

# Calibrate once on startup using clean reference swatches
_clean_refs = [generate_hide_panel(seed=100 + i, num_scratches=0, num_pinholes=0, num_stains=0)[0] for i in range(3)]
_detector = LeatherDefectDetector(z_threshold=4.2, min_area_px=18).fit_clean_reference(_clean_refs)


@app.get("/health")
def health():
    return {"status": "ok", "model": "gabor-mahalanobis-v1"}


@app.post("/inspect")
async def inspect_hide(file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image payload.")
    result = _detector.inspect(img)
    return result.to_summary_dict()
