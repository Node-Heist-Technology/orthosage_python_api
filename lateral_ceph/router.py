"""
lateral_ceph/router.py
──────────────────────
Lateral-cephalogram landmark detection (29 landmarks, HRNet), ported from
orthosage_python2_api's POST /predict (previously served on py1.ekict.com).
Request params and response body are unchanged; only the path is new.

The model is loaded once at startup (see load_models, called from api.py).
If the weights are missing, the rest of the API still starts and this
endpoint returns 503.

Environment:
    LATERAL_CEPH_WEIGHTS  checkpoint path (default: lateral_ceph/weights/best.pt,
                          i.e. v1, py1's runs/train/full_run/best.pt at 256 px;
                          v2 is weights/ceph_hrnet512_v2.pt at 512 px). The
                          input size comes from the checkpoint's args.
    LATERAL_CEPH_DEVICE   cpu | cuda (default: cuda if available, else cpu)
    LATERAL_CEPH_MIN_CONFIDENCE  median landmark confidence below which the
                          image is rejected as not a lateral ceph (default 0.7)

Endpoint:
    POST /analyze/lateral-ceph   multipart "file"
        ?format=json   (default) {"landmarks": {sym: {x, y, label}}, "width", "height"}
        ?format=image  PNG with the landmarks drawn on it
        ?force=true    skip the "is this a lateral ceph" check
    422 {"detail": {"code": "not_lateral_ceph", ...}} when the image does not
    look like a lateral cephalogram (see NOT_CEPH_* below).
"""

import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("LATERAL_CEPH_WEIGHTS", HERE / "weights" / "best.pt"))

router = APIRouter(tags=["lateral-ceph"])

# "Is this a lateral ceph?" check, from the model's own heatmap peaks. On real
# cephs (25 Aariz test images + 3 clinic uploads, incl. a 9-year-old on a
# 947 px image) the median landmark confidence was 0.974-0.995; on photos,
# intraoral images, a frontal X-ray, logos and masks it was 0.02-0.41.
NOT_CEPH_MIN_MEDIAN = float(os.environ.get("LATERAL_CEPH_MIN_CONFIDENCE", 0.7))

# Per-landmark review status. The heatmap confidence alone is a poor error
# signal on real cephs (almost always >0.95, even on points 4 mm off), so a
# point is also flagged when it is one the model is known to get wrong more
# often. Thresholds and the evidence behind them: review_thresholds.json.
_REVIEW = json.loads((Path(__file__).parent / "review_thresholds.json").read_text())
REVIEW_MIN_CONF = float(os.environ.get("LATERAL_CEPH_REVIEW_CONFIDENCE", _REVIEW["min_confidence"]))
REVIEW_DIFFICULT = set(_REVIEW["difficult"])


def review_status(sym: str, conf: float, constructed: bool = False) -> dict:
    """{"status": "ok" | "review" | "constructed", "reason": str | None}."""
    if constructed:
        return {"status": "constructed", "reason": "geometric construction from the bone outline"}
    if conf < REVIEW_MIN_CONF:
        return {"status": "review", "reason": "low_confidence"}
    if sym in REVIEW_DIFFICULT:
        return {"status": "review", "reason": "difficult_landmark"}
    return {"status": "ok", "reason": None}

STATE: dict = {"model": None, "device": None, "imgsz": 512, "error": None,
               "lock": threading.Lock()}


def load_models() -> None:
    """Load the HRNet checkpoint. Never raises: on failure the reason is kept
    in STATE["error"] and the endpoint answers 503."""
    try:
        import torch

        from .hrnet import build_hrnet
        from .landmarks import NUM_LANDMARKS

        if not WEIGHTS.exists():
            raise FileNotFoundError(f"weights not found: {WEIGHTS}")
        device = torch.device(os.environ.get("LATERAL_CEPH_DEVICE")
                              or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Our own training checkpoint ({"model", "args", ...}), so a full
        # unpickle is fine; weights_only=True rejects its non-tensor entries.
        ckpt = torch.load(WEIGHTS, map_location=device, weights_only=False)
        train_args = ckpt.get("args", {}) or {}
        model_name = train_args.get("model", "hrnet_w32")
        model = build_hrnet(model_name, num_landmarks=NUM_LANDMARKS)
        model.load_state_dict(ckpt["model"])
        STATE.update(model=model.to(device).eval(), device=device,
                     imgsz=train_args.get("imgsz", 512), error=None)
        print(f"[lateral-ceph] loaded {model_name} from {WEIGHTS} on {device}")
    except Exception as e:  # noqa: BLE001
        STATE["error"] = f"{type(e).__name__}: {e}"
        print(f"[lateral-ceph] WARNING: model not ready: {STATE['error']}")


def status() -> dict:
    """Summary for the main /health endpoint."""
    return {
        "weights": WEIGHTS.name,
        "device": str(STATE["device"]) if STATE["device"] else None,
        "model_loaded": STATE["model"] is not None,
        "error": STATE["error"],
    }


@router.post("/analyze/lateral-ceph")
def analyze_lateral_ceph(file: UploadFile = File(...),
                         format: str = Query("json", pattern="^(json|image)$"),
                         force: bool = Query(False)):
    import torch

    from .landmarks import (COLORS, CONSTRUCTED_LABELS, LANDMARK_LABELS,
                            LANDMARK_SYMBOLS, decode_heatmaps_subpixel, heatmap_to_image_coords,
                            hex_to_rgb, image_to_original_coords)

    model = STATE["model"]
    if model is None:
        raise HTTPException(503, f"lateral-ceph model not loaded: {STATE['error']}")

    try:
        img = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"invalid image: {e}")

    device, imgsz = STATE["device"], STATE["imgsz"]
    orig_w, orig_h = img.size
    img_resized = img.resize((imgsz, imgsz), Image.BILINEAR)
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_np = (img_np - mean) / std
    tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    with STATE["lock"], torch.no_grad():
        hm_pred = model(tensor)

    # Sub-pixel peak + per-landmark confidence (see decode_heatmaps_subpixel).
    hm_coords, confidence = decode_heatmaps_subpixel(hm_pred.float().cpu())
    confidence = confidence[0].numpy()
    median_conf = float(np.median(confidence))
    if not force and median_conf < NOT_CEPH_MIN_MEDIAN:
        raise HTTPException(422, {
            "code": "not_lateral_ceph",
            "message": "This image does not look like a lateral cephalogram.",
            "median_confidence": round(median_conf, 3),
            "threshold": NOT_CEPH_MIN_MEDIAN,
        })
    img_coords = heatmap_to_image_coords(hm_coords, imgsz)
    orig_size = torch.tensor([[orig_h, orig_w]], dtype=torch.float32)
    orig_coords = image_to_original_coords(img_coords, orig_size, imgsz)[0].numpy()

    # WebCeph-style mandibular plane / ramus plane (see mandible.py): move RD
    # to the posterior-ramus tangent point and add the lower-border tangent
    # point and the constructed gonion. On failure the model's R is kept and
    # the two extra points are omitted.
    from .mandible import mandibular_tangents
    idx = {s: i for i, s in enumerate(LANDMARK_SYMBOLS)}
    extra = {}
    try:
        tan = mandibular_tangents(np.asarray(img.convert("L"), np.float32),
                                  orig_coords[idx["Ar"]], orig_coords[idx["Go"]],
                                  orig_coords[idx["Me"]])
    except Exception as e:  # noqa: BLE001
        print(f"[lateral-ceph] tangent construction failed: {e}")
        tan = None
    if tan is not None:
        conf_mand = float(min(confidence[idx["Ar"]], confidence[idx["Go"]], confidence[idx["Me"]]))
        orig_coords[idx["R"]] = tan["ramus_point"]
        confidence[idx["R"]] = conf_mand
        extra["MPt"] = (tan["mp_point"], conf_mand)
        if tan["gonion_c"] is not None:
            extra["Goc"] = (tan["gonion_c"], conf_mand)

    if format == "image":
        draw = ImageDraw.Draw(img)
        for i in range(len(orig_coords)):
            color = hex_to_rgb(COLORS[i % len(COLORS)])
            px, py = float(orig_coords[i, 0]), float(orig_coords[i, 1])
            r = 6
            draw.ellipse([(px - r, py - r), (px + r, py + r)], fill=color,
                         outline="white", width=1)
            draw.text((px + r + 2, py - 6), LANDMARK_SYMBOLS[i], fill=color)
        for sym, (pt, _) in extra.items():
            px, py = float(pt[0]), float(pt[1])
            draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], outline="yellow", width=2)
            draw.text((px + 8, py - 6), sym, fill="yellow")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    landmarks = {
        sym: {
            "x": float(orig_coords[i, 0]),
            "y": float(orig_coords[i, 1]),
            "label": LANDMARK_LABELS[sym],
            # 0-1, how sure the model is (heatmap peak); low = check this point.
            "confidence": round(float(confidence[i]), 3),
            # "ok" / "review" / "constructed" -- see review_status().
            "review": review_status(sym, float(confidence[i]),
                                    constructed=(sym == "R" and tan is not None)),
        }
        for i, sym in enumerate(LANDMARK_SYMBOLS)
    }
    for sym, (pt, conf) in extra.items():
        landmarks[sym] = {"x": float(pt[0]), "y": float(pt[1]),
                          "label": CONSTRUCTED_LABELS[sym], "confidence": round(conf, 3),
                          "review": review_status(sym, conf, constructed=True)}
    return JSONResponse({"landmarks": landmarks, "width": orig_w, "height": orig_h})
