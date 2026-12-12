"""
Module B - Hybrid Dark-pattern UI detector (YOLOv8 + EasyOCR text cues)

Expected dataset folder (export from Roboflow / CVAT / LabelImg in "YOLO" format):
  dataset/
    images/train  images/val
    labels/train  labels/val

Usage:
  python module_b_darkui.py train   --data dataset --epochs 60
  python module_b_darkui.py predict --weights best.pt --image page.png
"""
import argparse
from functools import lru_cache
import logging
import os
import re
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

logger = logging.getLogger(__name__)

CLASSES = ["fake_timer", "scarcity_message", "prechecked_addon", "confirm_shaming"]

# Weight of each pattern in the "severity" feature used by the fusion step
SEVERITY = {"fake_timer": 2, "scarcity_message": 2, "prechecked_addon": 3, "confirm_shaming": 1}

# BGR colors per dark-pattern class for clean bounding-box rendering
CLASS_COLORS_BGR = {
    "fake_timer": (0, 140, 255),        # Amber / Orange
    "scarcity_message": (48, 59, 255),  # Crimson Red
    "prechecked_addon": (211, 0, 148),  # Magenta / Purple
    "confirm_shaming": (168, 120, 0),   # Teal / Deep Cyan
}

# Compiled regex rules for lightweight OCR cue matching per class
OCR_PATTERNS = {
    "fake_timer": [
        re.compile(r"(?<!\d)\d{1,2}\s*[:.*]\s*\d{2}\s*[:.*]\s*\d{2}(?!\d)", re.IGNORECASE),
        re.compile(r"\b(?:\d+\s*)?(?:hrs|mins|secs)\b", re.IGNORECASE),
        re.compile(r"\b\d+\s*(?:hr|min|sec|hours|minutes|seconds)\b", re.IGNORECASE),
        re.compile(r"\b(?:ends?\s+in|hurry|limited\s+time)\b", re.IGNORECASE),
    ],
    "scarcity_message": [
        re.compile(r"\bonly\s+\w+(?:\s+\w+)?\s+left\b", re.IGNORECASE),
        re.compile(r"\bleft\s+in\s+stock\b", re.IGNORECASE),
        re.compile(r"\b(?:selling\s+fast|in\s+high\s+demand|almost\s+gone|few\s+left)\b", re.IGNORECASE),
    ],
    "prechecked_addon": [
        re.compile(
            r"\b(?:protection\s+plan|extended\s+warranty|warranty|auto[\s-]*renew|add\s+insurance|priority\s+shipping)\b",
            re.IGNORECASE,
        ),
    ],
    "confirm_shaming": [
        re.compile(r"\bno\s*,?\s*thanks\b", re.IGNORECASE),
        re.compile(
            r"\b(?:i\s+prefer\s+(?:paying\s+full\s+price|to\s+pay|full\s+price)|"
            r"i\s+like\s+full\s+price|i\s+don'?t\s+want\s+to\s+save|miss\s+out)\b",
            re.IGNORECASE,
        ),
    ],
}


def _extract_class_names(names_obj):
    if isinstance(names_obj, dict):
        return {int(k): str(v) for k, v in names_obj.items()}
    if isinstance(names_obj, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names_obj)}
    return {}


def _validate_darkui_model(model, weights_path):
    names = _extract_class_names(getattr(model, "names", None))
    found = set(names.values())
    expected = set(CLASSES)
    if not names or found != expected:
        raise ValueError(
            f"Weights '{weights_path}' do not match trained dark-pattern classes. "
            f"Expected {CLASSES}, found {sorted(found)}. "
            "Generic COCO pretrained weights (e.g., yolov8n.pt) cannot be used for dark-pattern detection."
        )
    return names


@lru_cache(maxsize=4)
def _load_yolo_cached(abs_weights_path, mtime_ns):
    model = YOLO(abs_weights_path)
    _validate_darkui_model(model, abs_weights_path)
    return model


def load_model(weights):
    if not weights or not os.path.isfile(weights):
        raise FileNotFoundError(f"YOLO weights file not found: {weights}")
    abs_path = os.path.abspath(weights)
    mtime_ns = os.stat(abs_path).st_mtime_ns
    return _load_yolo_cached(abs_path, mtime_ns)


@lru_cache(maxsize=1)
def _load_ocr_reader():
    import easyocr

    return easyocr.Reader(["en"], gpu=False, verbose=False)


def _read_image_bgr(image_path):
    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image file: {image_path}")
    return img


def _match_ocr_pattern(text):
    for pattern_name in CLASSES:
        for regex in OCR_PATTERNS[pattern_name]:
            if regex.search(text):
                return pattern_name
    return None


def _detect_ocr_cues(image_bgr, min_conf=0.25):
    """Run EasyOCR and match dark-pattern text cues; fails gracefully if EasyOCR is unavailable."""
    try:
        reader = _load_ocr_reader()
        results = reader.readtext(image_bgr)
    except Exception as exc:
        logger.warning("EasyOCR unavailable or failed; falling back to YOLO-only detections: %s", exc)
        return []

    ocr_dets = []
    for bbox, text, ocr_conf in results:
        clean_text = (text or "").strip()
        if not clean_text or float(ocr_conf) < min_conf:
            continue
        pattern = _match_ocr_pattern(clean_text)
        if pattern is None:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if x2 <= x1 or y2 <= y1:
            continue
        ocr_dets.append(
            {
                "pattern": pattern,
                "confidence": float(min(0.95, max(min_conf, float(ocr_conf)))),
                "box": [x1, y1, x2, y2],
                "source": "ocr",
                "text": clean_text,
            }
        )
    return ocr_dets


def _box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _deduplicate_detections(detections, iou_threshold=0.4):
    """Greedy NMS across detections sorted by confidence descending."""
    ranked = sorted(
        detections,
        key=lambda d: (float(d["confidence"]), 1 if d.get("source") == "yolo" else 0),
        reverse=True,
    )
    kept = []
    for det in ranked:
        if any(_box_iou(det["box"], k["box"]) > iou_threshold for k in kept):
            continue
        kept.append(det)
    return kept


def _draw_detections(image_bgr, detections):
    """Render clean labeled bounding boxes on a copy of the BGR screenshot."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 360)))
    font_scale = max(0.5, min(0.95, min(h, w) / 1100.0))
    font_thickness = max(1, thickness - 1)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        ix1 = max(0, min(w - 1, int(round(x1))))
        iy1 = max(0, min(h - 1, int(round(y1))))
        ix2 = max(0, min(w - 1, int(round(x2))))
        iy2 = max(0, min(h - 1, int(round(y2))))
        if ix2 <= ix1 or iy2 <= iy1:
            continue

        pattern = det["pattern"]
        color = CLASS_COLORS_BGR.get(pattern, (0, 200, 255))
        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, thickness)

        src_tag = "OCR" if det.get("source") == "ocr" else "YOLO"
        label = f"{pattern} ({src_tag}) {det['confidence']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        pad_x, pad_y = 6, 4

        label_top = iy1 - th - 2 * pad_y
        if label_top < 0:
            label_top = iy1
        label_bottom = min(h - 1, label_top + th + 2 * pad_y)
        label_right = min(w - 1, ix1 + tw + 2 * pad_x)
        label_left = max(0, label_right - (tw + 2 * pad_x))

        cv2.rectangle(canvas, (label_left, label_top), (label_right, label_bottom), color, -1)
        text_y = min(h - 2, label_bottom - pad_y - max(0, baseline // 2))
        cv2.putText(
            canvas,
            label,
            (label_left + pad_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    return canvas


def write_yaml(dataset_dir):
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        sub_path = os.path.join(dataset_dir, sub)
        if not os.path.isdir(sub_path):
            raise FileNotFoundError(
                f"Expected dataset subdirectory missing: {sub_path}. "
                "Required structure: images/train, images/val, labels/train, labels/val."
            )

    cfg = {
        "path": os.path.abspath(dataset_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {i: c for i, c in enumerate(CLASSES)},
    }
    path = os.path.join(dataset_dir, "darkui.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return path


def train(args):
    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
    data_yaml = write_yaml(args.data)
    model = YOLO("yolov8n.pt")  # smallest base model for fine-tuning on dark-pattern dataset
    model.train(data=data_yaml, epochs=args.epochs, imgsz=640, batch=16, patience=15)
    metrics = model.val()
    print("mAP@50 overall:", metrics.box.map50)
    for i, m in enumerate(metrics.box.maps):  # per-class mAP50-95
        label = CLASSES[i] if i < len(CLASSES) else f"class_{i}"
        print(f"  {label:18s} mAP50-95: {m:.3f}")


def detect(weights_path, image_path, conf=0.25):
    """Returns (n_patterns, severity, detections list, annotated BGR image)."""
    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not (0.0 < conf <= 1.0):
        raise ValueError(f"Confidence threshold must be in (0, 1], got {conf}")

    model = load_model(weights_path)
    image_bgr = _read_image_bgr(image_path)
    r = model.predict(image_bgr, conf=conf, verbose=False)[0]
    names = _extract_class_names(getattr(r, "names", None)) or _extract_class_names(model.names)

    yolo_dets = []
    if r.boxes is not None:
        for b in r.boxes:
            cls_id = int(b.cls)
            if cls_id not in names:
                raise ValueError(f"Unknown class id {cls_id} returned by model '{weights_path}'.")
            name = names[cls_id]
            if name not in SEVERITY:
                raise ValueError(f"Unexpected class '{name}' not in allowed dark-pattern classes {CLASSES}.")
            yolo_dets.append(
                {
                    "pattern": name,
                    "confidence": float(b.conf),
                    "box": [float(v) for v in b.xyxy[0]],
                    "source": "yolo",
                }
            )

    ocr_dets = _detect_ocr_cues(image_bgr, min_conf=conf)
    dets = _deduplicate_detections(yolo_dets + ocr_dets, iou_threshold=0.4)
    severity = sum(SEVERITY[d["pattern"]] for d in dets)
    annotated = _draw_detections(image_bgr, dets)
    return len(dets), severity, dets, annotated


def predict(args):
    n, sev, dets, img = detect(args.weights, args.image)
    print(f"Patterns found: {n}, severity score: {sev}")
    for d in dets:
        src = d.get("source", "yolo").upper()
        extra = f" | text='{d['text']}'" if d.get("text") else ""
        print(f"  - {d['pattern']} [{src}] ({d['confidence']:.2f}){extra}")
    if not cv2.imwrite("annotated.png", img):
        raise RuntimeError("Failed to write annotated.png")
    print("Saved annotated.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="dataset")
    t.add_argument("--epochs", type=int, default=60)
    p = sub.add_parser("predict")
    p.add_argument("--weights", required=True)
    p.add_argument("--image", required=True)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)
