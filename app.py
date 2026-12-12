"""
TRUST_AUDITOR — Unified Product Trust & Deception Auditor (Streamlit App)

Single-pass multimodal audit combining:
  - Module B: YOLOv8 + EasyOCR hybrid UI dark-pattern detection
  - Module A: Review manipulation heuristics (OCR-extracted reviews or GraphSAGE CSV scores)
  - Fusion Layer: Logistic Regression fusion model -> 0–100 Trust Score & Verdict

Run:
  python -m streamlit run app.py
"""
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import math
import os
import re

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from module_b_darkui import (
    CLASSES,
    SEVERITY,
    _deduplicate_detections,
    _draw_detections,
    _extract_class_names,
    _match_ocr_pattern,
    _validate_darkui_model,
)

FUSION_MODEL_PATH = "fusion_model.joblib"
TEST_REVIEW_SCORES_PATH = "FINAL_review_scores_test_only.csv"
DEMO_LISTING_REVIEWS_PATH = "demo_listing_reviews.csv"
DEFAULT_WEIGHTS_PATH = "best.pt"

# Auto-router keyword cues
UI_CUES = [
    "buy now",
    "add to cart",
    "left in stock",
    "selling fast",
    "offer ends",
    "flash sale",
    "limited time",
    "protection plan",
    "warranty",
    "pre-selected",
    "auto-renew",
    "no thanks",
    "mrp",
    "discount",
    "checkout",
    "subtotal",
    "viewing right now",
]

REVIEW_CUES = [
    "verified purchase",
    "star",
    "stars",
    "★",
    "out of 5",
    "helpful",
    "reviewed on",
    "best product",
    "worst",
    "recommend",
    "broken",
    "fake",
    "scam",
    "waste of money",
    "amazing quality",
    "delivery",
]

PATTERN_BADGE_STYLES = {
    "fake_timer": ("Fake Timer", "#F59E0B", "rgba(245, 158, 11, 0.16)"),
    "scarcity_message": ("Scarcity Message", "#EF4444", "rgba(239, 68, 68, 0.16)"),
    "prechecked_addon": ("Prechecked Add-On", "#A855F7", "rgba(168, 85, 247, 0.18)"),
    "confirm_shaming": ("Confirm Shaming", "#06B6D4", "rgba(6, 182, 212, 0.16)"),
}

HYPE_PHRASES = (
    "best product ever",
    "must buy",
    "life changing",
    "changed my life",
    "100% recommend",
    "highly recommend",
    "amazing quality",
    "five stars",
    "5 stars",
    "worth every penny",
    "game changer",
    "exceeded expectations",
    "buy it now",
    "buy now",
    "don't think twice",
    "top notch",
    "superb quality",
    "awesome product",
    "best purchase",
    "perfect in every way",
    "mind blowing",
    "love it so much",
    "best ever",
)

POSITIVE_WORDS = {
    "amazing",
    "awesome",
    "best",
    "clean",
    "durable",
    "excellent",
    "fantastic",
    "fast",
    "good",
    "great",
    "happy",
    "helpful",
    "incredible",
    "love",
    "loved",
    "nice",
    "perfect",
    "recommend",
    "reliable",
    "satisfied",
    "solid",
    "superb",
    "wonderful",
    "worth",
}

NEGATIVE_WORDS = {
    "awful",
    "bad",
    "broken",
    "cheap",
    "defective",
    "disappointed",
    "disappointing",
    "fake",
    "garbage",
    "hate",
    "horrible",
    "junk",
    "poor",
    "refund",
    "scam",
    "terrible",
    "trash",
    "useless",
    "waste",
    "worst",
}

STAR_PREFIX_RE = re.compile(
    r"^\s*(?:\[?\s*([1-5])\s*(?:/\s*5|stars?|★|⭐|\*)\s*\]?[:\-\s]*)",
    re.IGNORECASE,
)
STAR_INLINE_RE = re.compile(r"\b([1-5])\s*(?:/\s*5|stars?)\b", re.IGNORECASE)

BOILERPLATE_RE = re.compile(
    r"^(helpful\??|ratings?\s*&\s*reviews|customer\s*reviews|most\s*helpful|size\s*bought.*|\d+\.\d+\s*★?.*ratings?\)?)$",
    re.IGNORECASE,
)


def _merge_ocr_review_lines(raw_lines):
    """Merge star-rating header lines with the review text line below them and drop boilerplate."""
    cleaned = []
    for line in raw_lines:
        ln = re.sub(r"\s+", " ", line).strip()
        if len(ln) < 4:
            continue
        if BOILERPLATE_RE.match(ln):
            continue
        cleaned.append(ln)

    merged = []
    i = 0
    while i < len(cleaned):
        curr = cleaned[i]
        is_header_only = bool(STAR_PREFIX_RE.search(curr) or STAR_INLINE_RE.search(curr)) and (
            "verified purchase" in curr.lower() or len(curr.split()) <= 5
        )
        if is_header_only and i + 1 < len(cleaned):
            nxt = cleaned[i + 1]
            nxt_is_header = bool(STAR_PREFIX_RE.search(nxt) or STAR_INLINE_RE.search(nxt)) and (
                "verified purchase" in nxt.lower() or len(nxt.split()) <= 5
            )
            if not nxt_is_header:
                merged.append(f"{curr} — {nxt}")
                i += 2
                continue
        merged.append(curr)
        i += 1
    return merged


def analyze_pasted_reviews(ocr_text):
    """
    Estimate review-manipulation signals from OCR text.

    This is a lightweight text heuristic for screenshots; it is not the
    GraphSAGE model trained on YelpChi. Returns (farm_score, rev_info), where
    farm_score is a 0-1 risk estimate and rev_info matches the review UI.
    """
    raw_lines = [line for line in (ocr_text or "").splitlines()]
    lines = _merge_ocr_review_lines(raw_lines)
    if not lines:
        return 0.0, {
            "n_reviews": 0, "duplicate_count": 0, "hype_count": 0,
            "mismatch_count": 0, "duplicate_score": 0.0, "hype_score": 0.0,
            "length_burst_score": 0.0, "mismatch_score": 0.0,
        }

    review_lines = [
        line for line in lines
        if len(line.split()) >= 4
        or STAR_PREFIX_RE.search(line)
        or STAR_INLINE_RE.search(line)
        or any(word in line.lower() for word in POSITIVE_WORDS | NEGATIVE_WORDS)
    ]
    if not review_lines:
        review_lines = lines

    normalized = [
        re.sub(r"[^a-z0-9 ]", "", line.lower()).strip()
        for line in review_lines
    ]
    duplicate_indexes = set()
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            a, b = normalized[i], normalized[j]
            if a and b and SequenceMatcher(None, a, b).ratio() >= 0.85:
                duplicate_indexes.add(j)
    duplicate_count = len(duplicate_indexes)

    hype_hits = [
        line for line in review_lines
        if any(phrase in line.lower() for phrase in HYPE_PHRASES)
        or line.count("!") >= 2
    ]

    lengths = [len(line.split()) for line in review_lines]
    if len(lengths) >= 3:
        median_len = float(np.median(lengths))
        long_or_short = sum(
            1 for n in lengths
            if n >= max(30, median_len * 3) or (n <= 3 and median_len >= 8)
        )
        length_burst_score = long_or_short / len(lengths)
    else:
        length_burst_score = 0.0

    mismatch_count = 0
    rated_count = 0
    for line in review_lines:
        rating_match = STAR_PREFIX_RE.search(line) or STAR_INLINE_RE.search(line)
        if not rating_match:
            continue
        rating = int(rating_match.group(1))
        words = set(re.findall(r"[a-z]+", line.lower()))
        positive = bool(words & POSITIVE_WORDS)
        negative = bool(words & NEGATIVE_WORDS)
        if positive or negative:
            rated_count += 1
            if (rating >= 4 and negative and not positive) or (rating <= 2 and positive and not negative):
                mismatch_count += 1

    n_reviews = len(review_lines)
    duplicate_score = duplicate_count / max(1, n_reviews)
    hype_score = len(hype_hits) / max(1, n_reviews)
    mismatch_score = mismatch_count / max(1, rated_count)

    # Weighted heuristic risk. Keep all component scores within [0, 1].
    farm_score = float(np.clip(
        0.40 * duplicate_score
        + 0.35 * hype_score
        + 0.15 * length_burst_score
        + 0.45 * mismatch_score,
        0.0, 1.0
    ))
    rev_info = {
        "n_reviews": n_reviews,
        "duplicate_count": duplicate_count,
        "hype_count": len(hype_hits),
        "mismatch_count": mismatch_count,
        "duplicate_score": float(np.clip(duplicate_score, 0, 1)),
        "hype_score": float(np.clip(hype_score, 0, 1)),
        "length_burst_score": float(np.clip(length_burst_score, 0, 1)),
        "mismatch_score": float(np.clip(mismatch_score, 0, 1)),
    }
    return farm_score, rev_info


DEMO_PRESETS = {
    "1. Trusted Storefront (Clean UI + Authentic Reviews)": {
        "image_path": os.path.join("dataset", "images", "val", "ui_val_000.png"),
        "description": "Clean storefront banner paired with a low-risk slice of organic YelpChi test reviews.",
        "n_high": 0,
        "n_low": 25,
        "seed": 101,
    },
    "2. Guilt-Trip Opt-Out (Confirm Shaming + Mixed Reviews)": {
        "image_path": os.path.join("dataset", "images", "train", "ui_train_003.png"),
        "description": "Discount popup using confirm-shaming paired with a mixed YelpChi review slice.",
        "n_high": 16,
        "n_low": 9,
        "seed": 202,
    },
    "3. Sneaky Checkout Add-On (Prechecked Extra + Coordinated Reviews)": {
        "image_path": os.path.join("dataset", "images", "train", "ui_train_020.png"),
        "description": "Checkout screen with pre-selected add-on / warranty upsell paired with high-risk reviews.",
        "n_high": 20,
        "n_low": 5,
        "seed": 303,
    },
    "4. Flash-Sale Pressure Trap (Countdown + Scarcity + Review Farm)": {
        "image_path": os.path.join("dataset", "images", "val", "ui_val_002.png"),
        "description": "Listing combining countdown timers and low-stock scarcity with coordinated fake reviews.",
        "n_high": 23,
        "n_low": 2,
        "seed": 404,
    },
}


def inject_custom_css():
    st.markdown(
        """
        <style>
        /* Dark-mode SaaS theme & canvas */
        .stApp {
            background: radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.08), transparent 36%),
                        radial-gradient(circle at 88% 15%, rgba(168, 85, 247, 0.09), transparent 38%),
                        #070B14;
            color: #F1F5F9;
        }
        section[data-testid="stSidebar"] {
            background-color: #0B1120;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }

        /* Hero Header Banner with gradient border */
        .hero-wrap {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.55), rgba(168, 85, 247, 0.55), rgba(16, 185, 129, 0.45));
            padding: 1.5px;
            border-radius: 18px;
            margin-bottom: 1.25rem;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
        }
        .hero-inner {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(11, 17, 32, 0.98));
            border-radius: 16.5px;
            padding: 1.35rem 1.75rem;
        }
        .hero-eyebrow {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.30);
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 1.72rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            color: #F8FAFC;
        }
        .hero-sub {
            margin: 0.4rem 0 0 0;
            font-size: 0.94rem;
            color: #94A3B8;
        }

        /* Glassmorphism cards */
        .glass-card {
            background: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
        }
        .card-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.65rem 0;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .muted-text {
            color: #94A3B8;
            font-size: 0.88rem;
        }

        /* Colored pill badges */
        .pill-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            margin: 2px 6px 6px 0;
        }
        .mode-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            background: rgba(30, 41, 59, 0.75);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 12px;
            padding: 10px 16px;
            margin: 0.6rem 0 1rem 0;
        }
        .mode-pill {
            background: rgba(56, 189, 248, 0.16);
            color: #7DD3FC;
            border: 1px solid rgba(56, 189, 248, 0.42);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
        }

        /* Horizontal risk comparison bar */
        .risk-bar-row {
            margin: 0.55rem 0;
        }
        .risk-bar-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            color: #CBD5E1;
            margin-bottom: 4px;
            font-weight: 600;
        }
        .risk-track {
            width: 100%;
            height: 11px;
            background: rgba(148, 163, 184, 0.16);
            border-radius: 999px;
            overflow: hidden;
        }
        .risk-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.35s ease;
        }
        /* Mobile responsiveness */
@media (max-width: 768px) {
    .block-container {
        padding-top: 0.9rem;
        padding-left: 0.75rem;
        padding-right: 0.75rem;
        padding-bottom: 1.5rem;
    }
    .hero-inner {
        padding: 1rem 1.1rem;
    }
    .hero-title {
        font-size: 1.28rem;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.84rem;
    }
    .glass-card {
        padding: 0.9rem 0.95rem;
        border-radius: 12px;
    }
    .card-title {
        font-size: 0.95rem;
    }
    .pill-badge {
        font-size: 0.74rem;
        padding: 3px 9px;
    }
    .mode-banner {
        padding: 8px 12px;
        gap: 6px;
    }
    /* Make the SVG Trust Score gauge scale cleanly on narrow screens */
    svg[aria-label="Trust Score Gauge"] {
        width: 148px;
        height: 148px;
    }
    /* Prevent metric values from clipping or wrapping awkwardly */
    [data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
    /* Full-width primary Analyze button on phones */
    .stButton > button {
        width: 100%;
    }
    /* Make radio options easier to tap */
    [data-testid="stRadio"] > div {
        gap: 0.4rem;
    }
    [data-testid="stHorizontalBlock"] {
        gap: 0.5rem;
    }
}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_fusion_model(path, mtime_ns):
    return joblib.load(path)


@st.cache_resource
def load_yolo_model(abs_weights_path, mtime_ns):
    model = YOLO(abs_weights_path)
    _validate_darkui_model(model, abs_weights_path)
    return model


@st.cache_resource
def load_ocr_reader():
    """Load EasyOCR once per session; returns None gracefully if unavailable."""
    try:
        import easyocr

        return easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception:
        return None


@st.cache_data
def load_csv_from_disk(path, mtime_ns):
    return pd.read_csv(path)


def _group_ocr_lines(ocr_results, min_conf=0.20):
    """Merge OCR word/phrase boxes sharing the same visual baseline into clean lines."""
    items = []
    for bbox, text, conf in ocr_results:
        clean = (text or "").strip()
        if not clean or float(conf) < min_conf:
            continue
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        items.append(
            {
                "x1": min(xs),
                "y_mid": 0.5 * (min(ys) + max(ys)),
                "h": max(1.0, max(ys) - min(ys)),
                "text": clean,
            }
        )
    if not items:
        return []

    items.sort(key=lambda it: (it["y_mid"], it["x1"]))
    rows = []
    for it in items:
        placed = False
        for row in rows:
            ref_y = row["y_mid"]
            tol = 0.60 * max(row["h"], it["h"])
            if abs(it["y_mid"] - ref_y) <= tol:
                row["items"].append(it)
                row["y_mid"] = sum(x["y_mid"] for x in row["items"]) / len(row["items"])
                row["h"] = max(row["h"], it["h"])
                placed = True
                break
        if not placed:
            rows.append({"y_mid": it["y_mid"], "h": it["h"], "items": [it]})

    lines = []
    for row in rows:
        row["items"].sort(key=lambda x: x["x1"])
        joined = " ".join(x["text"] for x in row["items"]).strip()
        if joined:
            lines.append(joined)
    return lines


def run_single_pass_inference(weights_path, image_bgr, conf=0.25):
    """
    Single-pass inference on an image:
      1) YOLOv8 dark-pattern box prediction (with area & confidence sanity filters)
      2) EasyOCR text extraction + dark-pattern cue matching
      3) IoU deduplication + bounding-box rendering
    """
    if not weights_path or not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Trained Module B YOLO weights not found at '{weights_path}'. "
            "Verify best.pt exists or update the weights path in the sidebar."
        )

    abs_weights = os.path.abspath(weights_path)
    model = load_yolo_model(abs_weights, os.stat(abs_weights).st_mtime_ns)
    r = model.predict(image_bgr, conf=conf, verbose=False)[0]
    names = _extract_class_names(getattr(r, "names", None)) or _extract_class_names(model.names)

    img_h, img_w = image_bgr.shape[:2]
    img_area = max(1.0, float(img_h * img_w))

    yolo_dets = []
    if r.boxes is not None:
        for b in r.boxes:
            cls_id = int(b.cls)
            if cls_id not in names:
                continue
            name = names[cls_id]
            if name not in SEVERITY:
                continue

            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            box_area = max(0.0, (x2 - x1) * (y2 - y1))
            box_conf = float(b.conf)

            # Filter 1: drop giant boxes covering > 45% of the screenshot (product photos / full page)
            if (box_area / img_area) > 0.45:
                continue

            # Filter 2: drop weak YOLO-only false positives on real mobile UIs
            if box_conf < 0.70:
                continue

            yolo_dets.append(
                {
                    "pattern": name,
                    "confidence": box_conf,
                    "box": [x1, y1, x2, y2],
                    "source": "yolo",
                }
            )

    ocr_raw = []
    reader = load_ocr_reader()
    if reader is not None:
        try:
            ocr_raw = reader.readtext(image_bgr)
        except Exception:
            ocr_raw = []

    ocr_cue_dets = []
    for bbox, text, ocr_conf in ocr_raw:
        clean_text = (text or "").strip()
        if not clean_text or float(ocr_conf) < conf:
            continue
        pattern = _match_ocr_pattern(clean_text)
        if pattern is None:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if x2 <= x1 or y2 <= y1:
            continue
        ocr_cue_dets.append(
            {
                "pattern": pattern,
                "confidence": float(min(0.95, max(conf, float(ocr_conf)))),
                "box": [x1, y1, x2, y2],
                "source": "ocr",
                "text": clean_text,
            }
        )

    detections = _deduplicate_detections(yolo_dets + ocr_cue_dets, iou_threshold=0.4)
    severity = sum(SEVERITY[d["pattern"]] for d in detections)
    annotated_bgr = _draw_detections(image_bgr, detections)
    ocr_lines = _group_ocr_lines(ocr_raw, min_conf=0.20)
    ocr_text = "\n".join(ocr_lines)

    return {
        "yolo_boxes": yolo_dets,
        "detections": detections,
        "n_patterns": len(detections),
        "severity": severity,
        "annotated_bgr": annotated_bgr,
        "ocr_lines": ocr_lines,
        "ocr_text": ocr_text,
        "ocr_available": reader is not None,
    }


def detect_screenshot_type(ocr_text, yolo_boxes):
    text = (ocr_text or "").lower()

    ui_keywords = UI_CUES
    review_keywords = REVIEW_CUES + [
        "ratings & reviews",
        "customer reviews",
        "most helpful",
        "helpful?",
        "size bought",
    ]

    has_ui_text = any(k in text for k in ui_keywords)
    has_review_text = any(k in text for k in review_keywords)

    # Review-only screenshot: ignore false-positive YOLO boxes completely
    if has_review_text and not has_ui_text:
        return (
            False,
            True,
            "Detected Mode: Customer Reviews Screenshot",
            "reviews",
        )

    # UI-only screenshot
    if has_ui_text and not has_review_text:
        return (
            True,
            False,
            "Detected Mode: Product / Checkout UI Screenshot",
            "ui",
        )

    # Full product page (both present)
    if has_ui_text and has_review_text:
        return (
            True,
            True,
            "Detected Mode: Full Product Page (UI Dark Patterns + Reviews)",
            "both",
        )

    # Fallback only when OCR text has no clear cues
    has_ui_fallback = len(yolo_boxes) > 0
    return (
        has_ui_fallback,
        True,
        "Detected Mode: General Screenshot (Running both checks)",
        "fallback" if has_ui_fallback else "reviews",
    )


def compute_ui_risk(n_patterns, severity):
    """Smooth [0.0, 1.0] UI dark-pattern risk estimate from detection count and severity."""
    if n_patterns <= 0 and severity <= 0:
        return 0.0
    return float(np.clip(1.0 - math.exp(-0.22 * float(severity) - 0.08 * float(n_patterns)), 0.0, 1.0))


def score_verdict_style(trust_score):
    """Return (label, accent_hex, badge_bg_rgba, border_rgba) using Part 2 thresholds."""
    if trust_score >= 70:
        return ("Trustworthy", "#10B981", "rgba(16, 185, 129, 0.16)", "rgba(16, 185, 129, 0.45)")
    if trust_score >= 45:
        return ("Moderate Risk", "#F59E0B", "rgba(245, 158, 11, 0.16)", "rgba(245, 158, 11, 0.45)")
    return ("High Risk", "#EF4444", "rgba(239, 68, 68, 0.16)", "rgba(239, 68, 68, 0.45)")


def compute_fused_assessment(fusion_model, farm_score, n_pat, sev):
    """Compute fused 0–100 Trust Score and attribution from Logistic Regression fusion_model.joblib."""
    risk_prob = float(fusion_model.predict_proba(np.array([[farm_score, n_pat, sev]], dtype=float))[0, 1])
    trust_score = int(np.clip(round(100.0 * (1.0 - risk_prob)), 0, 100))
    label, color, bg_rgba, border_rgba = score_verdict_style(trust_score)

    r_none = float(fusion_model.predict_proba(np.array([[0.0, 0.0, 0.0]], dtype=float))[0, 1])
    r_rev = float(fusion_model.predict_proba(np.array([[farm_score, 0.0, 0.0]], dtype=float))[0, 1])
    r_ui = float(fusion_model.predict_proba(np.array([[0.0, float(n_pat), float(sev)]], dtype=float))[0, 1])

    rev_contrib = max(0.0, 0.5 * ((r_rev - r_none) + (risk_prob - r_ui)))
    ui_contrib = max(0.0, 0.5 * ((r_ui - r_none) + (risk_prob - r_rev)))
    total_deducted = max(0, 100 - trust_score)
    total_c = rev_contrib + ui_contrib
    if total_deducted == 0 or total_c <= 1e-9:
        rev_pts, ui_pts = 0, 0
    else:
        rev_pts = int(round(total_deducted * (rev_contrib / total_c)))
        ui_pts = max(0, total_deducted - rev_pts)

    return {
        "trust_score": trust_score,
        "risk_prob": risk_prob,
        "verdict_label": label,
        "accent_color": color,
        "badge_bg": bg_rgba,
        "badge_border": border_rgba,
        "total_deducted": total_deducted,
        "review_deduction_pts": rev_pts,
        "ui_deduction_pts": ui_pts,
    }


def render_trust_gauge_svg(trust_score, verdict_label, accent_color, badge_bg, badge_border, subtitle):
    """Render a 0–100 circular SVG Trust Score gauge paired with a verdict pill badge."""
    radius = 64
    circumference = 2.0 * math.pi * radius
    pct = max(0.0, min(100.0, float(trust_score))) / 100.0
    dash_offset = circumference * (1.0 - pct)

    st.markdown(
        f"""
        <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; padding:8px 4px;">
            <svg width="176" height="176" viewBox="0 0 176 176" aria-label="Trust Score Gauge">
                <defs>
                    <filter id="gaugeGlow" x="-25%" y="-25%" width="150%" height="150%">
                        <feDropShadow dx="0" dy="0" stdDeviation="4" flood-color="{accent_color}" flood-opacity="0.55"/>
                    </filter>
                </defs>
                <circle cx="88" cy="88" r="{radius}" fill="none" stroke="rgba(148,163,184,0.18)" stroke-width="14" />
                <circle
                    cx="88" cy="88" r="{radius}" fill="none"
                    stroke="{accent_color}" stroke-width="14" stroke-linecap="round"
                    stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}"
                    transform="rotate(-90 88 88)" filter="url(#gaugeGlow)"
                />
                <text x="88" y="86" text-anchor="middle" fill="#F8FAFC" font-size="38" font-weight="800" font-family="system-ui, sans-serif">{trust_score}</text>
                <text x="88" y="109" text-anchor="middle" fill="#94A3B8" font-size="13" font-weight="600" font-family="system-ui, sans-serif">TRUST SCORE / 100</text>
            </svg>
            <div class="pill-badge" style="color:{accent_color}; background:{badge_bg}; border:1.5px solid {badge_border}; font-size:0.94rem; margin-top:6px;">
                ● {verdict_label}
            </div>
            <div class="muted-text" style="text-align:center; margin-top:6px;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_breakdown_bars(review_risk_pct, ui_risk_pct, show_reviews=True, show_ui=True):
    """Render compact horizontal risk bars comparing Review Manipulation Risk vs UI Dark-Pattern Risk."""
    rev_text = f"{review_risk_pct:.0f}%" if show_reviews else "Not present in screenshot"
    ui_text = f"{ui_risk_pct:.0f}%" if show_ui else "Not present in screenshot"
    rev_w = f"{min(100.0, max(0.0, review_risk_pct)):.1f}%" if show_reviews else "0%"
    ui_w = f"{min(100.0, max(0.0, ui_risk_pct)):.1f}%" if show_ui else "0%"

    rev_color = "#EF4444" if review_risk_pct >= 55 else ("#F59E0B" if review_risk_pct >= 25 else "#10B981")
    ui_color = "#EF4444" if ui_risk_pct >= 55 else ("#F59E0B" if ui_risk_pct >= 25 else "#10B981")

    st.markdown(
        f"""
        <div class="risk-bar-row">
            <div class="risk-bar-head">
                <span>Review Manipulation Risk</span>
                <span>{rev_text}</span>
            </div>
            <div class="risk-track">
                <div class="risk-fill" style="width:{rev_w}; background:{rev_color};"></div>
            </div>
        </div>
        <div class="risk-bar-row">
            <div class="risk-bar-head">
                <span>UI Dark-Pattern Risk</span>
                <span>{ui_text}</span>
            </div>
            <div class="risk-track">
                <div class="risk-fill" style="width:{ui_w}; background:{ui_color};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pattern_pills(detections):
    if not detections:
        st.markdown(
            '<span class="pill-badge" style="color:#10B981; background:rgba(16,185,129,0.14); border:1px solid rgba(16,185,129,0.38);">✓ Clean UI — No Dark Patterns Found</span>',
            unsafe_allow_html=True,
        )
        return

    pills_html = []
    for d in detections:
        pat = d["pattern"]
        title, fg, bg = PATTERN_BADGE_STYLES.get(pat, (pat, "#38BDF8", "rgba(56,189,248,0.15)"))
        src = d.get("source", "yolo").upper()
        pills_html.append(
            f'<span class="pill-badge" style="color:{fg}; background:{bg}; border:1px solid {fg};">'
            f'{title} · {d["confidence"]:.0%} ({src})</span>'
        )
    st.markdown("".join(pills_html), unsafe_allow_html=True)


def _decode_image_bytes(raw_bytes):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode uploaded image. Please upload a valid PNG, JPG, JPEG, or WEBP file.")
    return img


def _load_image_from_path(image_path):
    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image at '{image_path}'.")
    return img


def _build_pattern_table(detections):
    rows = []
    for d in detections:
        pat = d["pattern"]
        rows.append(
            {
                "Dark Pattern": pat,
                "Source": d.get("source", "yolo").upper(),
                "Confidence": round(float(d["confidence"]), 3),
                "Severity Weight": int(SEVERITY.get(pat, 1)),
                "Matched Text (OCR)": d.get("text", "—"),
            }
        )
    return pd.DataFrame(rows)


def _render_ui_section(orig_bgr, result, ui_risk_pct):
    st.markdown('<div class="glass-card"><div class="card-title">🛡️ Module B: UI Dark-Pattern Detection</div>', unsafe_allow_html=True)
    render_pattern_pills(result["detections"])

    img_col1, img_col2 = st.columns(2)
    img_col1.image(orig_bgr[:, :, ::-1], caption="Original Screenshot", width="stretch")
    img_col2.image(result["annotated_bgr"][:, :, ::-1], caption="YOLOv8 + EasyOCR Annotated", width="stretch")

    m1, m2, m3 = st.columns(3)
    m1.metric("Dark Patterns Found", result["n_patterns"])
    m2.metric("Total Severity Score", result["severity"])
    m3.metric("UI Risk Score", f"{ui_risk_pct:.0f}%")

    if result["detections"]:
        st.dataframe(_build_pattern_table(result["detections"]), width="stretch", hide_index=True)
    else:
        st.success("No dark-pattern boxes or deceptive UI text cues were detected.")
    st.markdown("</div>", unsafe_allow_html=True)


def _render_review_section(ocr_lines, farm_score, rev_info, from_ocr=True):
    st.markdown('<div class="glass-card"><div class="card-title">📝 Module A: Customer Review Farm Analysis</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Review Risk (farm_score)", f"{farm_score * 100:.0f}%")
    c2.metric("Reviews Analyzed", rev_info["n_reviews"])
    c3.metric("Duplicate / Near-Dup", rev_info["duplicate_count"])
    c4.metric("Hype / Mismatch Hits", f"{rev_info['hype_count']} / {rev_info['mismatch_count']}")

    # Explicit "Why it was flagged" summary
    reasons = []
    if rev_info["hype_count"] > 0:
        reasons.append(f"**Generic hype / bursty punctuation** detected in **{rev_info['hype_count']} of {rev_info['n_reviews']}** reviews ({rev_info['hype_score'] * 100:.0f}%)")
    if rev_info["mismatch_count"] > 0:
        reasons.append(f"**Rating–sentiment mismatch** in **{rev_info['mismatch_count']}** reviews (e.g., 5★ with negative words or 1★ with positive words)")
    if rev_info["duplicate_count"] > 0:
        reasons.append(f"**Duplicate / copy-pasted phrasing** found **{rev_info['duplicate_count']}** time(s) ({rev_info['duplicate_score'] * 100:.0f}%)")
    if rev_info["length_burst_score"] > 0:
        reasons.append(f"**Unusual review length burst** ({rev_info['length_burst_score'] * 100:.0f}%)")

    if reasons:
        bullet_list = "".join(f"<li>{r}</li>" for r in reasons)
        st.markdown(
            f"""
            <div style="background:rgba(239,68,68,0.10); border:1px solid rgba(239,68,68,0.35); border-radius:10px; padding:10px 14px; margin:8px 0 10px 0; font-size:0.9rem;">
                <strong style="color:#FCA5A5;">Why these reviews were flagged:</strong>
                <ul style="margin:6px 0 0 18px; color:#E2E8F0; line-height:1.6;">
                    {bullet_list}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.success("No duplicate phrasing, generic hype, or rating–sentiment mismatches detected.")

    if from_ocr:
        with st.expander("OCR-Extracted Reviews", expanded=False):
            if ocr_lines:
                for idx, line in enumerate(ocr_lines, start=1):
                    st.write(f"{idx}. {line}")
            else:
                st.caption("No readable text lines were extracted by EasyOCR.")
    st.markdown("</div>", unsafe_allow_html=True)


def sample_preset_probs(test_df, n_high, n_low, seed):
    if "fake_prob" not in test_df.columns:
        raise ValueError(f"Expected 'fake_prob' column in {TEST_REVIEW_SCORES_PATH}.")
    probs_series = pd.to_numeric(test_df["fake_prob"], errors="coerce").dropna()
    low_pool = probs_series[probs_series <= 0.15]
    high_pool = probs_series[probs_series >= 0.70]
    if low_pool.empty or high_pool.empty:
        raise ValueError("Reference review dataset does not have both low- and high-risk slices.")

    rng = np.random.default_rng(seed)
    parts = []
    if n_low > 0:
        idx_low = rng.choice(low_pool.index.to_numpy(), size=n_low, replace=len(low_pool) < n_low)
        parts.append(low_pool.loc[idx_low].to_numpy(dtype=float))
    if n_high > 0:
        idx_high = rng.choice(high_pool.index.to_numpy(), size=n_high, replace=len(high_pool) < n_high)
        parts.append(high_pool.loc[idx_high].to_numpy(dtype=float))
    return np.concatenate(parts) if parts else np.array([], dtype=float)


def parse_review_csv(source, selected_listing_id=None):
    try:
        df = pd.read_csv(source)
    except Exception as exc:
        raise ValueError(f"Could not read review CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Review CSV is empty.")
    if "fake_prob" not in df.columns:
        raise ValueError("CSV must contain a 'fake_prob' column.")

    id_col = next((c for c in ("listing_id", "product_id") if c in df.columns), None)
    listing_ids = []
    filtered_df = df
    if id_col is not None:
        listing_ids = df[id_col].dropna().unique().tolist()
        if not listing_ids:
            raise ValueError(f"Column '{id_col}' contains only missing values.")
        target_id = selected_listing_id if selected_listing_id in listing_ids else listing_ids[0]
        filtered_df = df[df[id_col] == target_id]

    probs = pd.to_numeric(filtered_df["fake_prob"], errors="coerce")
    if probs.isna().any() or not np.isfinite(probs).all():
        raise ValueError("Column 'fake_prob' contains missing, non-numeric, or non-finite values.")
    if ((probs < 0.0) | (probs > 1.0)).any():
        raise ValueError("Column 'fake_prob' must contain probabilities between 0.0 and 1.0.")
    if len(probs) == 0:
        raise ValueError("No review rows remain after filtering.")
    return probs.to_numpy(dtype=float), df, id_col, listing_ids


def render_smart_audit_mode(weights_path, conf_thr):
    st.markdown(
        '<div class="glass-card"><div class="card-title">📸 Smart Screenshot Audit (Auto-Detect)</div>'
        '<div class="muted-text">Upload any product page, checkout screen, or customer reviews screenshot. '
        'The auditor automatically detects what is in the image and runs the matching deception checks in a single pass.</div></div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload product, checkout, or reviews screenshot",
        type=["png", "jpg", "jpeg", "webp"],
        key="smart_uploader",
    )
    analyze_clicked = st.button("Analyze Screenshot", type="primary")

    if uploaded is None:
        st.info("Upload a screenshot (`png`, `jpg`, `jpeg`, `webp`) and click **Analyze Screenshot** to begin.")
        return

    raw_bytes = uploaded.getvalue()
    file_digest = hashlib.sha256(raw_bytes).hexdigest()

    if analyze_clicked:
        with st.spinner("Analyzing screenshot with YOLOv8 + EasyOCR..."):
            try:
                image_bgr = _decode_image_bytes(raw_bytes)
                scan = run_single_pass_inference(weights_path, image_bgr, conf=conf_thr)
            except Exception as exc:
                st.error(f"Screenshot analysis failed: {exc}")
                return

            has_ui, has_reviews, banner_text, mode_key = detect_screenshot_type(
                scan["ocr_text"], scan["yolo_boxes"]
            )
            farm_score, rev_info = analyze_pasted_reviews(scan["ocr_text"])
            ui_risk = compute_ui_risk(scan["n_patterns"], scan["severity"])

            st.session_state["smart_audit_result"] = {
                "digest": file_digest,
                "weights": weights_path,
                "conf": conf_thr,
                "image_bgr": image_bgr,
                "scan": scan,
                "has_ui": has_ui,
                "has_reviews": has_reviews,
                "banner_text": banner_text,
                "mode_key": mode_key,
                "farm_score": farm_score,
                "rev_info": rev_info,
                "ui_risk": ui_risk,
            }

    cached = st.session_state.get("smart_audit_result")
    if not cached or cached["digest"] != file_digest:
        st.caption("Screenshot ready — click **Analyze Screenshot** to run detection.")
        return

    scan = cached["scan"]
    has_ui = cached["has_ui"]
    has_reviews = cached["has_reviews"]
    mode_key = cached["mode_key"]
    farm_score = cached["farm_score"]
    rev_info = cached["rev_info"]
    ui_risk = cached["ui_risk"]

    # Mode status banner
    st.markdown(
        f"""
        <div class="mode-banner">
            <span class="mode-pill">{cached['banner_text']}</span>
            <span class="muted-text">Single-pass YOLOv8 + EasyOCR scan complete</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Overall Trust Score card
    st.markdown('<div class="glass-card"><div class="card-title">🎯 Overall Trust Score</div>', unsafe_allow_html=True)
    g_col, d_col = st.columns([1.05, 1.45])

    if (has_ui and has_reviews) or mode_key == "fallback":
        if not os.path.isfile(FUSION_MODEL_PATH):
            st.error(f"Fusion model '{FUSION_MODEL_PATH}' not found.")
            st.markdown("</div>", unsafe_allow_html=True)
            return
        fusion_model = load_fusion_model(FUSION_MODEL_PATH, os.stat(FUSION_MODEL_PATH).st_mtime_ns)
        fused = compute_fused_assessment(fusion_model, farm_score, scan["n_patterns"], scan["severity"])
        with g_col:
            subtitle = (
                "Fused UI + Review Logistic Regression Score"
                if mode_key == "both"
                else "General fallback (combined UI + Review fusion)"
            )
            render_trust_gauge_svg(
                fused["trust_score"],
                fused["verdict_label"],
                fused["accent_color"],
                fused["badge_bg"],
                fused["badge_border"],
                subtitle,
            )
        with d_col:
            st.metric("Manipulation Risk", f"{fused['risk_prob'] * 100:.0f}%")
            render_risk_breakdown_bars(farm_score * 100.0, ui_risk * 100.0, show_reviews=True, show_ui=True)
            if fused["total_deducted"] == 0:
                st.success("No major manipulation signals detected in either UI layout or extracted reviews.")
            else:
                st.write(
                    f"**{fused['total_deducted']} points** deducted from 100: "
                    f"~**{fused['review_deduction_pts']} pts** from review signals and "
                    f"~**{fused['ui_deduction_pts']} pts** from UI dark patterns."
                )
    elif has_ui:
        ui_trust = int(np.clip(round(100.0 * (1.0 - ui_risk)), 0, 100))
        v_label, fg, bg, bdr = score_verdict_style(ui_trust)
        with g_col:
            render_trust_gauge_svg(ui_trust, v_label, fg, bg, bdr, "UI Dark-Pattern Modality Score")
        with d_col:
            st.metric("UI Manipulation Risk", f"{ui_risk * 100:.0f}%")
            render_risk_breakdown_bars(0.0, ui_risk * 100.0, show_reviews=False, show_ui=True)
            st.info("Upload a reviews screenshot or full-page screenshot for combined UI + Review fusion.")
    else:
        # Reviews only
        rev_trust = int(np.clip(round(100.0 * (1.0 - farm_score)), 0, 100))
        v_label, fg, bg, bdr = score_verdict_style(rev_trust)
        with g_col:
            render_trust_gauge_svg(rev_trust, v_label, fg, bg, bdr, "Customer Reviews Modality Score")
        with d_col:
            st.metric("Review Manipulation Risk", f"{farm_score * 100:.0f}%")
            render_risk_breakdown_bars(farm_score * 100.0, 0.0, show_reviews=True, show_ui=False)
            st.info("Upload a reviews screenshot or full-page screenshot for combined UI + Review fusion.")

    st.markdown("</div>", unsafe_allow_html=True)

    # Modality-specific detail cards
    if has_ui or mode_key == "fallback":
        _render_ui_section(cached["image_bgr"], scan, ui_risk * 100.0)
    if has_reviews or mode_key == "fallback":
        _render_review_section(scan["ocr_lines"], farm_score, rev_info, from_ocr=True)


def render_benchmark_and_batch_mode(weights_path, flag_thr, conf_thr):
    st.markdown(
        '<div class="glass-card"><div class="card-title">🧪 Benchmark Demo Presets & Batch CSV Mode</div>'
        '<div class="muted-text">Evaluate GraphSAGE test predictions from <code>FINAL_review_scores_test_only.csv</code> '
        'or batch CSV files paired with dataset/uploaded UI screenshots.</div></div>',
        unsafe_allow_html=True,
    )

    tab_presets, tab_csv = st.tabs(["Quick Demo Presets (YelpChi Slices)", "Advanced Batch CSV Mode"])

    with tab_presets:
        preset_name = st.selectbox("Select a benchmark preset", list(DEMO_PRESETS.keys()))
        preset = DEMO_PRESETS[preset_name]
        st.caption(preset["description"])

        if not os.path.isfile(TEST_REVIEW_SCORES_PATH):
            st.error(f"Missing `{TEST_REVIEW_SCORES_PATH}` in workspace.")
        elif not os.path.isfile(preset["image_path"]):
            st.error(f"Missing preset image `{preset['image_path']}`.")
        elif not os.path.isfile(FUSION_MODEL_PATH):
            st.error(f"Missing `{FUSION_MODEL_PATH}` in workspace.")
        else:
            test_df = load_csv_from_disk(
                TEST_REVIEW_SCORES_PATH, os.stat(TEST_REVIEW_SCORES_PATH).st_mtime_ns
            )
            probs = sample_preset_probs(
                test_df, n_high=preset["n_high"], n_low=preset["n_low"], seed=preset["seed"]
            )
            farm_score = float((probs >= flag_thr).mean())
            img_bgr = _load_image_from_path(preset["image_path"])
            scan = run_single_pass_inference(weights_path, img_bgr, conf=conf_thr)
            ui_risk = compute_ui_risk(scan["n_patterns"], scan["severity"])
            fusion_model = load_fusion_model(FUSION_MODEL_PATH, os.stat(FUSION_MODEL_PATH).st_mtime_ns)
            fused = compute_fused_assessment(fusion_model, farm_score, scan["n_patterns"], scan["severity"])

            st.markdown('<div class="glass-card"><div class="card-title">🎯 Preset Fused Trust Score</div>', unsafe_allow_html=True)
            gc, dc = st.columns([1.05, 1.45])
            with gc:
                render_trust_gauge_svg(
                    fused["trust_score"],
                    fused["verdict_label"],
                    fused["accent_color"],
                    fused["badge_bg"],
                    fused["badge_border"],
                    f"YelpChi slice ({len(probs)} reviews) + Module B UI",
                )
            with dc:
                st.metric("Manipulation Risk", f"{fused['risk_prob'] * 100:.0f}%")
                render_risk_breakdown_bars(farm_score * 100.0, ui_risk * 100.0, show_reviews=True, show_ui=True)
                st.write(
                    f"**{int((probs >= flag_thr).sum())}/{len(probs)}** sampled GraphSAGE reviews flagged "
                    f"(`>= {flag_thr:.2f}`); **{scan['n_patterns']}** UI pattern(s) detected (severity {scan['severity']})."
                )
            st.markdown("</div>", unsafe_allow_html=True)
            _render_ui_section(img_bgr, scan, ui_risk * 100.0)

    with tab_csv:
        csv_choice = st.radio(
            "Select CSV source",
            [
                f"Workspace {TEST_REVIEW_SCORES_PATH}",
                f"Workspace {DEMO_LISTING_REVIEWS_PATH}",
                "Upload custom CSV",
            ],
            horizontal=True,
        )
        uploaded_csv = None
        csv_path = None
        if csv_choice == "Upload custom CSV":
            uploaded_csv = st.file_uploader("Upload CSV (requires 'fake_prob')", type=["csv"], key="batch_csv_up")
        elif csv_choice.endswith(TEST_REVIEW_SCORES_PATH):
            csv_path = TEST_REVIEW_SCORES_PATH
        else:
            csv_path = DEMO_LISTING_REVIEWS_PATH

        batch_shot = st.file_uploader(
            "Optional: upload a screenshot to fuse with this CSV slice",
            type=["png", "jpg", "jpeg", "webp"],
            key="batch_shot_up",
        )

        active_source = uploaded_csv if uploaded_csv is not None else (csv_path if csv_path and os.path.isfile(csv_path) else None)
        if active_source is not None:
            try:
                probs, full_df, id_col, listing_ids = parse_review_csv(active_source)
            except ValueError as exc:
                st.error(str(exc))
            else:
                if id_col is not None and listing_ids:
                    chosen_id = st.selectbox(f"Filter by {id_col}", listing_ids, key="batch_id_select")
                    if uploaded_csv is not None:
                        uploaded_csv.seek(0)
                    probs, full_df, id_col, listing_ids = parse_review_csv(active_source, selected_listing_id=chosen_id)

                flagged_n = int((probs >= flag_thr).sum())
                farm_score_csv = float((probs >= flag_thr).mean())
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total CSV Rows", f"{len(full_df):,}")
                c2.metric("Evaluated Reviews", f"{len(probs):,}")
                c3.metric("Flagged Fake", f"{flagged_n:,}")
                c4.metric("Farm Score", f"{farm_score_csv * 100:.1f}%")

                st.dataframe(full_df.head(50), width="stretch")

                if batch_shot is not None and os.path.isfile(FUSION_MODEL_PATH):
                    img_bgr = _decode_image_bytes(batch_shot.getvalue())
                    scan = run_single_pass_inference(weights_path, img_bgr, conf=conf_thr)
                    ui_risk = compute_ui_risk(scan["n_patterns"], scan["severity"])
                    fusion_model = load_fusion_model(FUSION_MODEL_PATH, os.stat(FUSION_MODEL_PATH).st_mtime_ns)
                    fused = compute_fused_assessment(fusion_model, farm_score_csv, scan["n_patterns"], scan["severity"])

                    st.markdown('<div class="glass-card"><div class="card-title">🎯 Batch CSV + UI Fused Result</div>', unsafe_allow_html=True)
                    gc, dc = st.columns([1.05, 1.45])
                    with gc:
                        render_trust_gauge_svg(
                            fused["trust_score"],
                            fused["verdict_label"],
                            fused["accent_color"],
                            fused["badge_bg"],
                            fused["badge_border"],
                            "Batch CSV + Module B UI Fusion",
                        )
                    with dc:
                        st.metric("Manipulation Risk", f"{fused['risk_prob'] * 100:.0f}%")
                        render_risk_breakdown_bars(farm_score_csv * 100.0, ui_risk * 100.0, show_reviews=True, show_ui=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    _render_ui_section(img_bgr, scan, ui_risk * 100.0)


def main():
    st.set_page_config(
        page_title="TRUST_AUDITOR — Unified Product Trust & Deception Auditor",
        page_icon="🛡️",
        layout="wide",
    )
    inject_custom_css()

    # Hero header banner
    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-inner">
                <span class="hero-eyebrow">YOLOv8 + EasyOCR + GraphSAGE Fusion</span>
                <h1 class="hero-title">TRUST_AUDITOR — Unified Product Trust &amp; Deception Auditor</h1>
                <p class="hero-sub">
                    Drop a single e-commerce screenshot to automatically detect deceptive UI dark patterns,
                    OCR-extracted fake review signals, and overall product manipulation risk.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Navigation")
        nav_mode = st.radio(
            "Workspace Mode",
            [
                "Smart Screenshot Audit (Auto-Detect)",
                "Benchmark Demo Presets & Batch CSV Mode",
            ],
        )
        st.markdown("---")
        st.header("Model Settings")
        weights_path = st.text_input("YOLO weights path", DEFAULT_WEIGHTS_PATH).strip()
        conf_thr = st.slider("Detection confidence threshold", 0.15, 0.75, 0.45, 0.05)
        flag_thr = st.slider("CSV fake-review flag threshold", 0.10, 0.95, 0.50, 0.05)
        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:0.88rem; line-height:1.8;">
                <strong>Trust Score Scale</strong><br>
                <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#10B981; margin-right:6px;"></span>
                <strong>70–100:</strong> <span style="color:#10B981; font-weight:600;">Trustworthy</span><br>
                <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#F59E0B; margin-right:6px;"></span>
                <strong>45–69:</strong> <span style="color:#F59E0B; font-weight:600;">Moderate Risk</span><br>
                <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#EF4444; margin-right:6px;"></span>
                <strong>0–44:</strong> <span style="color:#EF4444; font-weight:600;">High Risk</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if nav_mode == "Smart Screenshot Audit (Auto-Detect)":
        render_smart_audit_mode(weights_path, conf_thr)
    else:
        render_benchmark_and_batch_mode(weights_path, flag_thr, conf_thr)


if __name__ == "__main__":
    main()