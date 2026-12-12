"""
Trust Manipulation Auditor — Streamlit App

Checks a product listing for BOTH coordinated fake reviews (Module A / real-time text heuristics)
and manipulative UI dark patterns (Module B hybrid YOLOv8 + EasyOCR), then fuses them via
fusion_model.joblib into a 0–100 Trust Score with a plain-English breakdown.

Run:
  streamlit run app.py
"""
from collections import Counter
from difflib import SequenceMatcher
import os
import re
import tempfile

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from module_b_darkui import detect

FUSION_MODEL_PATH = "fusion_model.joblib"
TEST_REVIEW_SCORES_PATH = "FINAL_review_scores_test_only.csv"
DEMO_LISTING_REVIEWS_PATH = "demo_listing_reviews.csv"
DEFAULT_WEIGHTS_PATH = "best.pt"

# Generic promotional hype phrases often seen in coordinated / templated fake reviews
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

DEMO_PRESETS = {
    "1. Trusted Storefront (Clean UI + Authentic Reviews)": {
        "image_path": os.path.join("dataset", "images", "val", "ui_val_000.png"),
        "description": "Clean e-commerce storefront banner paired with a low-risk slice of organic YelpChi test reviews.",
        "n_high": 0,
        "n_low": 25,
        "seed": 101,
    },
    "2. Guilt-Trip Opt-Out (Confirm Shaming + Mixed Reviews)": {
        "image_path": os.path.join("dataset", "images", "train", "ui_train_003.png"),
        "description": "Discount popup using confirm-shaming ('No thanks, I like full price') paired with a mixed review slice.",
        "n_high": 16,
        "n_low": 9,
        "seed": 202,
    },
    "3. Sneaky Checkout Add-On (Prechecked Extra + Coordinated Reviews)": {
        "image_path": os.path.join("dataset", "images", "train", "ui_train_020.png"),
        "description": "Checkout screen with pre-selected add-on / warranty upsell paired with a high-risk review slice.",
        "n_high": 20,
        "n_low": 5,
        "seed": 303,
    },
    "4. Flash-Sale Pressure Trap (Countdown + Scarcity + Review Farm)": {
        "image_path": os.path.join("dataset", "images", "val", "ui_val_002.png"),
        "description": "Product listing combining countdown timers ('Ends in 06:06:40') and scarcity ('Only 2 left in stock') with coordinated fake reviews.",
        "n_high": 23,
        "n_low": 2,
        "seed": 404,
    },
}


@st.cache_resource
def load_fusion_model(path, mtime_ns):
    return joblib.load(path)


@st.cache_data
def load_csv_from_disk(path, mtime_ns):
    return pd.read_csv(path)


def sample_preset_probs(test_df, n_high, n_low, seed):
    """Deterministically sample clean (<=0.15) and manipulative (>=0.70) fake_prob slices."""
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
    """Validate a review-scores CSV (file path or UploadedFile) and return (probs, full_df, id_col, listing_ids)."""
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


def _extract_star_and_text(line):
    m = STAR_PREFIX_RE.match(line)
    if m:
        return int(m.group(1)), line[m.end():].strip() or line
    m_inline = STAR_INLINE_RE.search(line)
    if m_inline:
        return int(m_inline.group(1)), line
    return None, line


def analyze_pasted_reviews(raw_text):
    """
    Compute a real-time review manipulation score (farm_score in [0.0, 1.0]) from raw reviews:
      1) duplicate / near-duplicate phrasing
      2) repetitive generic hype
      3) bursty / extreme length cues
      4) rating-sentiment mismatch
    Returns (farm_score, breakdown_dict).
    """
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Please paste at least one customer review (one per line).")

    n = len(lines)
    parsed = [_extract_star_and_text(ln) for ln in lines]
    texts = [txt for _, txt in parsed]
    norms = [re.sub(r"[^a-z0-9\s]", " ", t.lower()).strip() for t in texts]
    norms = [re.sub(r"\s+", " ", s) for s in norms]
    token_lists = [s.split() for s in norms]

    # 1. Duplicate / near-duplicate phrasing across reviews
    dup_flags = [False] * n
    trigram_counts = Counter()
    for toks in token_lists:
        if len(toks) >= 3:
            seen_local = {" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)}
            trigram_counts.update(seen_local)

    if n >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                if not norms[i] or not norms[j]:
                    continue
                if norms[i] == norms[j]:
                    dup_flags[i] = dup_flags[j] = True
                    continue
                set_i, set_j = set(token_lists[i]), set(token_lists[j])
                union = len(set_i | set_j)
                jaccard = (len(set_i & set_j) / union) if union else 0.0
                seq_sim = SequenceMatcher(None, norms[i], norms[j]).ratio()
                if max(jaccard, seq_sim) >= 0.62:
                    dup_flags[i] = dup_flags[j] = True

    repeated_trigrams = {tg for tg, cnt in trigram_counts.items() if cnt >= 2}
    trigram_hit_frac = (
        sum(
            1
            for toks in token_lists
            if len(toks) >= 3 and any(" ".join(toks[i : i + 3]) in repeated_trigrams for i in range(len(toks) - 2))
        )
        / n
        if n >= 2
        else 0.0
    )
    dup_score = float(np.clip(0.75 * (sum(dup_flags) / n) + 0.25 * trigram_hit_frac, 0.0, 1.0))

    # 2. Repetitive generic hype
    hype_hits = 0
    for raw_ln, norm_ln, toks in zip(texts, norms, token_lists):
        phrase_hit = any(p in norm_ln for p in HYPE_PHRASES)
        excl_burst = raw_ln.count("!") >= 2
        caps_burst = sum(1 for w in raw_ln.split() if len(w) >= 3 and w.isupper()) >= 2
        pos_cnt = sum(1 for w in toks if w in POSITIVE_WORDS)
        generic_short = len(toks) <= 8 and pos_cnt >= 2
        if phrase_hit or excl_burst or caps_burst or generic_short:
            hype_hits += 1
    hype_score = float(np.clip(hype_hits / n, 0.0, 1.0))

    # 3. Bursty / extreme length cues
    lengths = np.array([len(toks) for toks in token_lists], dtype=float)
    extreme_len_frac = float(np.mean((lengths <= 4) | (lengths >= 120)))
    uniform_burst = 0.0
    if n >= 3 and lengths.mean() > 0:
        cv = float(lengths.std() / lengths.mean())
        if cv < 0.18:
            uniform_burst = float(np.clip((0.18 - cv) / 0.18, 0.0, 1.0))
    length_burst_score = float(np.clip(0.70 * extreme_len_frac + 0.30 * uniform_burst, 0.0, 1.0))

    # 4. Rating-sentiment mismatch
    mismatch_hits = 0
    for (rating, _), norm_ln, toks in zip(parsed, norms, token_lists):
        pos_cnt = sum(1 for w in toks if w in POSITIVE_WORDS)
        neg_cnt = sum(1 for w in toks if w in NEGATIVE_WORDS)
        has_mismatch = False
        if rating is not None:
            if rating >= 4 and neg_cnt > pos_cnt:
                has_mismatch = True
            elif rating <= 2 and pos_cnt > neg_cnt:
                has_mismatch = True
        if not has_mismatch:
            # Check internal self-contradictory hype ("5 stars" / "best" alongside "broken" / "scam")
            claims_top = any(k in norm_ln for k in ("5 stars", "five stars", "10/10", "best"))
            claims_bottom = any(k in norm_ln for k in ("1 star", "one star", "0/10"))
            if (claims_top and neg_cnt >= 1) or (claims_bottom and pos_cnt >= 1):
                has_mismatch = True
        if has_mismatch:
            mismatch_hits += 1
    mismatch_score = float(np.clip(mismatch_hits / n, 0.0, 1.0))

    # Weighted aggregation calibrated so natural organic reviews stay <= 0.15 and spam/farm reviews score high
    raw_farm = 0.35 * dup_score + 0.30 * hype_score + 0.15 * length_burst_score + 0.20 * mismatch_score
    if sum(dup_flags) >= 2 and hype_score >= 0.5:
        raw_farm = max(raw_farm, 0.65)
    farm_score = float(np.clip(raw_farm, 0.0, 1.0))

    return farm_score, {
        "n_reviews": n,
        "duplicate_score": dup_score,
        "duplicate_count": int(sum(dup_flags)),
        "hype_score": hype_score,
        "hype_count": hype_hits,
        "length_burst_score": length_burst_score,
        "extreme_length_count": int(np.sum((lengths <= 4) | (lengths >= 120))),
        "mismatch_score": mismatch_score,
        "mismatch_count": mismatch_hits,
    }


def compute_trust_assessment(model, farm_score, n_pat, sev):
    """Compute trust_score, risk_prob, verdict badge metadata, and Shapley deduction attribution."""
    risk_prob = float(model.predict_proba(np.array([[farm_score, n_pat, sev]], dtype=float))[0, 1])
    trust_score = int(np.clip(round(100.0 * (1.0 - risk_prob)), 0, 100))

    if trust_score >= 75:
        verdict = ("Trusted", "#166534", "#dcfce7", "#86efac")
    elif trust_score >= 45:
        verdict = ("Moderate Caution", "#9a3412", "#fef3c7", "#fcd34d")
    else:
        verdict = ("High Manipulation Risk", "#991b1b", "#fee2e2", "#fca5a5")

    # 2-player Shapley attribution of manipulation risk between reviews (A) and UI dark patterns (B)
    r_none = float(model.predict_proba(np.array([[0.0, 0.0, 0.0]], dtype=float))[0, 1])
    r_rev = float(model.predict_proba(np.array([[farm_score, 0.0, 0.0]], dtype=float))[0, 1])
    r_ui = float(model.predict_proba(np.array([[0.0, float(n_pat), float(sev)]], dtype=float))[0, 1])

    rev_risk_contrib = max(0.0, 0.5 * ((r_rev - r_none) + (risk_prob - r_ui)))
    ui_risk_contrib = max(0.0, 0.5 * ((r_ui - r_none) + (risk_prob - r_rev)))

    total_deducted = max(0, 100 - trust_score)
    total_contrib = rev_risk_contrib + ui_risk_contrib
    if total_deducted == 0 or total_contrib <= 1e-9:
        rev_pts, ui_pts = 0, 0
    else:
        rev_pts = int(round(total_deducted * (rev_risk_contrib / total_contrib)))
        ui_pts = max(0, total_deducted - rev_pts)

    return {
        "trust_score": trust_score,
        "risk_prob": risk_prob,
        "verdict_label": verdict[0],
        "fg_color": verdict[1],
        "bg_color": verdict[2],
        "border_color": verdict[3],
        "total_deducted": total_deducted,
        "review_deduction_pts": rev_pts,
        "ui_deduction_pts": ui_pts,
    }


def _detect_from_image_source(weights_path, image_path=None, uploaded_image=None):
    if image_path is not None:
        return detect(weights_path, image_path)

    ext = os.path.splitext(uploaded_image.name)[1].lower()
    suffix = ext if ext in (".png", ".jpg", ".jpeg") else ".png"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(uploaded_image.getvalue())
            tmp_path = f.name
        return detect(weights_path, tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _render_verdict_and_breakdown(assessment, farm_score, review_context, n_pat, sev, dets):
    st.markdown(
        f"""
        <div style="
            background-color: {assessment['bg_color']};
            border: 1.5px solid {assessment['border_color']};
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 12px;
        ">
            <span style="
                color: {assessment['fg_color']};
                font-weight: 700;
                font-size: 1.1rem;
                letter-spacing: 0.01em;
            ">Verdict: {assessment['verdict_label']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2 = st.columns(2)
    m1.metric("Trust Score (0–100)", f"{assessment['trust_score']} / 100")
    m2.metric("Manipulation Risk", f"{assessment['risk_prob'] * 100:.0f}%")

    st.subheader("Why points were deducted")
    if assessment["total_deducted"] == 0:
        st.success(
            "No significant manipulation signals were found. Both the customer reviews and the page UI look clean."
        )
    else:
        st.write(
            f"**{assessment['total_deducted']} points** were deducted from a clean 100/100 baseline:"
        )
        st.write(
            f"- **Review Manipulation (~{assessment['review_deduction_pts']} pts deducted):** "
            f"{review_context}"
        )
        if n_pat > 0:
            st.write(
                f"- **UI Dark Patterns (~{assessment['ui_deduction_pts']} pts deducted):** "
                f"Detected **{n_pat}** manipulative UI element(s) with total severity **{sev}**."
            )
        else:
            st.write(
                f"- **UI Dark Patterns (~{assessment['ui_deduction_pts']} pts deducted):** "
                "No manipulative UI dark patterns detected in the screenshot."
            )

    st.markdown("**Detected UI Dark Patterns**")
    if dets:
        for d in dets:
            src = d.get("source", "yolo").upper()
            text_note = f" — `\"{d['text']}\"`" if d.get("text") else ""
            st.write(
                f"- **{d['pattern'].replace('_', ' ').title()}** [{src}] "
                f"({d['confidence']:.0%} confidence){text_note}"
            )
    else:
        st.write("None detected.")

    st.caption(
        "Risk and trust estimates come from the trained Module A + Module B fusion model and are intended as decision support, not a definitive verdict."
    )


def _run_and_render_audit(
    weights_path,
    farm_score,
    review_context,
    image_path=None,
    uploaded_image=None,
    extra_review_details=None,
):
    if not weights_path or not os.path.isfile(weights_path):
        st.error(
            f"Trained Module B YOLO weights not found at '{weights_path}'. "
            "Train Module B first (`python module_b_darkui.py train`) or point to a valid dark-pattern `.pt` file."
        )
        return

    try:
        n_pat, sev, dets, annotated = _detect_from_image_source(
            weights_path, image_path=image_path, uploaded_image=uploaded_image
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Module B detection failed: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error during Module B detection: {exc}")
        return

    if not os.path.isfile(FUSION_MODEL_PATH):
        st.error(
            f"Fusion model '{FUSION_MODEL_PATH}' not found. "
            "Run `python fusion.py --csv listings.csv` to generate it."
        )
        return

    try:
        mtime_ns = os.stat(FUSION_MODEL_PATH).st_mtime_ns
        fusion_model = load_fusion_model(FUSION_MODEL_PATH, mtime_ns)
        assessment = compute_trust_assessment(fusion_model, farm_score, n_pat, sev)
    except Exception as exc:
        st.error(f"Failed to run fusion model '{FUSION_MODEL_PATH}': {exc}")
        return

    left, right = st.columns([3, 2])
    left.image(annotated[:, :, ::-1], caption="Annotated screenshot (YOLOv8 + OCR)", width="stretch")
    with right:
        _render_verdict_and_breakdown(assessment, farm_score, review_context, n_pat, sev, dets)
        if extra_review_details:
            with st.expander("Review Signal Details", expanded=False):
                st.write(extra_review_details)


def main():
    st.set_page_config(page_title="Trust Manipulation Auditor", layout="wide")
    st.title("Trust Manipulation Auditor")
    st.caption(
        "Checks a product listing for coordinated fake reviews AND manipulative UI dark patterns, "
        "combining them into a 0–100 Trust Score."
    )

    with st.sidebar:
        st.header("Model Settings")
        weights = st.text_input("YOLO weights path", DEFAULT_WEIGHTS_PATH).strip()
        flag_thr = st.slider("Flag CSV review as fake above", 0.10, 0.95, 0.50, 0.05)
        st.markdown("---")
        st.markdown(
            "**Verdict Scale**\n"
            "- **75–100:** Trusted (Green)\n"
            "- **45–74:** Moderate Caution (Yellow/Orange)\n"
            "- **0–44:** High Manipulation Risk (Red)"
        )

    mode = st.radio(
        "Choose input mode",
        [
            "Quick Demo Presets (Default)",
            "Check Any Product (Screenshot + Paste Reviews)",
        ],
        horizontal=True,
    )

    if mode == "Quick Demo Presets (Default)":
        preset_name = st.selectbox("Select a sample product listing", list(DEMO_PRESETS.keys()))
        preset = DEMO_PRESETS[preset_name]
        st.info(preset["description"])

        if not os.path.isfile(TEST_REVIEW_SCORES_PATH):
            st.error(f"Missing reference test scores file: '{TEST_REVIEW_SCORES_PATH}'.")
        elif not os.path.isfile(preset["image_path"]):
            st.error(f"Missing preset screenshot: '{preset['image_path']}'.")
        else:
            test_df = load_csv_from_disk(
                TEST_REVIEW_SCORES_PATH, os.stat(TEST_REVIEW_SCORES_PATH).st_mtime_ns
            )
            probs = sample_preset_probs(
                test_df, n_high=preset["n_high"], n_low=preset["n_low"], seed=preset["seed"]
            )
            farm_score = float((probs >= flag_thr).mean())
            flagged_n = int((probs >= flag_thr).sum())
            review_ctx = (
                f"**{farm_score * 100:.0f}%** ({flagged_n}/{len(probs)}) of sampled YelpChi test reviews "
                f"exceed the {flag_thr:.2f} fake-probability threshold."
            )
            _run_and_render_audit(
                weights,
                farm_score=farm_score,
                review_context=review_ctx,
                image_path=preset["image_path"],
            )

    else:
        col1, col2 = st.columns(2)
        shot = col1.file_uploader("Upload product page screenshot", type=["png", "jpg", "jpeg"])
        raw_reviews = col2.text_area(
            "Paste customer reviews (one per line)",
            height=220,
            placeholder=(
                "5★ Battery lasts around 8 hours and build quality feels sturdy for the price.\n"
                "3/5 Delivery was delayed by a day, works fine once set up.\n"
                "Best product ever!! Must buy!! 100% recommend!!\n"
                "5 stars - Broken on arrival, total waste of money and worst quality."
            ),
        )
        run_custom = st.button("Audit This Product", type="primary")
        if run_custom:
            if shot is None:
                st.warning("Please upload a product page screenshot first.")
            else:
                try:
                    farm_score, rev_info = analyze_pasted_reviews(raw_reviews)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    review_ctx = (
                        f"Real-time review risk score is **{farm_score * 100:.0f}%** across "
                        f"**{rev_info['n_reviews']}** pasted review(s) "
                        f"(duplicates: {rev_info['duplicate_count']}, "
                        f"generic hype: {rev_info['hype_count']}, "
                        f"bursty/extreme length: {rev_info['extreme_length_count']}, "
                        f"rating-sentiment mismatch: {rev_info['mismatch_count']})."
                    )
                    details = (
                        f"Duplicate/near-duplicate phrasing: {rev_info['duplicate_score']:.2f} | "
                        f"Generic hype: {rev_info['hype_score']:.2f} | "
                        f"Length burstiness: {rev_info['length_burst_score']:.2f} | "
                        f"Rating-sentiment mismatch: {rev_info['mismatch_score']:.2f}"
                    )
                    _run_and_render_audit(
                        weights,
                        farm_score=farm_score,
                        review_context=review_ctx,
                        uploaded_image=shot,
                        extra_review_details=details,
                    )

    # Mode 3 — Examiner / Batch CSV Evaluation (collapsed by default)
    with st.expander("Advanced / Examiner Evaluation (Module A GraphSAGE CSV)", expanded=False):
        st.caption(
            "Inspect the 18,382-row YelpChi GraphSAGE test predictions (`FINAL_review_scores_test_only.csv`) "
            "or evaluate custom review CSVs (`demo_listing_reviews.csv`) with an optional `listing_id` filter."
        )
        csv_choice = st.radio(
            "CSV source",
            [
                "Upload custom CSV",
                f"Load workspace {TEST_REVIEW_SCORES_PATH}",
                f"Load workspace {DEMO_LISTING_REVIEWS_PATH}",
            ],
            horizontal=True,
            key="examiner_csv_source",
        )

        uploaded_csv = None
        csv_path = None
        if csv_choice == "Upload custom CSV":
            uploaded_csv = st.file_uploader("Upload review scores CSV (requires 'fake_prob')", type=["csv"], key="examiner_csv_upload")
        elif csv_choice.endswith(TEST_REVIEW_SCORES_PATH):
            csv_path = TEST_REVIEW_SCORES_PATH
        else:
            csv_path = DEMO_LISTING_REVIEWS_PATH

        examiner_shot = st.file_uploader(
            "Optional: upload a screenshot to run full Module A + B fusion on this CSV",
            type=["png", "jpg", "jpeg"],
            key="examiner_shot_upload",
        )

        active_source = uploaded_csv if uploaded_csv is not None else (csv_path if csv_path and os.path.isfile(csv_path) else None)
        if csv_path and not os.path.isfile(csv_path):
            st.warning(f"Workspace file '{csv_path}' not found.")
        elif active_source is not None:
            try:
                probs_init, full_df, id_col, listing_ids = parse_review_csv(active_source)
            except ValueError as exc:
                st.error(str(exc))
            else:
                selected_id = None
                probs = probs_init
                if id_col is not None and listing_ids:
                    selected_id = st.selectbox(f"Filter by {id_col}", listing_ids, key="examiner_listing_id")
                    if uploaded_csv is not None:
                        uploaded_csv.seek(0)
                    probs, full_df, id_col, listing_ids = parse_review_csv(active_source, selected_listing_id=selected_id)

                flagged_count = int((probs >= flag_thr).sum())
                farm_score_csv = float((probs >= flag_thr).mean())

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total CSV Rows", f"{len(full_df):,}")
                c2.metric("Evaluated Reviews", f"{len(probs):,}")
                c3.metric("Flagged Fake", f"{flagged_count:,}")
                c4.metric("Farm Score", f"{farm_score_csv * 100:.1f}%")

                st.dataframe(full_df.head(50), width="stretch")

                if examiner_shot is not None:
                    scope_label = f" for `{id_col}={selected_id}`" if selected_id is not None else ""
                    review_ctx = (
                        f"**{farm_score_csv * 100:.1f}%** ({flagged_count:,}/{len(probs):,}) of CSV reviews"
                        f"{scope_label} exceed the {flag_thr:.2f} fake-probability threshold."
                    )
                    _run_and_render_audit(
                        weights,
                        farm_score=farm_score_csv,
                        review_context=review_ctx,
                        uploaded_image=examiner_shot,
                    )
                else:
                    st.info("Upload a screenshot above to run full Module A + Module B fusion on this CSV slice.")


if __name__ == "__main__":
    main()
