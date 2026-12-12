# Trust Manipulation Auditor 🛡️

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://trustauditor-4mkpl2wiucxgw56vt5lctr.streamlit.app)

Most shoppers only look at star ratings before hitting "buy." The **Trust Manipulation Auditor** looks a little closer. It's a Streamlit web app that checks e-commerce listings for two common tricks—fake reviews and sneaky UI dark patterns—and rolls everything into a straightforward **0–100 Trust Score**.

👉 **Try the live app:** [trustauditor-4mkpl2wiucxgw56vt5lctr.streamlit.app](https://trustauditor-4mkpl2wiucxgw56vt5lctr.streamlit.app)

---

## What It Does
* **Catches Fake Reviews (Module A):** Uses a **GraphSAGE** model (built with PyTorch Geometric) trained on YelpChi review-graph features to spot suspicious review patterns (0.9018 test ROC-AUC). It also tells you *why* a listing was flagged instead of just spitting out a number.
* **Spots Dark Patterns in Screenshots (Module B):** Uses a fine-tuned **YOLOv8** model paired with **EasyOCR** to flag deceptive UI elements—like fake countdowns or high-pressure urgency banners—right on product screenshots.
* **Combines Everything into One Score:** A **Logistic Regression** fusion layer weighs both signals to output a single 0–100 score, grouped into clear risk buckets:
  * 🟢 **70–100:** Low Risk
  * 🟡 **45–69:** Moderate Risk
  * 🔴 **0–44:** High Risk

---
Tech Stack

Frontend / Deployment: Streamlit & Streamlit Community Cloud

Graph ML: PyTorch / GraphSAGE (module_a_graphsage.pt)

Computer Vision & OCR: YOLOv8 (ultralytics), OpenCV (opencv-python-headless), EasyOCR

Score Fusion: Scikit-learn (LogisticRegression, joblib)

📄 License

This project is open for educational and research purposes.

## How It's Built
```text
Product Reviews (CSV / Demo) ──► GraphSAGE (module_a_graphsage.pt) ──┐
                                                                      ├──► Logistic Regression Fusion ──► 0–100 Trust Score
Product Screenshot ──► YOLOv8 (best.pt) + EasyOCR ───────────────────┘
