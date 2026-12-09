# MedVision AI

An educational chest X-ray classification and explainability workspace. React and FastAPI connect to a locally trained MobileNetV2 model, SQLite prediction history, Grad-CAM, and held-out evaluation. **Research and education only: not a medical device, diagnostic system, or replacement for a radiologist.** Confidence is not medical certainty.

> **Current status:** No dataset, trained model or evaluation metrics are bundled. The dashboard works without them and reports the model as unavailable. Train and evaluate before expecting predictions. No results or metrics are fabricated. This project has not been clinically validated.

## Architecture

```text
Browser (React / Vite) ── /api ──> FastAPI ──> TensorFlow MobileNetV2 + Grad-CAM
                                         ├──> SQLite history
                                         └──> private local image directory
Kaggle training images ──> stratified split ──> training ──> artifacts/*.keras
Kaggle test images ────────────────────────────> evaluate ──> metrics.json
```

## Requirements

Python 3.10–3.12 recommended, Node.js 20.19+ or 22+, 8 GB RAM (more for training). CPU works; training may take hours. First MobileNetV2 training downloads ImageNet weights. TensorFlow installation support varies by OS/Python; see TensorFlow's official installation instructions. Windows: activate the venv with `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd frontend && npm install && cd ..
```

Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kaggle (Paul Mooney; original images from Kermany et al.). Follow its terms and attribution. Point `--data` at the directory containing `train/` and `test/`, each with `NORMAL/` and `PNEUMONIA/` subdirectories. The dataset's tiny provided `val` directory is intentionally not used: instead a reproducible stratified image-level validation split is made from `train`, while `test` is untouched until evaluation. Image-level splitting does not guarantee patient-level independence; inspect metadata and duplicate images before interpreting results.

```bash
# From project root. On a CPU, lower batch size if memory is limited.
python -m ml.train_cnn --data /path/to/chest_xray --epochs 15 --batch 16
python -m ml.train_mobilenet --data /path/to/chest_xray --epochs 15 --batch 16
python -m ml.evaluate --data /path/to/chest_xray --batch 16
# Restart the backend after training to load the new checkpoint.
```

Training uses MobileNetV2 preprocessing for both models, stratification, train-only augmentation and balanced class weights. The original test set is used only by evaluation. Outputs are `artifacts/cnn.keras`, `artifacts/mobilenet.keras`, training histories and `artifacts/metrics.json`. The app loads MobileNetV2 **once at startup**. Metrics are calculated from actual model outputs at a 0.5 threshold; accuracy, precision, recall, specificity, F1 and AUC are reported with the confusion matrix and classification report. Test set reuse for model selection risks overfitting; use a separate prospective external cohort for meaningful generalization studies.

## Run

In two terminals from the project root:

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
cd frontend && npm run dev
```

Open the Vite URL, usually http://localhost:5173. API docs: http://localhost:8000/docs. Environment variables: `MEDVISION_ARTIFACTS` and `MEDVISION_STORAGE` (absolute paths recommended). The server saves uploaded images as PNG under `data/`, uses random IDs and doesn't mount the directory as a public static folder. Delete history records to remove their associated images.

**Security boundary:** this is a single-user local research demo, not a production deployment. API endpoints, including image and PDF endpoints, have **no authentication or authorization**. Anyone who can reach the server and obtain or enumerate an ID can access data; image IDs are not access control. Do not expose it to an untrusted network or upload patient information. Production requires authentication, authorization, TLS, auditing, secure retention/deletion, rate limiting, threat modeling and appropriate privacy/regulatory review.

## API

- `GET /api/health`, `GET /api/model-info`, `GET /api/metrics`
- `POST /api/predict` — multipart `file`, JPEG/PNG, ≤10 MB; 503 if no model
- `POST /api/gradcam` — JSON `{ "prediction_id": "..." }`, returns PNG
- `GET /api/history`, `GET /api/history/{id}`, `DELETE /api/history/{id}`
- `GET /api/history/{id}/image`, `GET /api/history/{id}/report` (PDF)

Grad-CAM uses gradients from the predicted class through the final MobileNetV2 convolutional activation. Relative intensity is not a disease boundary, proof of pathology, or reliable clinical localization.

## Testing

```bash
pip install pytest httpx
pytest -q
cd frontend && npm run build
```

TensorFlow-dependent tests skip when TensorFlow is not installed. Dataset, checkpoint and real inference must be tested locally after training; no mock predictions are shipped. The included screenshot-free live UI is available by running the app.

## Limitations and future work

The dataset contains pediatric chest images from a single source and is not representative of all ages, diseases, hospitals, scanners, or settings; labels, patient overlap, artifacts and confounding can bias performance. Binary labels omit many clinically relevant findings. No external or prospective validation, calibration, fairness analysis or clinical trial is provided. High accuracy alone does not establish usefulness. Add patient-level splitting when metadata permits, external validation, subgroup analyses, calibrated uncertainty, data governance, authentication, accessibility review and prospective studies before considering real-world deployment.

### Single-port preview

To serve the built frontend and API together on port 8000, run `cd frontend && npm install && npm run build`, return to the project root, then start `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`. Open http://localhost:8000/. Rebuild the frontend after UI changes and restart the backend if the build was created after it started. API routes and documentation remain available as described above.
