# Kaithi-Drishyam

Kaithi-Drishyam is an OCR system for digitizing historical Kaithi-script land records and converting scanned document images into modern Hindi text.

## Current Status

This repository contains the complete end-to-end implementation for:

- **Document Preprocessing**: Deskewing (OpenCV Hough Lines), adaptive binarization, border cropping, and dual-mode denoising (Bhashini Udyat API or local Non-local Means fallback).
- **Text Line Segmentation**: Projection-profile detection with multi-column layout support and reading order preservation.
- **CRNN Recognition Engine**: PyTorch CRNN (Custom OCR CNN backbone + 2-layer Bidirectional LSTM + CTC loss/decoder).
- **Synthetic Data Generator**: Authentic Google Noto Sans Kaithi TTF rendering with Albumentations aging effects (ink-bleed, fading, smudges, folds).
- **Transliteration Engine**: 1-to-1 Unicode character mapping from Kaithi (`U+11080`-`U+110CF`) to Devanagari with historical ligature handling (100% offline).
- **Legal Revenue Glossary**: Curated land records dictionary (*Mauza*, *Khesra*, *Zamin*, *Jamabandi*, *Khata*, etc.) with legal meaning preservation.
- **Contextual Correction & Modernization**: Cursive confusion analysis, n-gram probability correction, and proper noun/plot ID preservation.
- **FastAPI REST API Server**: Image/PDF upload, format validation, multilingual OCR mode routing, and structured JSON results (`/process`, `/health`).
- **Streamlit Web Portal**: Interactive UI with split-screen image/text view, editable output, and Word (.docx) / PDF export.
- **End-to-End Pipeline**: Unified `DocumentPipeline` connecting all phases seamlessly.

## Quick Start

### 1. Run the Web Interface (Streamlit)
```bash
streamlit run src/kaithi_drishyam/web/app.py
```

### 2. Start the REST API Server
```bash
kaithi-drishyam server --port 8000
# Or directly:
uvicorn kaithi_drishyam.api.main:app --port 8000
```

### 3. CLI Document Processing
```bash
kaithi-drishyam process path/to/document.pdf --language-mode auto --format json -o output.json
```

## Tests

Run the full unit and property test suite with:

```bash
pytest -q
```

## Project Layout

```text
src/kaithi_drishyam/     Python package source
tests/                   Unit and property tests
data/                    Dataset placeholders
models/                  Model checkpoint/pretrained placeholders
requirements.md          Product requirements
design.md                System design
tasks.md                 Implementation task plan
```

## Configuration

Copy `.env.example` and provide the required credentials locally. Do not commit real credentials.

For multilingual English/Hindi OCR, install Tesseract OCR on the host and include the required
language packs (`eng`, `hin`). PDF input uses PyMuPDF from the Python dependencies.
