"""Streamlit Web Interface for Kaithi-Drishyam with Pipeline Visualization & Alphabet AI."""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path

# Ensure src directory is on sys.path
_file_dir = Path(__file__).resolve().parent
_src_dir = _file_dir.parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch.utils.data import DataLoader

from kaithi_drishyam.database.models import LandRecord
from kaithi_drishyam.database.repository import LandRecordRepository
from kaithi_drishyam.database.seeder import seed_records_from_csv
from kaithi_drishyam.database.session import get_database_url, get_db_context, init_db
from kaithi_drishyam.document_io import DocumentLoadError, decode_uploaded_document
from kaithi_drishyam.extraction.extractor import LandRecordExtractor
from kaithi_drishyam.pipeline import DocumentPipeline
from kaithi_drishyam.recognition.alphabet_dataset import KAITHI_ALPHABET_MAP, KaithiAlphabetGenerator
from kaithi_drishyam.recognition.trainer import CRNNTrainer, OCRDataset, collate_fn
from kaithi_drishyam.web.exporter import DocumentExporter


def main():
    st.set_page_config(
        page_title="Kaithi-Drishyam | Land Digitization & Alphabet AI",
        page_icon="📜",
        layout="wide",
    )

    init_db()

    st.title("📜 Kaithi-Drishyam (कैथी दृश्यम)")
    st.caption("AI-Powered Kaithi Script Character Recognition, Step-by-Step Vision Pipeline & Land Digitization")

    # Initialize session state for persistent interactive workflow
    if "current_extraction" not in st.session_state:
        st.session_state.current_extraction = None
    if "raw_transliterated_text" not in st.session_state:
        st.session_state.raw_transliterated_text = ""
    if "loaded_doc_image" not in st.session_state:
        st.session_state.loaded_doc_image = None
    if "verification_completed" not in st.session_state:
        st.session_state.verification_completed = False
    if "pipeline_doc_result" not in st.session_state:
        st.session_state.pipeline_doc_result = None

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🚀 Digitize & Ingest",
        "🔤 Alphabet & Character Inspector",
        "🗄️ Database Explorer",
        "✍️ Human Verification Queue",
        "⚙️ Database & Seeder",
    ])

    # ==========================================
    # TAB 1: Digitize & Ingest Document
    # ==========================================
    with tab1:
        st.subheader("📄 Kaithi Document OCR, Live Translation & Target Feature Verification")

        with st.sidebar:
            st.header("⚙️ OCR & Processing Options")
            language_mode = st.selectbox(
                "OCR Mode",
                options=["auto", "kaithi", "multilingual"],
                index=0,
                help="Use multilingual for English/Hindi; kaithi for historical Kaithi script.",
            )
            apply_deskew = st.checkbox("Deskew Document", value=True)
            apply_denoise = st.checkbox("Noise Reduction (OpenCV)", value=True)
            apply_modernize = st.checkbox("Legal Term Modernization", value=True)
            st.markdown("---")
            db_url_display = get_database_url()
            if "sqlite" in db_url_display:
                st.info(f"💾 **Active DB:** SQLite Local ({Path(db_url_display.split('///')[-1]).name})")
            else:
                st.info("🐬 **Active DB:** MySQL Production Database")

        col_input1, col_input2 = st.columns(2)

        with col_input1:
            uploaded_file = st.file_uploader(
                "1. Upload scanned Kaithi record (PDF, JPEG, PNG, TIFF):",
                type=["pdf", "jpg", "jpeg", "png", "tif", "tiff"],
                key="doc_uploader",
            )
            if uploaded_file is not None:
                try:
                    loaded = decode_uploaded_document(uploaded_file.name, uploaded_file.read())
                    st.session_state.loaded_doc_image = loaded.pages[0]
                    st.image(cv2.cvtColor(st.session_state.loaded_doc_image, cv2.COLOR_BGR2RGB), caption="Uploaded Document Preview", use_container_width=True)
                except DocumentLoadError as exc:
                    st.error(str(exc))

        with col_input2:
            manual_text_input = st.text_area(
                "2. Or enter Kaithi / Ground Truth / Transliterated text directly:",
                placeholder="Owner: Priya Mishra | Parent: Rekha Sahu | Khata: 70854 | Khasra/Gata: 9273 | Plot: P-326989 | Area: 3.77 hectare | Village: Atawa Nagar | Tehsil: West | District: Bhagalpur | State: Bihar | Land Category: Government",
                height=160,
            )

        if st.button("🚀 Scan & Read Kaithi Script", type="primary"):
            st.session_state.verification_completed = False
            st.session_state.pipeline_doc_result = None
            final_text = manual_text_input.strip()
            ocr_confidence = 0.88

            if uploaded_file is not None and not final_text:
                with st.spinner("Processing Kaithi Document through CRNN & Transliteration Pipeline..."):
                    pipeline = DocumentPipeline(use_gpu=False, use_bhashini_denoiser=False)
                    res = pipeline.process(
                        image=loaded,
                        apply_deskew=apply_deskew,
                        apply_denoising=apply_denoise,
                        apply_modernization=apply_modernize,
                        language_mode=language_mode,
                    )
                    st.session_state.pipeline_doc_result = res
                    final_text = res.final_text or res.transliteration_result.devanagari_text
                    ocr_confidence = res.accuracy_metrics.get("mean_confidence", 0.85)

            if not final_text:
                st.warning("Please upload a document image or enter text to proceed.")
            else:
                st.session_state.raw_transliterated_text = final_text
                extractor = LandRecordExtractor()
                with get_db_context() as session:
                    ext_result = extractor.extract_from_text(
                        text=final_text,
                        ocr_confidence=ocr_confidence,
                        session=session,
                    )
                st.session_state.current_extraction = ext_result

        # ==========================================
        # On-Screen Display of Transliteration & Features
        # ==========================================
        if st.session_state.current_extraction is not None:
            ext_res = st.session_state.current_extraction
            rec = ext_res.record
            dup = ext_res.duplicate_check
            features = getattr(ext_res, "critical_features_found", None) or {
                "khata_number": bool(getattr(rec, "khata_number", None)),
                "khasra_gata_number": bool(getattr(rec, "khasra_gata_number", None)),
                "owner_name": bool(getattr(rec, "owner_name", None)),
                "village": bool(getattr(rec, "village", None)),
                "area_value": bool(getattr(rec, "area_value", None) is not None),
            }
            missing_feats = getattr(ext_res, "missing_critical_features", None) or [
                k for k, v in [
                    ("Khata Number", bool(getattr(rec, "khata_number", None))),
                    ("Khasra / Plot Number", bool(getattr(rec, "khasra_gata_number", None))),
                    ("Owner Name", bool(getattr(rec, "owner_name", None))),
                    ("Village", bool(getattr(rec, "village", None))),
                ] if not v
            ]

            st.markdown("---")
            st.markdown("### 🔤 Step 1: Live Kaithi-to-Hindi Transliteration On Screen")

            col_view1, col_view2 = st.columns([1, 1])
            with col_view1:
                st.markdown("#### 📷 Scanned Document Image")
                if st.session_state.loaded_doc_image is not None:
                    st.image(cv2.cvtColor(st.session_state.loaded_doc_image, cv2.COLOR_BGR2RGB), use_container_width=True)
                else:
                    st.info("Direct Text Ingestion Mode")

            with col_view2:
                st.markdown("#### 📝 Modern Hindi (Devanagari) Translation")
                st.text_area(
                    "Extracted & Modernized Text:",
                    value=st.session_state.raw_transliterated_text,
                    height=240,
                    disabled=True,
                )

            # ==========================================
            # Visual Step-by-Step Vision Breakdown
            # ==========================================
            if st.session_state.pipeline_doc_result is not None:
                p_res = st.session_state.pipeline_doc_result
                with st.expander("🔬 How the Model Reads Kaithi: Step-by-Step Vision & Segmentation Breakdown", expanded=True):
                    st.markdown("#### 1. Image Preprocessing & Line Segmentation (OpenCV)")
                    pv_col1, pv_col2 = st.columns(2)
                    with pv_col1:
                        st.markdown("**Binarized & Denoised Image:**")
                        proc_img = getattr(p_res, "processed_image", None)
                        if proc_img is not None and getattr(proc_img, "image", None) is not None:
                            st.image(proc_img.image, caption=f"Deskew Angle: {proc_img.deskew_angle:.1f}° | Noise: {proc_img.noise_level:.2f}", use_container_width=True)
                        elif st.session_state.loaded_doc_image is not None:
                            gray = cv2.cvtColor(st.session_state.loaded_doc_image, cv2.COLOR_BGR2GRAY)
                            st.image(gray, caption="Grayscale Enhanced Scan", use_container_width=True)

                    with pv_col2:
                        st.markdown("**Segmented Line Bounding Boxes:**")
                        # Draw bounding boxes on image
                        annotated_img = cv2.cvtColor(st.session_state.loaded_doc_image.copy(), cv2.COLOR_BGR2RGB)
                        for line in p_res.processed_lines:
                            bx, by, bw, bh = line.bounding_box
                            cv2.rectangle(annotated_img, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                            cv2.putText(annotated_img, f"Line {line.reading_order}", (bx, max(15, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                        st.image(annotated_img, caption=f"Detected {len(p_res.processed_lines)} text lines in reading order", use_container_width=True)

                    st.markdown("#### 2. Line-by-Line Character Sequence Transcription")
                    for i, (line, rec_item) in enumerate(zip(p_res.processed_lines, p_res.recognition_results)):
                        l_col1, l_col2, l_col3 = st.columns([1, 2, 2])
                        with l_col1:
                            if line.cropped_image is not None and getattr(line.cropped_image, "size", 0) > 0:
                                st.image(line.cropped_image, caption=f"Line {line.reading_order} Crop", width=160)
                            elif st.session_state.loaded_doc_image is not None:
                                st.image(st.session_state.loaded_doc_image, caption=f"Page Scan", width=160)
                        with l_col2:
                            st.markdown(f"**Kaithi Script Read:** `{rec_item.kaithi_text}`")
                            st.caption(f"OCR Confidence: `{line.confidence_score * 100:.1f}%`")
                        with l_col3:
                            from kaithi_drishyam.transliteration.mapper import KaithiDevanagariMapper
                            mapper = KaithiDevanagariMapper()
                            dev_line = mapper.kaithi_to_devanagari(rec_item.kaithi_text)
                            st.markdown(f"**Hindi Transliteration:** `{dev_line}`")
                        st.markdown("---")



            # ==========================================
            # Feature Detection Summary Cards
            # ==========================================
            st.markdown("### 🎯 Step 2: Target Kaithi Feature Detection Status")
            fc1, fc2, fc3, fc4 = st.columns(4)

            with fc1:
                if features.get("khata_number"):
                    st.success(f"✅ **Khata No. (खाता)**: `{rec.khata_number}`")
                else:
                    st.error("❌ **Khata No. (खाता)**: Missing / Unreadable")

            with fc2:
                if features.get("khasra_gata_number"):
                    st.success(f"✅ **Khasra No. (खेसरा/गाटा)**: `{rec.khasra_gata_number}`")
                else:
                    st.error("❌ **Khasra No. (खेसरा/गाटा)**: Missing / Unreadable")

            with fc3:
                if features.get("owner_name"):
                    st.info(f"👤 **Owner (रैयत)**: `{rec.owner_name}`")
                else:
                    st.warning("👤 **Owner (रैयत)**: Not Found")

            with fc4:
                if features.get("village"):
                    st.info(f"📍 **Village (मौजा)**: `{rec.village}`")
                else:
                    st.warning("📍 **Village (मौजा)**: Not Found")

            # ==========================================
            # Decision Branch: Human Verification vs Normal Flow
            # ==========================================
            needs_human = (not features.get("khata_number") or not features.get("khasra_gata_number")) and not st.session_state.verification_completed

            if needs_human:
                st.markdown("---")
                st.error("⚠️ **CRITICAL FEATURES MISSING — ON-SCREEN HUMAN VERIFICATION REQUIRED**")
                st.markdown(
                    f"The system could not detect **{', '.join(missing_feats)}** from the cursive script.\n\n"
                    "Please inspect the transliteration above, enter the missing values in the form below, and click **'Verify & Proceed to Normal Flow'**."
                )

                with st.form("on_screen_human_verification_form"):
                    st.markdown("#### ✍️ Enter / Correct Target Features")
                    vf_col1, vf_col2, vf_col3 = st.columns(3)
                    with vf_col1:
                        v_khata = st.text_input("📌 Khata Number (खाता सं०) *", value=rec.khata_number or "", placeholder="e.g. 70854")
                        v_khasra = st.text_input("📌 Khasra / Gata Number (खेसरा / गाटा) *", value=rec.khasra_gata_number or "", placeholder="e.g. 9273")
                    with vf_col2:
                        v_owner = st.text_input("👤 Owner Name (रैयत का नाम)", value=rec.owner_name or "", placeholder="e.g. Priya Mishra")
                        v_parent = st.text_input("वल्दियत / पिता का नाम", value=rec.parent_name or "", placeholder="e.g. Rekha Sahu")
                    with vf_col3:
                        v_village = st.text_input("📍 Village / Mauza (मौजा)", value=rec.village or "", placeholder="e.g. Atawa Nagar")
                        v_district = st.text_input("District (जिला)", value=rec.district or "Bhagalpur")
                        v_area = st.number_input("Area Value (रकबा)", value=float(rec.area_value or 0.0))

                    if st.form_submit_button("✅ Verify & Proceed to Normal Flow", type="primary"):
                        if not v_khata.strip() or not v_khasra.strip():
                            st.error("Please provide both Khata Number and Khasra Number before proceeding.")
                        else:
                            rec.khata_number = v_khata.strip()
                            rec.khasra_gata_number = v_khasra.strip()
                            rec.owner_name = v_owner.strip() or rec.owner_name
                            rec.parent_name = v_parent.strip() or rec.parent_name
                            rec.village = v_village.strip() or rec.village
                            rec.district = v_district.strip() or rec.district
                            rec.area_value = v_area
                            rec.validation_status = "Verified"
                            rec.extraction_confidence = 1.0
                            ext_res.critical_features_found["khata_number"] = True
                            ext_res.critical_features_found["khasra_gata_number"] = True
                            ext_res.missing_critical_features = []
                            ext_res.needs_human_review = False

                            with get_db_context() as session:
                                repo = LandRecordRepository(session)
                                is_dup, conf_type, existing_rec, msg = repo.check_duplicate_or_conflict({
                                    "record_id": rec.record_id,
                                    "document_id": rec.document_id,
                                    "state": rec.state,
                                    "district": rec.district,
                                    "tehsil": rec.tehsil,
                                    "village": rec.village,
                                    "khata_number": rec.khata_number,
                                    "khasra_gata_number": rec.khasra_gata_number,
                                    "owner_name": rec.owner_name,
                                    "area_value": rec.area_value,
                                })
                                ext_res.duplicate_check.is_duplicate = is_dup
                                ext_res.duplicate_check.conflict_type = conf_type
                                ext_res.duplicate_check.message = msg
                                ext_res.duplicate_check.existing_record = existing_rec.to_dict() if existing_rec else None

                            st.session_state.verification_completed = True
                            st.success("🎉 Human verification accepted! Returning to normal flow...")
                            st.rerun()

            else:
                # ==========================================
                # NORMAL FLOW: Verification & Duplicate Check
                # ==========================================
                st.markdown("---")
                st.markdown("### 🚦 Step 3: Normal Processing Flow & Database Duplicate Check")

                if dup.is_duplicate:
                    st.warning(
                        f"⚠️ **DATA ALREADY EXISTED IN DATABASE!**\n\n"
                        f"{dup.message}\n\n"
                        f"**Existing Owner:** `{dup.existing_record.get('owner_name')}` | "
                        f"**Khata:** `{dup.existing_record.get('khata_number')}` | "
                        f"**Khasra:** `{dup.existing_record.get('khasra_gata_number')}` | "
                        f"**Record ID:** `{dup.existing_record.get('record_id')}`"
                    )
                elif dup.conflict_type != "None":
                    st.error(
                        f"❌ **DATABASE CONFLICT DETECTED ({dup.conflict_type})!**\n\n"
                        f"{dup.message}"
                    )
                else:
                    st.success("✅ **Normal Flow Active**: Record is complete, unique, and verified. Ready for database commit.")

                # Structured Table Display
                st.markdown("#### 📋 24-Column Digitized Land Record")
                df_rec = pd.DataFrame([rec.model_dump()])
                st.dataframe(df_rec, use_container_width=True)

                col_btn1, col_btn2 = st.columns([1, 4])
                with col_btn1:
                    if not dup.is_duplicate:
                        if st.button("💾 Save Record to Database", type="primary"):
                            with get_db_context() as session:
                                repo = LandRecordRepository(session)
                                db_record = LandRecord(**rec.model_dump())
                                repo.save(db_record)
                            st.success(f"🎉 Successfully persisted Record `{rec.record_id}` to database!")
                    else:
                        st.button("🚫 Record Already in Database", disabled=True)

    # ==========================================
    # TAB 2: Alphabet & Character Inspector
    # ==========================================
    with tab2:
        st.subheader("🔤 Kaithi Alphabet Inventory & Character Recognition Inspector")
        st.markdown(
            "Explore authentic Kaithi script alphabets (`U+11080` – `U+110CF`), their Devanagari Hindi equivalents, "
            "and train the neural network on isolated characters."
        )

        subtab_inv, subtab_train = st.tabs(["📖 Alphabet Chart", "🧠 Live Alphabet Model Trainer"])

        with subtab_inv:
            st.markdown("#### 📜 Kaithi Alphabet Mapping (Vowels, Consonants, Numerals)")
            alphabet_rows = []
            for k_char, meta in KAITHI_ALPHABET_MAP.items():
                alphabet_rows.append({
                    "Kaithi Glyph": k_char,
                    "Unicode Hex": f"U+{ord(k_char):04X}",
                    "Devanagari (हिंदी)": meta["devanagari"],
                    "Phonetic Name": meta["name"],
                    "Category": meta["type"].capitalize(),
                })
            df_alpha = pd.DataFrame(alphabet_rows)

            category_filter = st.selectbox("Filter by Category", ["All", "Vowel", "Consonant", "Digit"])
            if category_filter != "All":
                df_alpha = df_alpha[df_alpha["Category"] == category_filter]

            st.dataframe(df_alpha, use_container_width=True)

            st.markdown("---")
            st.markdown("#### 🔍 Character Visualizer & Aging Simulator")
            char_to_preview = st.selectbox("Select Kaithi character to render with aging:", list(KAITHI_ALPHABET_MAP.keys()))

            if char_to_preview:
                gen = KaithiAlphabetGenerator()
                img_clean, _ = gen.generate_single_character(char_to_preview, apply_aging=False)
                img_aged, _ = gen.generate_single_character(char_to_preview, apply_aging=True)

                prev_col1, prev_col2, prev_col3 = st.columns(3)
                with prev_col1:
                    st.markdown("**Clean Synthetic Render:**")
                    st.image(img_clean, width=120)
                with prev_col2:
                    st.markdown("**Archival Aging Effect (Ink Bleed/Stain):**")
                    st.image(img_aged, width=120)
                with prev_col3:
                    info = KAITHI_ALPHABET_MAP[char_to_preview]
                    st.markdown(f"**Devanagari Equivalent:** `{info['devanagari']}`")
                    st.markdown(f"**Character Name:** `{info['name']}`")
                    st.markdown(f"**Unicode:** `U+{ord(char_to_preview):04X}`")

        with subtab_train:
            st.markdown("#### 🏋️ Train CRNN Model on Kaithi Alphabets")
            st.caption("Trains the PyTorch CRNN feature extractor on synthetic Kaithi isolated characters with aging augmentations.")

            tr_col1, tr_col2 = st.columns(2)
            with tr_col1:
                train_epochs = st.slider("Training Epochs", min_value=1, max_value=20, value=3)
                samples_per_glyph = st.slider("Samples per Glyph", min_value=5, max_value=50, value=15)
            with tr_col2:
                batch_sz = st.selectbox("Batch Size", [8, 16, 32], index=1)
                lr = st.select_slider("Learning Rate", options=[0.0001, 0.0005, 0.001, 0.005], value=0.001)

            if st.button("🚀 Start Alphabet Training Run", type="primary"):
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                status_text.text("Generating synthetic alphabet dataset...")
                gen = KaithiAlphabetGenerator()
                splits = gen.create_alphabet_dataset(samples_per_char=samples_per_glyph)

                train_loader = DataLoader(OCRDataset(splits["train"]), batch_size=batch_sz, shuffle=True, collate_fn=collate_fn)
                val_loader = DataLoader(OCRDataset(splits["val"]), batch_size=batch_sz, shuffle=False, collate_fn=collate_fn)

                status_text.text(f"Training on {len(splits['train'])} samples across {train_epochs} epochs...")
                trainer = CRNNTrainer(learning_rate=lr)

                history = []
                for epoch in range(1, train_epochs + 1):
                    train_loss = trainer.train_epoch(train_loader)
                    eval_metrics = trainer.evaluate(val_loader)
                    history.append({
                        "Epoch": epoch,
                        "Train Loss": round(train_loss, 4),
                        "Val Loss": round(eval_metrics["val_loss"], 4),
                        "CER (Error Rate)": f"{eval_metrics['cer']*100:.1f}%",
                    })
                    progress_bar.progress(epoch / train_epochs)
                    status_text.text(f"Epoch {epoch}/{train_epochs} | Loss: {train_loss:.4f} | Val Loss: {eval_metrics['val_loss']:.4f} | CER: {eval_metrics['cer']*100:.1f}%")

                st.success("🎉 Alphabet Training Run Completed Successfully!")
                st.table(pd.DataFrame(history))

    # ==========================================
    # TAB 3: Database Explorer
    # ==========================================
    with tab3:
        st.subheader("🗄️ Land Records Database Explorer")

        with get_db_context() as session:
            repo = LandRecordRepository(session)
            total_count = repo.count_records()
            valid_count = repo.count_records(validation_status="Valid") + repo.count_records(validation_status="Verified")
            review_count = repo.count_records(validation_status="Needs Review")
            conflict_count = repo.count_records(conflict_type="Ownership Mismatch") + repo.count_records(conflict_type="Area Mismatch")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Land Records", total_count)
            m2.metric("Valid / Verified", valid_count)
            m3.metric("Needs Human Review", review_count)
            m4.metric("Conflicts Detected", conflict_count)

            st.markdown("---")

            f1, f2, f3, f4 = st.columns(4)
            with f1:
                filter_search = st.text_input("🔍 Search (Khata, Khasra, Owner, Village):")
            with f2:
                filter_status = st.selectbox("Validation Status", ["All", "Valid", "Verified", "Needs Review", "Rejected"])
            with f3:
                filter_conflict = st.selectbox("Conflict Type", ["All", "None", "Ownership Mismatch", "Area Mismatch", "Duplicate Record"])
            with f4:
                filter_limit = st.slider("Max Records", min_value=10, max_value=500, value=100, step=10)

            status_arg = None if filter_status == "All" else filter_status
            conflict_arg = None if filter_conflict == "All" else filter_conflict
            search_arg = filter_search.strip() if filter_search.strip() else None

            records = repo.list_records(
                limit=filter_limit,
                validation_status=status_arg,
                conflict_type=conflict_arg,
                search_query=search_arg,
            )

            if records:
                records_data = [r.to_dict() for r in records]
                df_all = pd.DataFrame(records_data)
                st.dataframe(df_all, use_container_width=True)

                csv_bytes = df_all.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Export Filtered Records (CSV)",
                    data=csv_bytes,
                    file_name="land_records_export.csv",
                    mime="text/csv",
                )
            else:
                st.info("No records matching the selected filters.")

    # ==========================================
    # TAB 4: Human Verification Queue
    # ==========================================
    with tab4:
        st.subheader("✍️ Human Verification & Quality Review Queue")
        st.caption("Review records flagged for missing features, degraded scan quality, or plot conflicts.")

        with get_db_context() as session:
            repo = LandRecordRepository(session)
            flagged_records = repo.list_records(limit=100, validation_status="Needs Review")

            if not flagged_records:
                st.success("🎉 No records currently pending human review!")
            else:
                st.warning(f"⚠️ **{len(flagged_records)} records** require human verification.")
                selected_rec_id = st.selectbox(
                    "Select record to review:",
                    options=[f"{r.record_id} - {r.owner_name} ({r.village}, {r.district}) | Khata: {r.khata_number} | Khasra: {r.khasra_gata_number}" for r in flagged_records],
                )

                if selected_rec_id:
                    rec_id_clean = selected_rec_id.split(" - ")[0]
                    target_rec = repo.find_by_record_id(rec_id_clean)

                    if target_rec:
                        c1, c2 = st.columns(2)
                        with c1:
                            st.markdown("#### 📜 Extracted Ground Truth")
                            st.text_area("Ground Truth Text:", value=target_rec.ground_truth_text or "", height=180, disabled=True)
                            st.markdown(
                                f"**Image Quality:** `{target_rec.image_quality}` | "
                                f"**Confidence:** `{target_rec.extraction_confidence:.2f}`"
                            )

                        with c2:
                            st.markdown("#### ✏️ Verify & Fill In Missing Features")
                            with st.form("edit_record_form"):
                                edit_khata = st.text_input("Khata Number (खाता)", value=target_rec.khata_number or "")
                                edit_khasra = st.text_input("Khasra Number (खेसरा)", value=target_rec.khasra_gata_number or "")
                                edit_owner = st.text_input("Owner Name (रैयत)", value=target_rec.owner_name or "")
                                edit_parent = st.text_input("Parent Name (पिता/पति)", value=target_rec.parent_name or "")
                                edit_village = st.text_input("Village (मौजा)", value=target_rec.village or "")
                                edit_area = st.number_input("Area Value (रकबा)", value=float(target_rec.area_value or 0.0))
                                edit_status = st.selectbox("Update Status", ["Verified", "Valid", "Needs Review", "Rejected"])
                                edit_conflict = st.selectbox("Resolve Conflict", ["None", "Ownership Mismatch", "Area Mismatch", "Duplicate Record"])

                                if st.form_submit_button("✅ Save & Mark Verified", type="primary"):
                                    target_rec.khata_number = edit_khata
                                    target_rec.khasra_gata_number = edit_khasra
                                    target_rec.owner_name = edit_owner
                                    target_rec.parent_name = edit_parent
                                    target_rec.village = edit_village
                                    target_rec.area_value = edit_area
                                    target_rec.validation_status = edit_status
                                    target_rec.conflict_type = edit_conflict
                                    session.flush()
                                    st.success(f"Record `{target_rec.record_id}` verified and updated to `{edit_status}`!")
                                    st.rerun()

    # ==========================================
    # TAB 5: Database Seeder & Settings
    # ==========================================
    with tab5:
        st.subheader("⚙️ Database Ingestion & Dataset Seeder")

        st.markdown(
            "Batch-load sample 500 historical land records from `data/raw/dataset 500.csv` into the MySQL/SQLite database."
        )

        if st.button("📥 Ingest dataset 500.csv into Database", type="primary"):
            with st.spinner("Seeding database records..."):
                try:
                    total, inserted, skipped = seed_records_from_csv()
                    st.success(f"✅ Ingestion Complete! **Inserted:** {inserted} records | **Skipped Duplicates:** {skipped} | **Total:** {total}")
                except Exception as e:
                    st.error(f"Seeding failed: {e}")

        st.markdown("---")
        st.markdown("#### 🐬 MySQL Connection Details")
        st.code(
            "# To connect to MySQL instead of SQLite, set in your .env:\n"
            "KAITHI_DATABASE_URL=mysql+pymysql://<user>:<password>@<host>:3306/<dbname>",
            language="bash",
        )


if __name__ == "__main__":
    main()
