"""Streamlit Web Interface for Kaithi-Drishyam."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
import cv2
import streamlit as st

from kaithi_drishyam.document_io import DocumentLoadError, decode_uploaded_document
from kaithi_drishyam.pipeline import DocumentPipeline
from kaithi_drishyam.web.exporter import DocumentExporter


def main():
    st.set_page_config(
        page_title="Kaithi-Drishyam | Land Digitization System",
        page_icon="📜",
        layout="wide",
    )

    st.title("📜 Kaithi-Drishyam (कैथी दृश्यम)")
    st.subheader("Historical Kaithi Script Land Record OCR & Hindi Modernization System")

    with st.sidebar:
        st.header("⚙️ Configuration")
        language_mode = st.selectbox(
            "OCR Mode",
            options=["auto", "kaithi", "multilingual"],
            index=0,
            help=(
                "Use multilingual for English/Hindi documents; "
                "use kaithi for historical Kaithi script."
            ),
        )
        apply_deskew = st.checkbox("Deskew Document", value=True)
        apply_denoise = st.checkbox("Noise Reduction (OpenCV)", value=True)
        apply_modernize = st.checkbox("Legal Term Modernization", value=True)
        st.markdown("---")
        st.info(
            "System running in **100% Offline Mode** "
            "(Local PyTorch CRNN + Devanagari Unicode Engine)."
        )

    uploaded_file = st.file_uploader(
        "Upload scanned land record (PDF, JPEG, PNG, TIFF):",
        type=["pdf", "jpg", "jpeg", "png", "tif", "tiff"],
    )

    if uploaded_file is not None:
        try:
            loaded = decode_uploaded_document(uploaded_file.name, uploaded_file.read())
        except DocumentLoadError as exc:
            st.error(str(exc))
            return
        image = loaded.pages[0]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📷 Original Scanned Document")
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)

        if st.button("🚀 Process & Digitize Document", type="primary"):
            with st.spinner("Processing through OCR & Modernization Pipeline..."):
                pipeline = DocumentPipeline(use_gpu=False, use_bhashini_denoiser=False)
                result = pipeline.process(
                    image=loaded,
                    apply_deskew=apply_deskew,
                    apply_denoising=apply_denoise,
                    apply_modernization=apply_modernize,
                    language_mode=language_mode,
                )

            with col2:
                st.markdown("### 📝 Modern Hindi Output (आधुनिक हिंदी)")
                edited_text = st.text_area(
                    "Editable Output:",
                    value=result.final_text,
                    height=260,
                )

                st.markdown("#### 🔍 Script Devanagari Transliteration")
                st.code(result.transliteration_result.devanagari_text, language="text")

                if result.transliteration_result.legal_term_mappings:
                    st.markdown("#### ⚖️ Legal Terminology Mappings")
                    st.table([
                        {"ऐतिहासिक शब्द": k, "आधुनिक अर्थ": v}
                        for k, v in result.transliteration_result.legal_term_mappings.items()
                    ])

                st.markdown(
                    f"**⏱️ Processing Time:** `{result.processing_time:.2f}s` | "
                    f"**Pages:** `{result.page_count}` | "
                    f"**Lines Detected:** `{len(result.processed_lines)}` | "
                    f"**Mode:** `{result.source_language_mode}`"
                )

                # Export buttons
                with tempfile.TemporaryDirectory() as tmp_dir:
                    docx_path = Path(tmp_dir) / "digitized_record.docx"
                    DocumentExporter.export_docx(result, docx_path)
                    with open(docx_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Word (.docx)",
                            data=f.read(),
                            file_name="kaithi_record.docx",
                            mime=(
                                "application/vnd.openxmlformats-officedocument."
                                "wordprocessingml.document"
                            ),
                        )


if __name__ == "__main__":
    main()
