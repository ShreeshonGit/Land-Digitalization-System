"""Document exporter for generating PDF and DOCX reports from OCR results."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Any

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
import docx

from kaithi_drishyam.pipeline import DocumentResult


class DocumentExporter:
    """Exports OCR & modernization results to PDF and Word DOCX formats."""

    @staticmethod
    def export_docx(result: DocumentResult, output_path: Path | str) -> Path:
        """Export result to Microsoft Word (.docx)."""
        doc = docx.Document()
        doc.add_heading("कैथी भू-अभिलेख डिजिटलीकरण विवरण (Kaithi Land Record)", 0)

        # Metadata
        doc.add_paragraph(f"मूल दस्तावेज़ (Source Document): {result.original_image_path}")
        doc.add_paragraph(f"प्रसंस्करण समय (Processing Time): {result.processing_time:.2f} सेकंड")
        doc.add_paragraph(f"पृष्ठ (Pages): {result.page_count}")
        doc.add_paragraph(f"OCR मोड (OCR Mode): {result.source_language_mode}")
        doc.add_paragraph(f"पहचाने गए टेक्स्ट लाइन (Detected Lines): {len(result.processed_lines)}")

        # Modern Hindi Text
        doc.add_heading("आधुनिक हिंदी पाठ (Modernized Hindi Text):", level=1)
        doc.add_paragraph(result.final_text)

        # Devanagari Transliteration
        doc.add_heading("देवनागरी लिप्यंतरण (Devanagari Transliteration):", level=2)
        doc.add_paragraph(result.transliteration_result.devanagari_text)

        # Legal Glossary Table
        if result.transliteration_result.legal_term_mappings:
            doc.add_heading("प्रयुक्त ऐतिहासिक शब्दावली (Legal Term Mappings):", level=2)
            table = doc.add_table(rows=1, cols=2)
            hdr_cells = table.rows[0].cells
            hdr_cells[0].text = "ऐतिहासिक शब्द (Historical Term)"
            hdr_cells[1].text = "आधुनिक अर्थ (Modern Equivalent)"
            for k, v in result.transliteration_result.legal_term_mappings.items():
                row_cells = table.add_row().cells
                row_cells[0].text = k
                row_cells[1].text = v

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_file))
        return output_file

    @staticmethod
    def export_pdf(result: DocumentResult, output_path: Path | str) -> Path:
        """Export result to PDF format."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(str(output_file), pagesize=letter)
        styles = getSampleStyleSheet()
        elements = []

        elements.append(Paragraph("Kaithi Land Digitization Report", styles["Title"]))
        elements.append(Spacer(1, 12))

        elements.append(Paragraph(f"<b>File:</b> {result.original_image_path}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Processing Time:</b> {result.processing_time:.2f}s", styles["Normal"]))
        elements.append(Paragraph(f"<b>Pages:</b> {result.page_count}", styles["Normal"]))
        elements.append(Paragraph(f"<b>OCR Mode:</b> {result.source_language_mode}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Lines Detected:</b> {len(result.processed_lines)}", styles["Normal"]))
        elements.append(Spacer(1, 16))

        elements.append(Paragraph("<b>Modernized Hindi Text:</b>", styles["Heading2"]))
        elements.append(Paragraph(result.final_text or "No text recognized", styles["Normal"]))
        elements.append(Spacer(1, 14))

        if result.transliteration_result.legal_term_mappings:
            elements.append(Paragraph("<b>Legal Term Mappings:</b>", styles["Heading3"]))
            data = [["Historical Term", "Modern Equivalent"]]
            for k, v in result.transliteration_result.legal_term_mappings.items():
                data.append([k, v])
            t = Table(data, colWidths=[150, 300])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ]))
            elements.append(t)

        doc.build(elements)
        return output_file
