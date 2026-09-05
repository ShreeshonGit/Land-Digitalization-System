"""Land records structured entity extractor and rule-based parser."""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from kaithi_drishyam.database.models import LandRecord
from kaithi_drishyam.database.repository import LandRecordRepository
from kaithi_drishyam.extraction.schemas import (
    DuplicateCheckResponse,
    ExtractionResult,
    LandRecordBase,
)


class LandRecordExtractor:
    """Extracts structured 24-column land records entities from OCR/Transliterated text."""

    def __init__(self, confidence_threshold: float = 0.80) -> None:
        self.confidence_threshold = confidence_threshold

    def extract_from_text(
        self,
        text: str,
        ocr_confidence: float = 0.88,
        image_quality: str = "Medium",
        writing_type: str = "Handwritten",
        language: str = "Hindi",
        document_type: str = "RoR",
        session: Optional[Session] = None,
    ) -> ExtractionResult:
        """
        Parse raw/transliterated text into structured LandRecord schema,
        evaluate validation requirements, and perform duplicate verification.
        """
        parsed_fields = self._parse_fields(text)

        # Assign defaults / fallbacks
        state = parsed_fields.get("state") or "Bihar"
        district = parsed_fields.get("district") or ""
        tehsil = parsed_fields.get("tehsil") or ""
        village = parsed_fields.get("village") or ""
        owner_name = parsed_fields.get("owner_name") or ""
        parent_name = parsed_fields.get("parent_name")
        khata = parsed_fields.get("khata_number") or ""
        khasra = parsed_fields.get("khasra_gata_number") or ""
        plot = parsed_fields.get("plot_number")
        area_val = parsed_fields.get("area_value")
        area_unit = parsed_fields.get("area_unit") or "acre"
        land_category = parsed_fields.get("land_category") or "Agricultural"
        crop_type = parsed_fields.get("crop_type") or "NA"
        record_year = parsed_fields.get("record_year")
        doc_type = parsed_fields.get("document_type") or document_type

        # Generate unique IDs if not parsed
        rec_id = parsed_fields.get("record_id") or f"LR{uuid.uuid4().hex[:6].upper()}"
        doc_id = parsed_fields.get("document_id") or f"DOC{uuid.uuid4().hex[:6].upper()}"

        # Calculate extraction completeness score
        completeness = self._calculate_completeness(parsed_fields)
        extraction_confidence = round(float((ocr_confidence * 0.6) + (completeness * 0.4)), 3)

        # Validation rules
        review_reasons: List[str] = []
        if extraction_confidence < self.confidence_threshold:
            review_reasons.append(f"Low extraction confidence ({extraction_confidence:.2f} < {self.confidence_threshold})")
        if not owner_name:
            review_reasons.append("Owner name could not be reliably recognized")
        if not khata:
            review_reasons.append("Khata number is missing")
        if not khasra:
            review_reasons.append("Khasra/Gata number is missing")
        if image_quality.lower() in ["blurred", "low", "faded"]:
            review_reasons.append(f"Degraded image quality ({image_quality})")

        validation_status = "Needs Review" if review_reasons else "Valid"
        conflict_type = "None"

        # Duplicate & Conflict Verification via DB Session
        dup_check_res = DuplicateCheckResponse(
            is_duplicate=False,
            conflict_type="None",
            message="No database session provided for duplicate check.",
            existing_record=None,
        )

        if session is not None:
            repo = LandRecordRepository(session)
            record_dict = {
                "record_id": rec_id,
                "document_id": doc_id,
                "state": state,
                "district": district,
                "tehsil": tehsil,
                "village": village,
                "khata_number": khata,
                "khasra_gata_number": khasra,
                "owner_name": owner_name,
                "area_value": area_val,
            }
            is_dup, conf_type, existing_rec, msg = repo.check_duplicate_or_conflict(record_dict)

            dup_check_res = DuplicateCheckResponse(
                is_duplicate=is_dup,
                conflict_type=conf_type,
                message=msg,
                existing_record=existing_rec.to_dict() if existing_rec else None,
            )

            if is_dup:
                conflict_type = "Duplicate Record"
                review_reasons.append("Document / Record already exists in database")
            elif conf_type != "None":
                conflict_type = conf_type
                validation_status = "Needs Review"
                review_reasons.append(f"Database Conflict: {conf_type}")

        # Specific Kaithi Feature Detection tracking
        critical_features_found = {
            "khata_number": bool(khata),
            "khasra_gata_number": bool(khasra),
            "owner_name": bool(owner_name),
            "village": bool(village),
            "area_value": area_val is not None,
        }

        missing_critical_features: List[str] = []
        if not khata:
            missing_critical_features.append("Khata Number (खाता संख्या)")
        if not khasra:
            missing_critical_features.append("Khasra/Gata Number (खेसरा/गाटा संख्या)")

        needs_human_review = len(review_reasons) > 0 or len(missing_critical_features) > 0

        record_schema = LandRecordBase(
            record_id=rec_id,
            document_id=doc_id,
            document_type=doc_type,
            language=language,
            state=state,
            district=district,
            tehsil=tehsil,
            village=village,
            owner_name=owner_name,
            parent_name=parent_name,
            khata_number=khata,
            khasra_gata_number=khasra,
            plot_number=plot,
            area_value=area_val,
            area_unit=area_unit,
            land_category=land_category,
            crop_type=crop_type,
            record_year=record_year,
            image_quality=image_quality,
            writing_type=writing_type,
            extraction_confidence=extraction_confidence,
            validation_status=validation_status,
            conflict_type=conflict_type,
            ground_truth_text=text,
        )

        return ExtractionResult(
            record=record_schema,
            duplicate_check=dup_check_res,
            validation_status=validation_status,
            needs_human_review=needs_human_review,
            review_reasons=review_reasons,
            critical_features_found=critical_features_found,
            missing_critical_features=missing_critical_features,
        )

    def _parse_fields(self, text: str) -> Dict[str, Any]:
        """Extract key entities from text using regex & delimiter parsing."""
        fields: Dict[str, Any] = {}

        # 1. Pipe-separated key: value format (e.g. Ground Truth format)
        # Format: Owner: Priya Mishra | Parent: Rekha Sahu | Khata: 70854 | ...
        pipe_pairs = re.findall(r"([A-Za-z0-9_/\s]+):\s*([^|]+)", text)
        for k, v in pipe_pairs:
            key_clean = k.strip().lower().replace(" ", "_").replace("/", "_")
            val_clean = v.strip()
            if "owner" in key_clean:
                fields["owner_name"] = val_clean
            elif "parent" in key_clean or "father" in key_clean:
                fields["parent_name"] = val_clean
            elif "khata" in key_clean:
                fields["khata_number"] = val_clean
            elif "khasra" in key_clean or "gata" in key_clean:
                fields["khasra_gata_number"] = val_clean
            elif "plot" in key_clean:
                fields["plot_number"] = val_clean
            elif "village" in key_clean or "mauza" in key_clean:
                fields["village"] = val_clean
            elif "tehsil" in key_clean or "taluka" in key_clean:
                fields["tehsil"] = val_clean
            elif "district" in key_clean:
                fields["district"] = val_clean
            elif "state" in key_clean:
                fields["state"] = val_clean
            elif "category" in key_clean or "land_category" in key_clean:
                fields["land_category"] = val_clean
            elif "area" in key_clean:
                area_m = re.search(r"([\d\.]+)\s*([a-zA-Z_]+)?", val_clean)
                if area_m:
                    try:
                        fields["area_value"] = float(area_m.group(1))
                    except ValueError:
                        pass
                    if area_m.group(2):
                        fields["area_unit"] = area_m.group(2)

        # 2. Hindi / Devanagari revenue patterns fallback
        if "owner_name" not in fields:
            m = re.search(r"(?:रैयत|खातेदार|नाम|मालिक)[:\s]+([\u0900-\u097F\w\s]+?)(?:[\n,\|]|$)", text)
            if m:
                fields["owner_name"] = m.group(1).strip()

        if "parent_name" not in fields:
            m = re.search(r"(?:पिता|वल्द|पति|अभिभावक)[:\s]+([\u0900-\u097F\w\s]+?)(?:[\n,\|]|$)", text)
            if m:
                fields["parent_name"] = m.group(1).strip()

        if "khata_number" not in fields:
            m = re.search(r"(?:खाता(?:\s*संख्या|\s*सं०|\s*नं०)?|Khata\s*(?:No)?)[:\s]+(\d+[\w/]*)", text, re.IGNORECASE)
            if m:
                fields["khata_number"] = m.group(1).strip()

        if "khasra_gata_number" not in fields:
            m = re.search(r"(?:खेसरा|खसरा|गाटा(?:\s*संख्या|\s*सं०|\s*नं०)?|Khasra|Gata)[:\s]+(\d+[\w/]*)", text, re.IGNORECASE)
            if m:
                fields["khasra_gata_number"] = m.group(1).strip()

        if "village" not in fields:
            m = re.search(r"(?:मौजा|ग्राम|Village|Mauza)[:\s]+([\u0900-\u097F\w\s]+?)(?:[\n,\|]|$)", text, re.IGNORECASE)
            if m:
                fields["village"] = m.group(1).strip()

        if "district" not in fields:
            m = re.search(r"(?:जिला|ज़िला|District)[:\s]+([\u0900-\u097F\w\s]+?)(?:[\n,\|]|$)", text, re.IGNORECASE)
            if m:
                fields["district"] = m.group(1).strip()

        if "tehsil" not in fields:
            m = re.search(r"(?:अंचल|तहसील|परगना|Tehsil)[:\s]+([\u0900-\u097F\w\s]+?)(?:[\n,\|]|$)", text, re.IGNORECASE)
            if m:
                fields["tehsil"] = m.group(1).strip()

        if "area_value" not in fields:
            m = re.search(r"(?:रकबा|क्षेत्रफल|Area)[:\s]+([\d\.]+)\s*([\u0900-\u097F\w]+)?", text, re.IGNORECASE)
            if m:
                try:
                    fields["area_value"] = float(m.group(1))
                except ValueError:
                    pass
                if m.group(2):
                    fields["area_unit"] = m.group(2).strip()

        if "record_year" not in fields:
            m = re.search(r"\b(18\d{2}|19\d{2}|20\d{2})\b", text)
            if m:
                fields["record_year"] = int(m.group(1))

        return fields

    def _calculate_completeness(self, fields: Dict[str, Any]) -> float:
        """Calculate score based on how many essential fields were found."""
        weights = {
            "owner_name": 0.25,
            "khata_number": 0.20,
            "khasra_gata_number": 0.20,
            "village": 0.15,
            "area_value": 0.10,
            "district": 0.10,
        }
        score = sum(w for k, w in weights.items() if fields.get(k))
        return min(max(score, 0.1), 1.0)
