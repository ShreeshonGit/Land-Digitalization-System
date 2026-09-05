"""Database seeder to import land records dataset CSV into MySQL/SQLite database."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from kaithi_drishyam.config import settings
from kaithi_drishyam.database.models import LandRecord
from kaithi_drishyam.database.repository import LandRecordRepository
from kaithi_drishyam.database.session import get_db_context, init_db

logger = logging.getLogger("kaithi_drishyam.database.seeder")


def seed_records_from_csv(
    csv_path: Optional[str | Path] = None,
    batch_size: int = 100,
    session: Optional[Session] = None,
) -> Tuple[int, int, int]:
    """
    Import records from CSV file into the database.

    Returns:
        (total_rows, inserted_count, skipped_duplicates_count)
    """
    if csv_path is None:
        csv_path = settings.get_data_path("raw/dataset 500.csv")
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found at {csv_path}")

    total_rows = 0
    inserted_count = 0
    skipped_duplicates = 0

    def _process_with_session(sess: Session):
        nonlocal total_rows, inserted_count, skipped_duplicates
        repo = LandRecordRepository(sess)
        with open(csv_path, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_rows += 1
                rec_id = (row.get("record_id") or "").strip()
                doc_id = (row.get("document_id") or "").strip()

                if rec_id and repo.find_by_record_id(rec_id):
                    skipped_duplicates += 1
                    continue

                if doc_id and repo.find_by_document_id(doc_id):
                    skipped_duplicates += 1
                    continue

                area_val = None
                if row.get("area_value"):
                    try:
                        area_val = float(row["area_value"])
                    except ValueError:
                        area_val = None

                conf_val = 0.85
                if row.get("extraction_confidence"):
                    try:
                        conf_val = float(row["extraction_confidence"])
                    except ValueError:
                        conf_val = 0.85

                rec_year = None
                if row.get("record_year"):
                    try:
                        rec_year = int(float(row["record_year"]))
                    except ValueError:
                        rec_year = None

                record = LandRecord(
                    record_id=rec_id,
                    document_id=doc_id,
                    document_type=(row.get("document_type") or "RoR").strip(),
                    language=(row.get("language") or "Hindi").strip(),
                    state=(row.get("state") or "").strip(),
                    district=(row.get("district") or "").strip(),
                    tehsil=(row.get("tehsil") or "").strip(),
                    village=(row.get("village") or "").strip(),
                    owner_name=(row.get("owner_name") or "").strip(),
                    parent_name=(row.get("parent_name") or "").strip(),
                    khata_number=(row.get("khata_number") or "").strip(),
                    khasra_gata_number=(row.get("khasra_gata_number") or "").strip(),
                    plot_number=(row.get("plot_number") or "").strip(),
                    area_value=area_val,
                    area_unit=(row.get("area_unit") or "acre").strip(),
                    land_category=(row.get("land_category") or "Agricultural").strip(),
                    crop_type=(row.get("crop_type") or "NA").strip(),
                    record_year=rec_year,
                    image_quality=(row.get("image_quality") or "Medium").strip(),
                    writing_type=(row.get("writing_type") or "Handwritten").strip(),
                    extraction_confidence=conf_val,
                    validation_status=(row.get("validation_status") or "Valid").strip(),
                    conflict_type=(row.get("conflict_type") or "None").strip(),
                    ground_truth_text=(row.get("ground_truth_text") or "").strip(),
                )
                sess.add(record)
                inserted_count += 1
        sess.flush()

    if session is not None:
        _process_with_session(session)
    else:
        init_db()
        with get_db_context() as sess:
            _process_with_session(sess)

    return total_rows, inserted_count, skipped_duplicates
