"""Repository for land records database operations and duplicate/conflict detection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from kaithi_drishyam.database.models import LandRecord


class LandRecordRepository:
    """Repository managing CRUD and duplicate verification for LandRecord entities."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def find_by_id(self, record_pk: int) -> Optional[LandRecord]:
        """Find record by primary key."""
        return self.session.get(LandRecord, record_pk)

    def find_by_record_id(self, record_id: str) -> Optional[LandRecord]:
        """Find record by unique record_id (e.g., LR000001)."""
        stmt = select(LandRecord).where(LandRecord.record_id == record_id.strip())
        return self.session.execute(stmt).scalar_one_or_none()

    def find_by_document_id(self, document_id: str) -> Optional[LandRecord]:
        """Find record by document_id (e.g., DOC000001)."""
        stmt = select(LandRecord).where(LandRecord.document_id == document_id.strip())
        return self.session.execute(stmt).scalar_one_or_none()

    def find_by_plot_identifiers(
        self,
        state: str,
        district: str,
        tehsil: str,
        village: str,
        khata_number: str,
        khasra_gata_number: str,
    ) -> Optional[LandRecord]:
        """Find existing record matching composite plot identifiers."""
        stmt = select(LandRecord).where(
            LandRecord.state.ilike(state.strip()),
            LandRecord.district.ilike(district.strip()),
            LandRecord.tehsil.ilike(tehsil.strip()),
            LandRecord.village.ilike(village.strip()),
            LandRecord.khata_number == str(khata_number).strip(),
            LandRecord.khasra_gata_number == str(khasra_gata_number).strip(),
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def check_duplicate_or_conflict(
        self, data: Dict[str, Any]
    ) -> Tuple[bool, str, Optional[LandRecord], str]:
        """
        Check if incoming record already exists or creates a conflict.

        Returns:
            (is_duplicate, conflict_type, existing_record, message)
        """
        doc_id = str(data.get("document_id", "")).strip()
        rec_id = str(data.get("record_id", "")).strip()

        # 1. Direct record ID check
        if rec_id:
            existing = self.find_by_record_id(rec_id)
            if existing:
                return (
                    True,
                    "Duplicate Record",
                    existing,
                    f"Data already exists in database with Record ID: {rec_id}",
                )

        # 2. Document ID check
        if doc_id:
            existing = self.find_by_document_id(doc_id)
            if existing:
                return (
                    True,
                    "Duplicate Record",
                    existing,
                    f"Data already exists in database with Document ID: {doc_id}",
                )

        # 3. Composite Plot Key check
        state = str(data.get("state", "")).strip()
        district = str(data.get("district", "")).strip()
        tehsil = str(data.get("tehsil", "")).strip()
        village = str(data.get("village", "")).strip()
        khata = str(data.get("khata_number", "")).strip()
        khasra = str(data.get("khasra_gata_number", "")).strip()

        if state and district and village and khata and khasra:
            existing_plot = self.find_by_plot_identifiers(
                state=state,
                district=district,
                tehsil=tehsil,
                village=village,
                khata_number=khata,
                khasra_gata_number=khasra,
            )
            if existing_plot:
                new_owner = str(data.get("owner_name", "")).strip().lower()
                old_owner = str(existing_plot.owner_name or "").strip().lower()

                new_area = data.get("area_value")
                old_area = existing_plot.area_value

                # Check if exact duplicate plot and owner
                if new_owner == old_owner:
                    return (
                        True,
                        "None",
                        existing_plot,
                        f"Data already exists in database for Plot Khata: {khata}, Khasra: {khasra} in {village}, {district}",
                    )

                # Check for Ownership Mismatch conflict
                if new_owner and old_owner and new_owner != old_owner:
                    return (
                        False,
                        "Ownership Mismatch",
                        existing_plot,
                        f"Conflict detected: Plot exists with owner '{existing_plot.owner_name}' but new document claims '{data.get('owner_name')}'.",
                    )

                # Check for Area Mismatch conflict
                if new_area is not None and old_area is not None:
                    if abs(float(new_area) - float(old_area)) > 0.01:
                        return (
                            False,
                            "Area Mismatch",
                            existing_plot,
                            f"Conflict detected: Plot area in DB is {old_area} {existing_plot.area_unit}, but scanned document shows {new_area}.",
                        )

        return False, "None", None, "Record is unique and ready for ingestion."

    def save(self, record: LandRecord) -> LandRecord:
        """Add and commit record."""
        self.session.add(record)
        self.session.flush()
        return record

    def list_records(
        self,
        limit: int = 50,
        offset: int = 0,
        state: Optional[str] = None,
        district: Optional[str] = None,
        validation_status: Optional[str] = None,
        conflict_type: Optional[str] = None,
        search_query: Optional[str] = None,
    ) -> List[LandRecord]:
        """List and filter land records."""
        query = select(LandRecord)

        if state:
            query = query.where(LandRecord.state.ilike(f"%{state}%"))
        if district:
            query = query.where(LandRecord.district.ilike(f"%{district}%"))
        if validation_status:
            query = query.where(LandRecord.validation_status == validation_status)
        if conflict_type:
            query = query.where(LandRecord.conflict_type == conflict_type)
        if search_query:
            pattern = f"%{search_query}%"
            query = query.where(
                or_(
                    LandRecord.record_id.ilike(pattern),
                    LandRecord.document_id.ilike(pattern),
                    LandRecord.owner_name.ilike(pattern),
                    LandRecord.village.ilike(pattern),
                    LandRecord.khata_number.ilike(pattern),
                    LandRecord.khasra_gata_number.ilike(pattern),
                    LandRecord.plot_number.ilike(pattern),
                )
            )

        query = query.order_by(LandRecord.id.desc()).limit(limit).offset(offset)
        return list(self.session.execute(query).scalars().all())

    def count_records(
        self,
        validation_status: Optional[str] = None,
        conflict_type: Optional[str] = None,
    ) -> int:
        """Count records matching filter."""
        from sqlalchemy import func
        query = select(func.count(LandRecord.id))
        if validation_status:
            query = query.where(LandRecord.validation_status == validation_status)
        if conflict_type:
            query = query.where(LandRecord.conflict_type == conflict_type)
        return int(self.session.execute(query).scalar_one() or 0)

    def update_validation(
        self, record_id: str, validation_status: str, conflict_type: Optional[str] = None
    ) -> Optional[LandRecord]:
        """Update human verification status of a record."""
        record = self.find_by_record_id(record_id)
        if record:
            record.validation_status = validation_status
            if conflict_type is not None:
                record.conflict_type = conflict_type
            self.session.flush()
        return record
