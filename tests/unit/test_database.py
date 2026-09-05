"""Unit tests for database models, repository, duplicate check and seeder."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from kaithi_drishyam.database.models import Base, LandRecord
from kaithi_drishyam.database.repository import LandRecordRepository
from kaithi_drishyam.database.seeder import seed_records_from_csv


@pytest.fixture
def db_session():
    """Create an in-memory SQLite database session for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_create_and_find_record(db_session):
    repo = LandRecordRepository(db_session)
    record = LandRecord(
        record_id="LR000001",
        document_id="DOC000001",
        document_type="RoR",
        language="Hindi",
        state="Bihar",
        district="Bhagalpur",
        tehsil="West",
        village="Atawa Nagar",
        owner_name="Priya Mishra",
        parent_name="Rekha Sahu",
        khata_number="70854",
        khasra_gata_number="9273",
        plot_number="P-326989",
        area_value=3.77,
        area_unit="hectare",
        land_category="Government",
        crop_type="NA",
        record_year=2004,
        image_quality="Rotated",
        writing_type="Handwritten",
        extraction_confidence=0.78,
        validation_status="Needs Review",
        conflict_type="None",
        ground_truth_text="Owner: Priya Mishra | Parent: Rekha Sahu",
    )
    repo.save(record)
    db_session.commit()

    found = repo.find_by_record_id("LR000001")
    assert found is not None
    assert found.owner_name == "Priya Mishra"
    assert found.khata_number == "70854"
    assert found.to_dict()["record_id"] == "LR000001"


def test_duplicate_verification(db_session):
    repo = LandRecordRepository(db_session)
    record = LandRecord(
        record_id="LR000002",
        document_id="DOC000002",
        document_type="RoR",
        language="Hindi",
        state="Bihar",
        district="Nalanda",
        tehsil="Rural",
        village="Lakhanpur Nagar",
        owner_name="Vijay Jaiswal",
        parent_name="Pooja Das",
        khata_number="15927",
        khasra_gata_number="6887",
        plot_number="P-809341",
        area_value=2.02,
        area_unit="acre",
        land_category="Residential",
        crop_type="NA",
        record_year=2026,
        image_quality="Medium",
        writing_type="Printed",
        extraction_confidence=0.92,
        validation_status="Valid",
        conflict_type="None",
    )
    repo.save(record)
    db_session.commit()

    # Exact duplicate check by document_id
    is_dup, conf_type, existing, msg = repo.check_duplicate_or_conflict({"document_id": "DOC000002"})
    assert is_dup is True
    assert existing is not None
    assert "already exists" in msg.lower()

    # Exact duplicate by plot and same owner
    is_dup, conf_type, existing, msg = repo.check_duplicate_or_conflict({
        "state": "Bihar",
        "district": "Nalanda",
        "tehsil": "Rural",
        "village": "Lakhanpur Nagar",
        "khata_number": "15927",
        "khasra_gata_number": "6887",
        "owner_name": "Vijay Jaiswal",
    })
    assert is_dup is True
    assert "already exists" in msg.lower()

    # Ownership conflict check
    is_dup, conf_type, existing, msg = repo.check_duplicate_or_conflict({
        "state": "Bihar",
        "district": "Nalanda",
        "tehsil": "Rural",
        "village": "Lakhanpur Nagar",
        "khata_number": "15927",
        "khasra_gata_number": "6887",
        "owner_name": "Different Person",
    })
    assert is_dup is False
    assert conf_type == "Ownership Mismatch"
    assert "conflict detected" in msg.lower()

    # Unique new record
    is_dup, conf_type, existing, msg = repo.check_duplicate_or_conflict({
        "state": "Bihar",
        "district": "Patna",
        "tehsil": "Sadar",
        "village": "New Village",
        "khata_number": "999",
        "khasra_gata_number": "888",
    })
    assert is_dup is False
    assert conf_type == "None"
    assert existing is None


def test_seed_records_from_csv(tmp_path, db_session):
    # Create sample csv with unique record ID for isolation
    csv_file = tmp_path / "test_records.csv"
    csv_file.write_text(
        "record_id,document_id,document_type,language,state,district,tehsil,village,owner_name,parent_name,khata_number,khasra_gata_number,plot_number,area_value,area_unit,land_category,crop_type,record_year,image_quality,writing_type,extraction_confidence,validation_status,conflict_type,ground_truth_text\n"
        "LR99999,DOC99999,RoR,Hindi,Bihar,Gaya,Sadar,Tekari,Ramesh Kumar,Suresh Kumar,1234,5678,P-1,2.5,acre,Agricultural,Wheat,2010,High,Handwritten,0.95,Valid,None,Sample text\n"
    )

    total, inserted, skipped = seed_records_from_csv(csv_path=csv_file, session=db_session)
    assert total == 1
    assert inserted == 1
    assert skipped == 0

    # Seed again should skip duplicate
    total2, inserted2, skipped2 = seed_records_from_csv(csv_path=csv_file, session=db_session)
    assert total2 == 1
    assert inserted2 == 0
    assert skipped2 == 1
