"""Unit tests for entity extraction, confidence scoring and validation flagging."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from kaithi_drishyam.database.models import Base
from kaithi_drishyam.extraction.extractor import LandRecordExtractor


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


def test_extract_from_pipe_delimited_text(db_session):
    extractor = LandRecordExtractor(confidence_threshold=0.80)
    raw_text = (
        "Owner: Priya Mishra | Parent: Rekha Sahu | Khata: 70854 | "
        "Khasra/Gata: 9273 | Plot: P-326989 | Area: 3.77 hectare | "
        "Village: Atawa Nagar | Tehsil: West | District: Bhagalpur | "
        "State: Bihar | Land Category: Government"
    )

    result = extractor.extract_from_text(raw_text, ocr_confidence=0.90, session=db_session)
    rec = result.record

    assert rec.owner_name == "Priya Mishra"
    assert rec.parent_name == "Rekha Sahu"
    assert rec.khata_number == "70854"
    assert rec.khasra_gata_number == "9273"
    assert rec.plot_number == "P-326989"
    assert rec.area_value == 3.77
    assert rec.area_unit == "hectare"
    assert rec.village == "Atawa Nagar"
    assert rec.district == "Bhagalpur"
    assert rec.state == "Bihar"
    assert result.validation_status == "Valid"
    assert result.needs_human_review is False


def test_extract_hindi_revenue_terms(db_session):
    extractor = LandRecordExtractor(confidence_threshold=0.80)
    hindi_text = (
        "मौजा: रामपुर\n"
        "खाता संख्या: 4521\n"
        "खेसरा: 890\n"
        "रैयत: रामेश्वर सिंह\n"
        "पिता: जगन्नाथ सिंह\n"
        "रकबा: 5.25 acre\n"
        "जिला: पटना\n"
        "अंचल: दानापुर\n"
    )

    result = extractor.extract_from_text(hindi_text, ocr_confidence=0.88, session=db_session)
    rec = result.record

    assert rec.village == "रामपुर"
    assert rec.khata_number == "4521"
    assert rec.khasra_gata_number == "890"
    assert rec.owner_name == "रामेश्वर सिंह"
    assert rec.parent_name == "जगन्नाथ सिंह"
    assert rec.area_value == 5.25
    assert rec.district == "पटना"
    assert rec.tehsil == "दानापुर"
    assert result.validation_status == "Valid"


def test_low_confidence_flags_human_review(db_session):
    extractor = LandRecordExtractor(confidence_threshold=0.80)
    degraded_text = "खाता: 123 | अस्पष्ट लिखावट"

    result = extractor.extract_from_text(
        degraded_text,
        ocr_confidence=0.40,
        image_quality="Blurred",
        session=db_session,
    )

    assert result.validation_status == "Needs Review"
    assert result.needs_human_review is True
    assert any("degraded image quality" in r.lower() or "low extraction confidence" in r.lower() for r in result.review_reasons)
