"""Unit tests for database API endpoints and duplicate verification routes."""

import pytest
from fastapi.testclient import TestClient

from kaithi_drishyam.api.main import app
from kaithi_drishyam.database.seeder import seed_records_from_csv


@pytest.fixture
def client():
    return TestClient(app)


def test_api_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_api_seed_and_query_records(client):
    # Test seed endpoint
    seed_res = client.post("/api/v1/records/seed")
    assert seed_res.status_code == 200
    data = seed_res.json()
    assert data["status"] == "success"

    # Query records list
    list_res = client.get("/api/v1/records?limit=10")
    assert list_res.status_code == 200
    records = list_res.json()
    assert len(records) > 0
    first_record = records[0]
    assert "record_id" in first_record
    assert "owner_name" in first_record

    # Query review queue
    review_res = client.get("/api/v1/records/review-queue")
    assert review_res.status_code == 200
    review_list = review_res.json()
    assert all(r["validation_status"] == "Needs Review" for r in review_list)


def test_api_verify_duplicate(client):
    # Test duplicate check on seeded record
    dup_res = client.post(
        "/api/v1/records/verify-duplicate",
        json={"record_id": "LR000001"},
    )
    assert dup_res.status_code == 200
    res_data = dup_res.json()
    assert res_data["is_duplicate"] is True
    assert "already exists" in res_data["message"].lower()


def test_api_human_validation_update(client):
    val_res = client.put(
        "/api/v1/records/LR000001/validate",
        json={
            "validation_status": "Verified",
            "conflict_type": "None",
            "corrected_data": {"owner_name": "Priya Mishra (Verified)"},
        },
    )
    assert val_res.status_code == 200
    updated = val_res.json()
    assert updated["validation_status"] == "Verified"
    assert "Verified" in updated["owner_name"]
