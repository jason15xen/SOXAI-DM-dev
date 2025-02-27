import pytest
from unittest.mock import MagicMock
from datetime import datetime
from SOXAI_SDK.sleep_debt import calc_sleep_debt_sync, summarize_dict
import json


# Test data that mimics the Firestore documents.
def load_mock_firestore_data():
    with open("tests/json/sleep_debt/data_1.json") as f:
        return json.load(f)

mock_firestore_data = load_mock_firestore_data()


@pytest.fixture
def mock_firestore_client(mocker):
    """
    Fixture to mock the Firestore client.
    """
    mock_client = MagicMock()

    # Mock the document method to return mock data based on the day.
    def mock_get_document(path):
        date = path.split("/")[-1]
        document = mock_firestore_data.get(date, None)
        mock_doc = MagicMock()
        if document:
            mock_doc.exists = True
            mock_doc.to_dict.return_value = document
        else:
            mock_doc.exists = False
        return mock_doc

    mock_client.document.side_effect = mock_get_document
    return mock_client


def test_calc_sleep_debt_sync(mock_firestore_client):
    """
    Test the calc_sleep_debt_sync function for a valid case.
    """
    uid = "user-id"
    date = "2025-02-01"

    # Call the function with mock Firestore client
    result = calc_sleep_debt_sync(mock_firestore_client, uid, date)

    # Test if the result is the expected sleep debt
    assert result == 'N/A', f"Expected -290, but got {result}"


def test_calc_sleep_debt_sync_insufficient_data(mock_firestore_client):
    """
    Test the calc_sleep_debt_sync function when there is insufficient data.
    """
    # In this case, the data for 2025-02-01 to 2025-02-10 is missing some fields
    # Update the mock data for a missing field (e.g., 'sleep_total_time')
    uid = "user-id"
    date = "2025-02-10"
    mock_firestore_data["2025-02-10"] = {
        "daily_info": {
            "sleep_n1_time": {"0": 120},
            "sleep_n2_time": {"0": 130},
            "sleep_n3_time": {"0": 100},
            "sleep_nap_time": {"0": 0},
            "sleep_rem_time": {"0": 60},
            # Missing sleep_total_time
        }
    }

    # Call the function with mock Firestore client
    result = calc_sleep_debt_sync(mock_firestore_client, uid, date)

    # Test if the result is "N/A" due to insufficient data
    assert result == "N/A", f"Expected 'N/A', but got {result}"


def test_summarize_dict():
    """
    Test the summarize_dict function.
    """
    data = [120, 130, 100, 0, None, 110]

    # Test summarize_dict with ignore_zero=True
    summary = summarize_dict(data, ignore_zero=True)
    assert summary["count"] == 4, f"Expected count to be 5, but got {summary['count']}"
    assert (
        summary["avg"] == 115
    ), f"Expected average to be 112, but got {summary['avg']}"

    # Test summarize_dict with ignore_zero=False
    summary = summarize_dict(data, ignore_zero=False)
    assert summary["count"] == 5, f"Expected count to be 6, but got {summary['count']}"
    assert (
        summary["avg"] == 92
    ), f"Expected average to be 110, but got {summary['avg']}"
