"""
Tests for user-specified sleep window feature (Issue #226).

Covers:
- select_main_sleep_cluster: correct cluster promoted when user window overlaps
- nap preservation: non-main clusters still appear in nap_data
- no regression: behaviour unchanged when user_input is None
- full pipeline via data_process with user_input
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import pytest

from SOXAI_SDK.sleep_model import SleepModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_df(start="2024-01-01 22:00:00+09:00", periods=120, freq="1min"):
    """Return a minimal DataFrame with a 'time' column of tz-aware timestamps."""
    times = pd.date_range(start=start, periods=periods, freq=freq, tz="Asia/Tokyo")
    return pd.DataFrame({"time": times})


def _make_clusters(df, windows):
    """
    Build fake cluster list [[start_idx, end_idx, sleep_min], ...].
    `windows` is a list of (start_idx, end_idx) tuples.
    Clusters are sorted by descending duration (as SleepModel does).
    """
    clusters = []
    for s, e in windows:
        duration = (e - s) * 1  # sample_interval_RNN = 1 min
        clusters.append([s, e, duration])
    return sorted(clusters, key=lambda x: x[1] - x[0], reverse=True)


# ---------------------------------------------------------------------------
# Unit tests for select_main_sleep_cluster
# ---------------------------------------------------------------------------

class TestSelectMainSleepCluster:

    def test_no_user_window_returns_original_order(self):
        """Without user_sleep_window the longest cluster stays first."""
        model = SleepModel(sleep_latency=10, user_sleep_window=None)
        df = _make_df()
        # longest: 0-90, shorter: 100-110
        clusters = _make_clusters(df, [(0, 90), (100, 110)])
        result = model.select_main_sleep_cluster(clusters, df)
        assert result[0][0] == 0  # longest still first

    def test_user_window_promotes_overlapping_cluster(self):
        """The cluster overlapping user window is promoted to index 0."""
        # Two clusters: 0–30 min (long) and 60–90 min (also long)
        # User specifies the second cluster's window
        model = SleepModel(
            sleep_latency=10,
            user_sleep_window={
                "sleep_start": "2024-01-01T22:59:00+09:00",
                "sleep_end":   "2024-01-02T00:30:00+09:00",
            },
        )
        df = _make_df(start="2024-01-01 22:00:00+09:00", periods=120)
        # cluster A: idx 0-29  → 22:00–22:29
        # cluster B: idx 60-89 → 23:00–23:29  ← overlaps user window
        clusters = _make_clusters(df, [(0, 29), (60, 89)])
        result = model.select_main_sleep_cluster(clusters, df)
        assert result[0][0] == 60, "Cluster B (overlapping user window) should be promoted"

    def test_nap_clusters_preserved_after_promotion(self):
        """All non-main clusters remain in the list."""
        model = SleepModel(
            sleep_latency=10,
            user_sleep_window={
                "sleep_start": "2024-01-01T22:59:00+09:00",
                "sleep_end":   "2024-01-02T00:30:00+09:00",
            },
        )
        df = _make_df(start="2024-01-01 22:00:00+09:00", periods=120)
        clusters = _make_clusters(df, [(0, 29), (60, 89), (100, 110)])
        result = model.select_main_sleep_cluster(clusters, df)
        assert len(result) == 3, "All clusters must be present after re-ordering"

    def test_user_window_no_match_falls_back_to_first(self):
        """If no cluster overlaps the user window, the original order is kept."""
        model = SleepModel(
            sleep_latency=10,
            user_sleep_window={
                # window far outside both clusters
                "sleep_start": "2024-01-02T10:00:00+09:00",
                "sleep_end":   "2024-01-02T11:00:00+09:00",
            },
        )
        df = _make_df(start="2024-01-01 22:00:00+09:00", periods=120)
        clusters = _make_clusters(df, [(0, 29), (60, 89)])
        result = model.select_main_sleep_cluster(clusters, df)
        # No overlap → best overlap is 0 for all → first cluster unchanged
        assert result[0][0] == clusters[0][0]

    def test_timezone_naive_df_with_tz_aware_user_window(self):
        """Timezone mismatch is handled gracefully (no exception)."""
        model = SleepModel(
            sleep_latency=10,
            user_sleep_window={
                "sleep_start": "2024-01-01T22:00:00+09:00",
                "sleep_end":   "2024-01-02T06:00:00+09:00",
            },
        )
        # tz-naive df
        times = pd.date_range("2024-01-01 22:00:00", periods=60, freq="1min")
        df = pd.DataFrame({"time": times})
        clusters = _make_clusters(df, [(0, 30), (40, 55)])
        result = model.select_main_sleep_cluster(clusters, df)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Integration test via data_process
# ---------------------------------------------------------------------------

class TestDataProcessUserInput:

    def _load_case1(self):
        import pandas as pd
        df = pd.read_csv(
            os.path.join(os.path.dirname(__file__), "csv/sleep_staging/test_case_1/df_raw.csv")
        )
        return df.to_dict(orient="list")

    def test_no_user_input_backward_compatible(self):
        """data_process without user_input must not raise and must return expected keys."""
        from SOXAI_SDK.common import data_process
        ring_data = self._load_case1()
        result = data_process(ring_data, process_type="sleep")
        assert "daily_info" in result
        assert "sleep_start_time" in result["daily_info"]
        assert "sleep_nap_data" in result["daily_info"]

    def test_user_input_does_not_raise(self):
        """data_process with a valid user_input sleep window must not raise."""
        from SOXAI_SDK.common import data_process
        ring_data = self._load_case1()
        user_input = {
            "sleep_start": "2024-11-21T23:00:00+09:00",
            "sleep_end":   "2024-11-22T07:00:00+09:00",
        }
        result = data_process(ring_data, process_type="sleep", user_input=user_input)
        assert "daily_info" in result
        assert "detail" in result

    def test_user_input_nap_data_preserved(self):
        """Nap data must still be present in output when user_input is provided."""
        from SOXAI_SDK.common import data_process
        ring_data = self._load_case1()
        user_input = {
            "sleep_start": "2024-11-21T23:00:00+09:00",
            "sleep_end":   "2024-11-22T07:00:00+09:00",
        }
        result = data_process(ring_data, process_type="sleep", user_input=user_input)
        # sleep_nap_data must be a list (empty or populated, not missing)
        assert isinstance(result["daily_info"]["sleep_nap_data"], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
