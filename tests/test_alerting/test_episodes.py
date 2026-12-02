"""Tests for episode extraction from an alert-level timeline."""

import numpy as np
import pandas as pd
import pytest

from autoencoder.alerting.episodes import (
    calibrate_cusum_h,
    extract_cusum_events,
    extract_episodes,
    extract_nongreen_events,
)


class TestExtractEpisodes:
    def test_no_episodes_when_all_green(self):
        levels = ["green"] * 5
        starts = list(range(5))
        ends = list(range(1, 6))
        assert extract_episodes(levels, starts, ends) == []

    def test_single_episode(self):
        levels = ["green", "yellow", "yellow", "green"]
        starts = [0, 1, 2, 3]
        ends = [1, 2, 3, 4]
        episodes = extract_episodes(levels, starts, ends)
        assert len(episodes) == 1
        ep = episodes[0]
        assert ep.start_window_idx == 1
        assert ep.end_window_idx == 2
        assert ep.start == 1
        assert ep.end == 3
        assert ep.peak_level == "yellow"
        assert ep.n_windows == 2

    def test_peak_level_picks_most_severe(self):
        levels = ["yellow", "red", "yellow"]
        starts = [0, 1, 2]
        ends = [1, 2, 3]
        episodes = extract_episodes(levels, starts, ends)
        assert len(episodes) == 1
        assert episodes[0].peak_level == "red"

    def test_multiple_separate_episodes(self):
        levels = ["red", "green", "yellow", "green", "red"]
        starts = list(range(5))
        ends = [s + 1 for s in starts]
        episodes = extract_episodes(levels, starts, ends)
        assert len(episodes) == 3
        assert [e.peak_level for e in episodes] == ["red", "yellow", "red"]
        assert [e.n_windows for e in episodes] == [1, 1, 1]

    def test_episode_covering_entire_timeline(self):
        # A slug/alert that never clears (n_edges=0 case upstream) still
        # yields exactly one episode spanning everything -- no special case.
        levels = ["red"] * 10
        starts = list(range(10))
        ends = [s + 1 for s in starts]
        episodes = extract_episodes(levels, starts, ends)
        assert len(episodes) == 1
        assert episodes[0].n_windows == 10
        assert episodes[0].start == 0
        assert episodes[0].end == 10

    def test_empty_input(self):
        assert extract_episodes([], [], []) == []

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            extract_episodes(["green", "red"], [0], [1])


def _windows(zones, ids=None, gap_after=None):
    """15-s rows, 30-min windows; gap_after: {window_id: extra Timedelta before the next window}."""
    ids = list(range(len(zones))) if ids is None else ids
    starts, t = [], pd.Timestamp("2026-01-01")
    for i in ids:
        starts.append(t)
        t += pd.Timedelta(minutes=30) + (gap_after or {}).get(i, pd.Timedelta(0))
    return pd.DataFrame({
        "window_id": ids,
        "window_start": starts,
        "window_end": [s + pd.Timedelta(minutes=29, seconds=45) for s in starts],
        "zone": zones,
        "anomaly_score": [float(i) for i in range(len(zones))],
        "top_sensors": [["a", "b"]] * len(zones),
    })


class TestExtractNongreenEvents:
    def test_no_events_when_all_green(self):
        assert extract_nongreen_events(_windows(["green"] * 4)).empty

    def test_blocks_of_consecutive_nongreen(self):
        events = extract_nongreen_events(_windows(["yellow", "red", "green", "yellow", None, "red"]))
        assert events["n_windows"].tolist() == [2, 1, 1]
        assert events["peak_zone"].tolist() == ["red", "yellow", "red"]
        assert events.loc[0, "n_yellow"] == 1 and events.loc[0, "n_red"] == 1

    def test_non_adjacent_window_ids_split_events(self):
        # Ids 3 and 7 are both non-green but the windows between them aren't in this split.
        events = extract_nongreen_events(_windows(["red", "red"], ids=[3, 7]))
        assert len(events) == 2

    def test_unsorted_input_is_ordered_by_window_id(self):
        events = extract_nongreen_events(_windows(["red", "yellow"], ids=[5, 4]))
        assert len(events) == 1
        assert (events.loc[0, "first_window_id"], events.loc[0, "last_window_id"]) == (4, 5)

    def test_time_gap_splits_adjacent_ids(self):
        w = _windows(["red", "red"], gap_after={0: pd.Timedelta(hours=6)})
        assert len(extract_nongreen_events(w, max_gap=pd.Timedelta(minutes=30))) == 2
        assert len(extract_nongreen_events(w, max_gap=None)) == 1


def _scored(scores, ids=None, gap_after=None):
    """Windows with scores; thresholds used below: green_yellow=1, yellow_red=e (cap = 1)."""
    w = _windows(["green"] * len(scores), ids=ids, gap_after=gap_after)
    w["anomaly_score"] = scores
    w["zone"] = ["red" if x >= np.e else "yellow" if x >= 1 else "green" for x in scores]
    return w


class TestExtractCusumEvents:
    def test_single_red_window_triggers_isolated_yellow_does_not(self):
        w = _scored([0.5, 10.0, 0.5, 0.5, 0.5, 1.2, 0.5])  # red at 1, mild yellow at 5
        events = extract_cusum_events(w, green_yellow=1.0, yellow_red=np.e, h=0.9)
        assert len(events) == 1
        assert (events.loc[0, "first_window_id"], events.loc[0, "last_window_id"]) == (1, 1)

    def test_sustained_mild_yellow_accumulates(self):
        w = _scored([0.9] + [1.3] * 5 + [0.5])  # log(1.3)=0.26/window -> crosses 0.9 at the 4th
        events = extract_cusum_events(w, green_yellow=1.0, yellow_red=np.e, h=0.9)
        assert len(events) == 1 and events.loc[0, "n_nongreen"] == 5

    def test_evidence_is_capped(self):
        # One huge spike can't hold an event open: cap=1, so 2 green windows at score 1/e bring S back to 0.
        w = _scored([1e6, 1 / np.e, 1 / np.e, 1.2, 1 / np.e])
        events = extract_cusum_events(w, green_yellow=1.0, yellow_red=np.e, h=0.9, merge_gap_windows=0)
        assert len(events) == 1 and events.loc[0, "last_window_id"] == 0

    def test_hysteresis_merges_close_events(self):
        w = _scored([10.0, 0.1, 10.0, 0.1, 0.1, 0.1, 10.0])
        assert len(extract_cusum_events(w, 1.0, np.e, h=0.9, merge_gap_windows=1)) == 2
        assert len(extract_cusum_events(w, 1.0, np.e, h=0.9, merge_gap_windows=3)) == 1

    def test_resets_across_id_and_time_gaps(self):
        w = _scored([1.5, 1.5], ids=[3, 7])  # 0.41 each: would cross 0.6 if accumulated
        assert extract_cusum_events(w, 1.0, np.e, h=0.6).empty
        w = _scored([1.5, 1.5], gap_after={0: pd.Timedelta(hours=6)})
        assert extract_cusum_events(w, 1.0, np.e, h=0.6, max_gap=pd.Timedelta(minutes=30)).empty
        assert len(extract_cusum_events(w, 1.0, np.e, h=0.6)) == 1


class TestCalibrateCusumH:
    def test_meets_budget_and_respects_floor(self):
        # 48 windows/day; three red spikes of different strength over 1 day.
        scores = [0.5] * 48
        scores[5], scores[20], scores[35] = 1.5, 2.0, 10.0
        w = _scored(scores)
        h, n = calibrate_cusum_h(w, 1.0, np.e, events_per_day=1, window_hours=0.5, min_red_windows=0.0)
        assert n <= 1 and h > np.log(2.0)
        h, n = calibrate_cusum_h(w, 1.0, np.e, events_per_day=100, window_hours=0.5, min_red_windows=0.25)
        assert h == pytest.approx(0.25)  # budget alone would allow ~0; floor holds it at 0.25 x cap


class TestCusumEventSplitting:
    def test_green_window_inside_event_splits_it(self):
        w = _scored([10.0, 10.0, 0.8, 10.0, 0.1])  # red, red, mild green, red
        merged = extract_cusum_events(w, 1.0, np.e, h=0.9, merge_gap_windows=2)
        split = extract_cusum_events(w, 1.0, np.e, h=0.9, split_on_green=True)
        assert len(merged) == 1
        assert split["n_windows"].tolist() == [2, 1]
        assert (split["n_nongreen"] == split["n_windows"]).all()

    def test_time_gap_between_windows_splits(self):
        w = _scored([10.0, 10.0, 10.0], gap_after={0: pd.Timedelta(minutes=1)})
        assert len(extract_cusum_events(w, 1.0, np.e, h=0.9)) == 1
        assert len(extract_cusum_events(w, 1.0, np.e, h=0.9, max_row_gap=pd.Timedelta(seconds=15))) == 2

    def test_time_gap_inside_window_splits(self):
        w = _scored([10.0, 10.0, 10.0])
        w["max_row_gap_s"] = [15.0, 15.0, 240.0]  # window 2 has a 4-min hole inside it
        events = extract_cusum_events(w, 1.0, np.e, h=0.9, max_row_gap=pd.Timedelta(seconds=15))
        assert [(r.first_window_id, r.last_window_id) for r in events.itertuples()] == [(0, 1), (2, 2)]
