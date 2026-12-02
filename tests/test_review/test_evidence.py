"""Tests for the evidence-pack signal helpers."""

import numpy as np

from autoencoder.review.evidence import _near_zero, _resolution, _sigfig


class TestSigfig:
    def test_merges_float32_neighbours(self):
        x = np.array([1.016, 1.0160001, 0.762, 0.76199996], dtype=np.float32)
        r = _sigfig(x)
        assert r[0] == r[1]
        assert r[2] == r[3]

    def test_keeps_zero_and_nan(self):
        r = _sigfig(np.array([0.0, np.nan, -2.5]))
        assert r[0] == 0.0 and np.isnan(r[1]) and r[2] == -2.5


class TestResolution:
    def test_two_level_flicker_with_float_noise(self):
        rng = np.random.default_rng(0)
        levels = np.array([0.762, 1.016, 1.27], dtype=np.float32)
        x = levels[rng.integers(0, 3, 10_000)].astype(float)
        x += rng.choice([0.0, 6e-8, -6e-8], x.size)  # float32 storage noise
        assert np.isclose(_resolution(x), 0.254, rtol=1e-4)

    def test_whole_percent_with_rare_interpolated_values(self):
        rng = np.random.default_rng(1)
        x = np.where(rng.random(10_000) < 0.9, rng.choice([91.0, 92.0], 10_000), rng.uniform(90, 93, 10_000))
        assert _resolution(x) == 1.0

    def test_many_levels_each_under_one_percent(self):
        # Whole volts over ~40 levels, plus interpolated readings between them.
        rng = np.random.default_rng(2)
        whole = np.round(rng.normal(4237, 8, 50_000))
        interp = rng.uniform(4220, 4255, 50_000)
        x = np.where(rng.random(50_000) < 0.3, whole, interp)
        assert _resolution(x) == 1.0

    def test_analogue_signal_gives_zero(self):
        x = np.random.default_rng(3).normal(300, 5, 50_000)
        assert _resolution(x) == 0.0

    def test_empty(self):
        assert _resolution(np.array([np.nan])) == 0.0


class TestNearZero:
    def test_closed_valve(self):
        assert _near_zero(0.13, -2.0, 92.0)

    def test_normal_baseline(self):
        assert not _near_zero(300.0, 280.0, 400.0)

    def test_nan_range(self):
        assert not _near_zero(0.1, np.nan, np.nan)
