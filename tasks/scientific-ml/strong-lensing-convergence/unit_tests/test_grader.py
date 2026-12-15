"""Unit tests for strong-lensing-convergence simulator, validator, and R^2 grader."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import grade  # noqa: E402
import metric  # noqa: E402
import simulator  # noqa: E402


def test_nfw_smooth_at_unit_radius() -> None:
    xs = np.array([0.998, 0.9995, 1.0, 1.0005, 1.002], dtype=np.float64)
    vals = simulator.nfw_f(xs)
    assert np.isfinite(vals).all()
    assert abs(vals[2] - 1.0) < 1e-12
    assert np.all(np.diff(vals) < 0.0)


def test_target_matches_judge_seed_order() -> None:
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    _, hx, hy, amp4, rs, _ = simulator.draw_lens_and_subhalos(rng1)
    y_judge = simulator.render_target_kappa(hx, hy, amp4, rs)
    assert y_judge.shape == (128, 128) and np.isfinite(y_judge).all()
    assert y_judge.min() >= 0.0
    p2, hx2, hy2, amp4_2, rs2, _ = simulator.draw_lens_and_subhalos(rng2)
    assert np.array_equal(hx, hx2) and np.array_equal(amp4, amp4_2) and len(p2) > 10


def test_metric_and_validation() -> None:
    rng = np.random.default_rng(7)
    n_l = 8
    maps = []
    for _ in range(n_l):
        _, hx, hy, amp4, rs, _ = simulator.draw_lens_and_subhalos(rng)
        maps.append(simulator.render_target_kappa(hx, hy, amp4, rs))
    truth = np.stack(maps, axis=0)
    mean_val = float(truth[:, simulator.ANNULUS_MASK].mean())
    const_pred = np.full_like(truth, mean_val)
    s_const = metric.summarize(truth, const_pred)
    s_perf = metric.summarize(truth, truth)
    assert abs(s_const["r2"]) < 1e-6
    assert abs(s_perf["r2"] - 1.0) < 1e-6

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        bad = td / "bad.npy"
        np.save(bad, np.zeros((4, 128, 128), dtype=np.float16))
        _, err = metric.validate_predictions(bad, expected_lenses=n_l)
        assert err is not None
        link = td / "link.npy"
        link.symlink_to(bad)
        _, err = metric.validate_predictions(link, expected_lenses=n_l)
        assert err is not None and "symbolic link" in err


def test_grade_hides_private() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        data = td / "data"
        data.mkdir()
        rng = np.random.default_rng(11)
        old_n = metric.N_LENSES
        try:
            metric.N_LENSES = 6
            maps = []
            for _ in range(6):
                _, hx, hy, amp4, rs, _ = simulator.draw_lens_and_subhalos(rng)
                maps.append(simulator.render_target_kappa(hx, hy, amp4, rs))
            truth_full = np.stack(maps, axis=0)
            np.save(data / "truth.npy", truth_full.reshape(6, -1)[:, simulator.ANNULUS_INDICES])
            (data / "parts.json").write_text(json.dumps(["public", "private"] * 3))
            pred = td / "kappa.npy"
            np.save(pred, truth_full.astype(np.float16))
            rep = grade.grade(pred, data)
            assert rep["valid"] is True
            assert rep["splits"]["public"]["r2"] > 0.99
            assert "private" not in grade.shown(rep).lower()
        finally:
            metric.N_LENSES = old_n


if __name__ == "__main__":
    test_nfw_smooth_at_unit_radius()
    test_target_matches_judge_seed_order()
    test_metric_and_validation()
    test_grade_hides_private()
    print("all unit tests passed")
