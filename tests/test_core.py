"""Focused regression tests for the defects corrected in this revision."""
import unittest
from unittest.mock import patch
import numpy as np
import failure_hunter_core as fh


class SimulatorRegressionTests(unittest.TestCase):
    def test_distance_is_to_finite_whole_route(self):
        points = np.array([[200, 0], [450, 150], [450, 350], [400, 345], [200, 150]])
        np.testing.assert_allclose(fh.route_distance(points), [0, 50, np.sqrt(5000), 45, 150])
        # A point beyond the end of a single leg cannot have zero segment distance.
        self.assertEqual(fh.route_distance([[450, 0]], np.array([[0, 0], [400, 0]]))[0], 50)

    def test_inclusive_boundaries_and_overlapping_violations(self):
        margins, flags, fail, minimum, dominant = fh.requirement_outcomes(
            np.array([50, 51, 60]), np.array([.15, .14, .10]), np.array([230, 231, 240]))
        np.testing.assert_array_equal(flags, [[False, False, False], [True, True, True], [True, True, True]])
        np.testing.assert_array_equal(fail, [False, True, True])
        self.assertEqual(minimum[0], 0)
        self.assertEqual(dominant[0], -1)
        np.testing.assert_array_equal(minimum, margins.min(axis=1))

    def test_hold_latches_despite_noisy_estimate(self):
        x = [7.56014583987811, 331.29836588641456, 3.4957613902231524,
             4.145726168347118, -5.601855314507766, 26.723661136493142,
             56.96506927781217, .9596289899897004, .9256651797564879]
        r = fh.simulate(x, record=True, purpose="regression")
        holds = np.flatnonzero(r["holding_trace"][0])
        self.assertGreater(len(holds), 0)
        first = holds[0]
        down = r["link_down_trace"][0]
        reconnect = np.flatnonzero(~down & (np.arange(len(down)) > first))[0]
        self.assertTrue(r["holding_trace"][0, first:reconnect].all())
        self.assertFalse(r["moving_trace"][0, first:reconnect].any())
        self.assertTrue((r["leg_trace"][0, first:reconnect] == 1).all())
        np.testing.assert_allclose(r["path"][0, first + 1:reconnect + 1],
                                   np.tile(r["path"][0, first], (reconnect - first, 1)))
        self.assertEqual(r["hold_time"][0], len(holds) * fh.DT)

    def test_energy_time_and_all_recorded_positions_agree(self):
        x = [0, 0, 0, 0, 0, 0, 0, 0, 1]
        r = fh.simulate(x, record=True, purpose="regression")
        self.assertLess(r["time"][0], fh.HORIZON)
        self.assertAlmostEqual(r["reserve"][0], 1 - r["time"][0] / fh.ENDURANCE, places=12)
        self.assertEqual(r["path"].shape, (1, 601, 2))
        self.assertAlmostEqual(r["max_xte"][0], fh.route_distance(r["path"][0]).max(), places=12)
        self.assertEqual(r["hold_time"][0], 0)

    def test_batching_does_not_change_scenarios(self):
        x = fh.random_scenarios(3, np.random.default_rng(12))
        batch = fh.simulate(x, purpose="regression")
        singles = [fh.simulate(row, purpose="regression") for row in x]
        for key in fh.ARRAY_KEYS:
            np.testing.assert_allclose(batch[key], np.concatenate([r[key] for r in singles]), rtol=0, atol=1e-12)


class SearchRegressionTests(unittest.TestCase):
    def test_encoding_and_parent_immutability(self):
        zeros, ones = np.zeros(108, dtype=int), np.ones(108, dtype=int)
        decoded = fh.decode(np.array([zeros, ones]))
        np.testing.assert_array_equal(decoded[0], fh.LOW)
        np.testing.assert_allclose(decoded[1], fh.LOW + (4095 / 4096) * (fh.HIGH - fh.LOW))
        a, b = fh.crossover(zeros, ones, 1.0, np.random.default_rng(9))
        self.assertTrue(np.any(a != zeros))
        self.assertTrue(np.any(b != ones))
        np.testing.assert_array_equal(zeros, np.zeros(108))
        np.testing.assert_array_equal(ones, np.ones(108))

    def test_actual_simulator_budget_without_replay(self):
        original = fh.simulate
        rows, calls = [], []
        def counted(X, **kwargs):
            rows.append(len(np.atleast_2d(X)))
            calls.append(kwargs.get("purpose"))
            return original(X, **kwargs)
        with patch.object(fh, "simulate", counted):
            bits, x, r = fh.hunt_ga_sim(1, purpose="regression_budget")
        self.assertEqual(sum(rows), 1000)
        self.assertEqual(len(calls), 20)
        self.assertEqual(len(bits), 1000)
        self.assertEqual(r["accounting"]["simulator_evaluations"], 1000)
        self.assertEqual(len(r["margin"]), 1000)
        with self.assertRaises(ValueError):
            fh.hunt_ga_sim(1, n_pop=50, n_gen=21)

    def test_exact_dedup_and_outcome_bins_are_different_measures(self):
        bits = np.array([[0, 0], [0, 0], [0, 1], [1, 0], [1, 1]], dtype=int)
        fail = np.array([True, True, True, False, True])
        np.testing.assert_array_equal(fh.distinct_failures(bits, fail), [1, 1, 2, 2, 3])
        r = {"max_xte": np.array([51., 51., 51.01, 1., 51.02]),
             "reserve": np.array([.8] * 5), "time": np.array([150.] * 5),
             "hold_time": np.zeros(5), "violations": np.array([[True, False, False]] * 5)}
        keep = fh.exact_failure_mask(bits, fail)
        self.assertEqual(keep.sum(), 3)
        self.assertEqual(fh.behavior_bin_count(r, keep), 1)


if __name__ == "__main__":
    unittest.main()
