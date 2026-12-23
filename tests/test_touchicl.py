import unittest
from fractions import Fraction as F

from touchicl.core import (attention_mass, boundaries_fixed,
                           boundaries_phases, budget_census, execution,
                           library_average, library_novelty_average,
                           runs_of, trace_policy)


class TestTracePolicy(unittest.TestCase):
    def test_ccc_error_equals_full_error(self):
        # Keeping every observed transition reconstructs the observed
        # trace exactly, so CCC and full have identical error vs truth.
        for stay in [F(1, 2), F(3, 4), F(9, 10)]:
            for noise in [F(0), F(1, 10), F(1, 5)]:
                _, err_full = trace_policy(12, stay, noise, "full")
                _, err_ccc = trace_policy(12, stay, noise, "ccc")
                self.assertEqual(err_full, err_ccc)

    def test_ccc_tokens_no_noise_closed_form(self):
        # No noise: tokens = 1 + (T-1)(1-stay), error 0.
        for stay in [F(1, 2), F(3, 4), F(9, 10)]:
            tok, err = trace_policy(12, stay, F(0), "ccc")
            self.assertEqual(tok, 1 + 11 * (1 - stay))
            self.assertEqual(err, F(0))

    def test_full_tokens_and_error(self):
        tok, err = trace_policy(12, F(3, 4), F(1, 10), "full")
        self.assertEqual(tok, F(12))
        # E|obs-true| per step: conditional on a flip, distances from
        # levels 0/1/2 average 3/2, 1, 3/2, i.e. 4/3 overall, so
        # per-step err = noise * 4/3.
        self.assertEqual(err, 12 * F(1, 10) * F(4, 3))

    def test_noise_inflates_ccc_tokens(self):
        toks = [trace_policy(12, F(9, 10), n, "ccc")[0]
                for n in [F(0), F(1, 20), F(1, 10), F(1, 5)]]
        self.assertTrue(all(a < b for a, b in zip(toks, toks[1:])))

    def test_median_uses_fewer_tokens_than_ccc_under_noise(self):
        tok_ccc, _ = trace_policy(12, F(9, 10), F(1, 5), "ccc")
        tok_med, err_med = trace_policy(12, F(9, 10), F(1, 5), "median")
        _, err_full = trace_policy(12, F(9, 10), F(1, 5), "full")
        self.assertLess(tok_med, tok_ccc)
        self.assertLess(err_med, err_full)

    def test_stride2_tokens(self):
        tok, _ = trace_policy(12, F(3, 4), F(0), "stride2")
        self.assertEqual(tok, F(6))

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            trace_policy(12, F(1, 2), F(0), "bogus")


class TestBudgetCensus(unittest.TestCase):
    def test_ordering_of_policies(self):
        t = budget_census(9, F(3, 4), 3)
        self.assertLessEqual(t["optimal"], t["longest"])
        self.assertLess(t["longest"], t["first"])
        self.assertLess(t["first"], t["stride"])

    def test_fits_probability_increases_with_stay_and_budget(self):
        self.assertLess(budget_census(9, F(1, 2), 3)["fits"],
                        budget_census(9, F(9, 10), 3)["fits"])
        self.assertLess(budget_census(9, F(3, 4), 2)["fits"],
                        budget_census(9, F(3, 4), 4)["fits"])

    def test_segments_closed_form(self):
        t = budget_census(9, F(3, 4), 3)
        self.assertEqual(t["segments"], 1 + 8 * F(1, 4))

    def test_runs_of(self):
        self.assertEqual(runs_of((0, 0, 1, 1, 1, 2)),
                         [(0, 2, 0), (2, 3, 1), (5, 1, 2)])


class TestAttention(unittest.TestCase):
    def test_attention_mass(self):
        self.assertEqual(attention_mass(4, 116, F(1, 4)), F(4, 33))
        self.assertLess(attention_mass(4, 116, F(1)),
                        attention_mass(4, 29, F(1)))
        self.assertEqual(attention_mass(4, 0, F(1)), F(1))


class TestExecution(unittest.TestCase):
    def test_perfect_monitor_makes_chunk_size_irrelevant(self):
        qs = [F(1, 20)] * 16
        results = [execution(qs, boundaries_fixed(16, h), F(1), F(0),
                             F(9, 10), 2)[0] for h in [1, 2, 4, 8, 16]]
        self.assertTrue(all(r == results[0] for r in results))

    def test_no_monitor_long_chunk_collapses(self):
        qs = [F(1, 10)] * 16
        sc2, _ = execution(qs, boundaries_fixed(16, 2), F(0), F(0),
                           F(9, 10), 2)
        sc16, _ = execution(qs, boundaries_fixed(16, 16), F(0), F(0),
                            F(9, 10), 2)
        self.assertGreater(sc2 - sc16, F(1, 2))

    def test_false_alarms_cost_success(self):
        qs = [F(1, 50)] * 16
        sc_clean, _ = execution(qs, boundaries_fixed(16, 8), F(9, 10),
                                F(0), F(9, 10), 2)
        sc_noisy, _ = execution(qs, boundaries_fixed(16, 8), F(9, 10),
                                F(1, 10), F(9, 10), 2)
        self.assertGreater(sc_clean - sc_noisy, F(1, 10))

    def test_monitor_rescues_long_chunk(self):
        qs = [F(1, 20)] * 16
        sc_off, _ = execution(qs, boundaries_fixed(16, 8), F(0), F(0),
                              F(9, 10), 2)
        sc_on, cc_on = execution(qs, boundaries_fixed(16, 8), F(9, 10),
                                 F(1, 50), F(9, 10), 2)
        self.assertGreater(sc_on, sc_off)
        self.assertLess(cc_on, F(6))

    def test_adaptive_granularity_saves_calls(self):
        qs = [F(1, 100)] * 8 + [F(1, 10)] * 8
        sc_fixed, cc_fixed = execution(qs, boundaries_fixed(16, 2),
                                       F(1, 2), F(1, 50), F(9, 10), 2)
        sc_adapt, cc_adapt = execution(
            qs, boundaries_phases([(8, 8), (8, 2)]),
            F(1, 2), F(1, 50), F(9, 10), 2)
        self.assertLess(cc_adapt, cc_fixed * F(3, 4))
        self.assertGreater(sc_adapt, sc_fixed - F(1, 50))

    def test_no_anomaly_no_false_alarm_always_succeeds(self):
        sc, cc = execution([F(0)] * 16, boundaries_fixed(16, 4),
                           F(1, 2), F(0), F(9, 10), 2)
        self.assertEqual(sc, F(1))
        self.assertEqual(cc, F(4))


class TestLibrary(unittest.TestCase):
    def test_library_beats_no_library_when_types_repeat(self):
        v = library_average(8, 20, F(19, 20), F(1, 2), F(1, 10), F(0))
        self.assertGreater(v, F(3, 5))

    def test_more_types_dilute_library(self):
        vals = [library_average(m, 20, F(19, 20), F(1, 2), F(1, 10), F(0))
                for m in [2, 8, 64]]
        self.assertTrue(vals[0] > vals[1] > vals[2] > F(1, 2))

    def test_poisoning_hurts(self):
        clean = library_average(8, 20, F(19, 20), F(1, 2), F(1, 10), F(0))
        poisoned = library_average(8, 20, F(19, 20), F(1, 2), F(1, 10),
                                   F(1, 4))
        self.assertLess(poisoned, clean)

    def test_full_novelty_equals_probing(self):
        v = library_novelty_average(8, 20, F(1), F(19, 20), F(1, 2))
        self.assertEqual(v, F(1, 2))

    def test_novelty_erodes_library(self):
        vals = [library_novelty_average(8, 20, nu, F(19, 20), F(1, 2))
                for nu in [F(0), F(1, 2), F(1)]]
        self.assertTrue(vals[0] > vals[1] > vals[2])

    def test_single_episode_is_probing(self):
        v = library_average(8, 1, F(19, 20), F(1, 2), F(1, 10), F(0))
        self.assertEqual(v, F(1, 2))


if __name__ == "__main__":
    unittest.main()
