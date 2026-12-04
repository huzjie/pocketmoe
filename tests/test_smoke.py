"""A small, fast suite. `pocketmoe doctor` is the real gate; this file exists so that a
plain `python -m unittest` catches import-level breakage in CI."""
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pocketmoe.core.devices import get as get_device          # noqa: E402
from pocketmoe.core.memory import plan                        # noqa: E402
from pocketmoe.core.roofline import decode_step, hit_rate_for_target  # noqa: E402
from pocketmoe.core.spec import MINICPM5_15B_A25B as SPEC     # noqa: E402
from pocketmoe.eval.metrics import pass_at_k                  # noqa: E402
from pocketmoe.spec.decode import SpeculativeDecoder, plain_greedy  # noqa: E402
from pocketmoe.spec.mock import MarkovTarget, NGramDraft      # noqa: E402


class TestAccounting(unittest.TestCase):
    def test_parameter_reconstruction(self):
        self.assertAlmostEqual(SPEC.reconstructed_total() / 1e9, 14.77, delta=0.05)
        self.assertAlmostEqual(SPEC.active_params_per_token() / 1e9, 2.27, delta=0.05)

    def test_roofline_ceiling(self):
        from pocketmoe.core.devices import unlimited
        st = decode_step(SPEC, "q4_k_m", unlimited(get_device("iphone18promax")),
                         hit_rate=1.0, ctx=512, kv_bits=8)
        self.assertAlmostEqual(st.tok_per_s, 52.0, delta=2.0)
        self.assertEqual(st.bound, "compute")

    def test_hit_rate_inversion_is_monotone(self):
        dev = get_device("iphone18promax")
        a = hit_rate_for_target(SPEC, "q4_k_m", dev, 20.0, ctx=8192)
        b = hit_rate_for_target(SPEC, "q4_k_m", dev, 30.0, ctx=8192)
        self.assertLess(a, b)


class TestBudget(unittest.TestCase):
    def test_three_gib_fits(self):
        p = plan(SPEC, "q4_k_m", get_device("iphone18promax"), ctx=8192, kv_bits=8)
        self.assertTrue(p.fits)
        self.assertEqual(p.total_experts, 4320)
        self.assertAlmostEqual(p.residency, 0.22, delta=0.02)

    def test_long_context_does_not_fit(self):
        p = plan(SPEC, "fp16", get_device("iphone18promax"), ctx=524288, kv_bits=16)
        self.assertFalse(p.fits)


class TestDecode(unittest.TestCase):
    def test_speculative_matches_greedy(self):
        target = MarkovTarget(vocab=64, order=2, seed=1)
        draft = NGramDraft(target, skill=0.9)
        prompt = [3, 11, 29]
        ref, _ = plain_greedy(target, prompt, 16)
        got = SpeculativeDecoder(target, draft, k=3, mode="greedy").generate(prompt, 16)
        self.assertEqual(ref, got.tokens)


class TestMetrics(unittest.TestCase):
    def test_pass_at_k_bounds(self):
        self.assertEqual(pass_at_k(4, 4, 1), 1.0)
        self.assertEqual(pass_at_k(4, 0, 4), 0.0)


class TestCli(unittest.TestCase):
    def test_json_plan(self):
        out = subprocess.check_output(
            [sys.executable, "-m", "pocketmoe", "plan", "--json"],
            cwd=ROOT, stderr=subprocess.DEVNULL)
        payload = json.loads(out.decode())
        self.assertIn("plan", payload)
        self.assertIn("tok_per_s", payload["decode"])


if __name__ == "__main__":
    unittest.main()
