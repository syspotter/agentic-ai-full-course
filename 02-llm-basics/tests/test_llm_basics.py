import os, random, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llm_basics import *


class TemperatureTests(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        for t in (0.2, 1, 2):
            self.assertAlmostEqual(sum(probabilities(SCORES, t).values()), 1.0)

    def test_low_temperature_is_focused(self):
        self.assertGreater(probabilities(SCORES, 0.2)["Paris"], 0.999)

    def test_video_numbers(self):
        self.assertEqual(round(probabilities(SCORES, 1)["Paris"], 2), 0.89)
        self.assertEqual(round(probabilities(SCORES, 2)["Paris"], 2), 0.60)

    def test_higher_temperature_flattens(self):
        p = [probabilities(SCORES, t)["Paris"] for t in (0.2, 1, 2)]
        self.assertTrue(p[0] > p[1] > p[2])

    def test_sampling_is_repeatable_with_a_seed_and_varies_at_high_temperature(self):
        a = [sample(SCORES, 2, r) for r in [random.Random(3)] for _ in range(10)]
        b = [sample(SCORES, 2, r) for r in [random.Random(3)] for _ in range(10)]
        self.assertEqual(a, b)
        rng = random.Random(1)
        self.assertGreater(len({sample(SCORES, 2, rng) for _ in range(200)}), 1)
        rng = random.Random(1)
        self.assertEqual({sample(SCORES, 0.2, rng) for _ in range(200)}, {"Paris"})


class TokenTests(unittest.TestCase):
    def test_estimate(self):
        self.assertEqual(estimate_tokens("a" * 400), 100)
        self.assertEqual(estimate_tokens(""), 1)

    def test_output_costs_more_per_token(self):
        self.assertGreater(cost(0, 1000), cost(1000, 0))
        self.assertAlmostEqual(cost(1_000_000, 0), 3.0)


class StatelessTests(unittest.TestCase):
    def test_forgets_without_history(self):
        self.assertEqual(toy_llm([{"role": "user", "content": "What is my name?"}]), "I don't know your name.")

    def test_remembers_when_history_is_sent(self):
        h = [{"role": "user", "content": "My name is Asha"}, {"role": "user", "content": "What is my name?"}]
        self.assertEqual(toy_llm(h), "Your name is Asha.")

    def test_input_grows_every_call(self):
        sent = input_tokens_per_call(10, 1000)
        self.assertEqual(sent[0], 1000)
        self.assertEqual(sent[-1], 10000)
        self.assertEqual(sum(sent), 55000)


if __name__ == "__main__":
    unittest.main()
