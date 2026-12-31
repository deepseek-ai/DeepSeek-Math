import unittest

from data_processing.answer_extraction import extract_math_answer
from eval.eval_script import eval_math
from eval.eval_utils import math_equal


class TestMathEqualTolerance(unittest.TestCase):
    def test_rejects_wrong_small_fractions(self):
        self.assertFalse(math_equal(r"\frac{449}{15625}", r"\frac{448}{15625}"))
        self.assertFalse(math_equal(r"\frac{447}{15625}", r"\frac{448}{15625}"))
        self.assertFalse(math_equal(r"\frac{2}{1004}", r"\frac{2}{1005}"))
        self.assertTrue(math_equal(r"\frac{448}{15625}", r"\frac{448}{15625}"))

    def test_rejects_small_wrong_decimals(self):
        self.assertFalse(math_equal("1e-6", "5e-7"))
        self.assertFalse(math_equal("0.0287", "0.028672"))

    def test_accepts_decimal_approximations(self):
        self.assertTrue(math_equal("0.33333", r"\frac{1}{3}"))
        self.assertTrue(math_equal("0.70710678", r"\frac{\sqrt{2}}{2}"))

    def test_large_integers_compare_exactly(self):
        self.assertFalse(math_equal("1000001", "1000000"))
        self.assertTrue(math_equal("1,000,000", "1000000"))

    def test_eval_math_issue_repro(self):
        q = "Find the probability."
        gold = extract_math_answer(q, r"Thus the answer is $\boxed{\frac{448}{15625}}$.", "cot")

        def grade(ans):
            pred = extract_math_answer(q, f"The answer is $\\boxed{{{ans}}}$", "math")
            return eval_math({"prediction": pred, "answer": gold})

        self.assertFalse(grade(r"\frac{449}{15625}"))
        self.assertFalse(grade(r"\frac{447}{15625}"))
        self.assertTrue(grade(r"\frac{448}{15625}"))
        self.assertFalse(grade(r"\frac{1}{2}"))
        self.assertFalse(eval_math({"prediction": "1e-6", "answer": "5e-7"}))
        self.assertFalse(eval_math({"prediction": "1000001", "answer": "1000000"}))


if __name__ == "__main__":
    unittest.main()
