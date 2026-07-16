"""Calculator safety and correctness."""

import unittest

from agent_loop.tools import MAX_EXPONENT, build_default_registry, safe_eval


class SafeEvalTests(unittest.TestCase):
    def test_basic_arithmetic(self) -> None:
        self.assertEqual(safe_eval("2 + 3 * 4"), 14)
        self.assertEqual(safe_eval("(2 + 3) * 4"), 20)
        self.assertEqual(safe_eval("2 ** 10"), 1024)
        self.assertEqual(safe_eval("17 % 5"), 2)
        self.assertEqual(safe_eval("7 // 2"), 3)
        self.assertEqual(safe_eval("-5 + 2"), -3)

    def test_division_is_float(self) -> None:
        self.assertEqual(safe_eval("10 / 4"), 2.5)

    def test_rejects_dunder_import(self) -> None:
        with self.assertRaises(ValueError):
            safe_eval("__import__('os').system('ls')")

    def test_rejects_bare_name(self) -> None:
        with self.assertRaises(ValueError):
            safe_eval("x + 1")

    def test_rejects_function_call(self) -> None:
        with self.assertRaises(ValueError):
            safe_eval("abs(-1)")

    def test_rejects_attribute_access(self) -> None:
        with self.assertRaises(ValueError):
            safe_eval("(1).__class__")

    def test_rejects_boolean_literal(self) -> None:
        with self.assertRaises(ValueError):
            safe_eval("True + 1")

    def test_rejects_oversized_exponent(self) -> None:
        with self.assertRaises(ValueError):
            safe_eval(f"2 ** {MAX_EXPONENT + 1}")


class CalculatorDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_dispatch_returns_result(self) -> None:
        result = self.registry.dispatch("calculator", {"expression": "6 * 7"})
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "42")

    def test_dispatch_flags_unsafe_expression(self) -> None:
        result = self.registry.dispatch("calculator", {"expression": "__import__('os')"})
        self.assertTrue(result.is_error)


if __name__ == "__main__":
    unittest.main()
