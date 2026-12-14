import unittest

from phase1.language import TOKENS, encode, expression_bank, is_true, value


class LanguageTests(unittest.TestCase):
    def test_truth_tables(self):
        for op, table in {"&&": "0001", "||": "0111", "^": "0110"}.items():
            for i, answer in enumerate(table):
                term = f"{i // 2} {op} {i % 2}"
                self.assertEqual(value(term), int(answer), term)

    def test_left_to_right(self):
        self.assertEqual(value("1 || 0 && 0"), 0)
        self.assertEqual(value("0 || 1 && 0 ^ 0"), 0)

    def test_chains(self):
        self.assertTrue(is_true("0 || 1 = 0 ^ 1 = 1 && 1"))
        self.assertFalse(is_true("0 || 1 = 0 ^ 1 = 1 ^ 1"))

    def test_expression_bank(self):
        bank = expression_bank()
        self.assertEqual(expression_bank(0), {0: ["0"], 1: ["1"]})
        self.assertEqual(len(set(bank[0] + bank[1])), 3110)
        for bit, expressions in bank.items():
            self.assertEqual(len(expressions), 1555)
            for expression in expressions:
                self.assertEqual(value(expression), bit)

    def test_shortest_sentences(self):
        self.assertEqual(encode("0"), [0, 6])
        self.assertEqual(encode("1"), [1, 6])

    def test_training_sentences(self):
        for text in ("1 ^ 0", "1 && 0", "1 = 1", "1 ^ 0 = 1", "1 = 0 || 1",
                     "1 ^ 0 = 1 = 1 && 1", "0 = 1 ^ 1 = 1 && 0 = 0 || 0 = 0"):
            with self.subTest(text=text):
                self.assertEqual([TOKENS[i] for i in encode(text)], text.split() + ["<EOS>"])

    def test_invalid_training_sentences(self):
        for text in ("", "2", "1 ^", "0 1", "0 = 1", "1 ^ 0 = 1 ^ 1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                encode(text)

    def test_false_equality_requires_opt_in(self):
        row = "1 && 0 = 1"
        with self.assertRaises(ValueError):
            encode(row)
        self.assertEqual(encode(row, allow_false=True), [1, 2, 0, 5, 1, 6])
        with self.assertRaises(ValueError):
            encode("1 && 0 = 1 = bad", allow_false=True)

    def test_invalid_syntax(self):
        for row in ("", "0=0", "0 0 = 0 ^ 0", "X 0 ^ 1 = 1 ^ 0",
                    "1 + 1 = 0 ^ 0", "1 && 2 = 1 && 1", "1 ^ 1 = ",
                    "1 ^ 0 = = 1 ^ 0", "0 ^ 0 = 1 ^ 0 = bad"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                is_true(row)

    def test_vocabulary(self):
        self.assertEqual(TOKENS, ("0", "1", "&&", "||", "^", "=", "<EOS>"))
        self.assertEqual(encode("1 ^ 0 = 1 && 1"), [1, 4, 0, 5, 1, 2, 1, 6])
