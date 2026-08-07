import unittest

from common.config import Config


class ConfigOverrideTest(unittest.TestCase):
    def test_key_value_pairs(self):
        self.assertEqual(
            Config._convert_to_dot_list(["run.mode", "train", "run.seed", "7"]),
            ["run.mode=train", "run.seed=7"],
        )

    def test_equal_syntax(self):
        options = ["run.mode=train", "run.seed=7"]
        self.assertEqual(Config._convert_to_dot_list(options), options)

    def test_rejects_incomplete_pair(self):
        with self.assertRaisesRegex(ValueError, "one value is missing"):
            Config._convert_to_dot_list(["run.mode"])

    def test_rejects_mixed_syntax(self):
        with self.assertRaisesRegex(ValueError, "Do not mix"):
            Config._convert_to_dot_list(["run.mode=train", "run.seed", "7"])


if __name__ == "__main__":
    unittest.main()
