"""Run with python3 tests/test_compare_argument.py path/to/gpu_burn."""

import errno
import subprocess
import sys
import unittest


class CompareArgumentTest(unittest.TestCase):
    def test_filename_is_not_an_option(self):
        # The bad memory value lets us check parsing before CUDA starts.
        result = subprocess.run(
            [binary, "-c", "compare-half.fatbin", "-m", "bad"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, errno.EINVAL)
        self.assertIn("Syntax error near -m", result.stderr)

    def test_missing_filename(self):
        result = subprocess.run([binary, "-c"], capture_output=True, text=True)
        self.assertEqual(result.returncode, errno.EINVAL)
        self.assertIn("Syntax error near -c", result.stderr)


if __name__ == "__main__":
    binary = sys.argv.pop(1)
    unittest.main()
