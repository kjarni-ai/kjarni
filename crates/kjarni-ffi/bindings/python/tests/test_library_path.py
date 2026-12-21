import os
import tempfile
import unittest
from unittest import mock

import _support  # noqa: F401  (puts the package on the path)
from kjarni import _ffi


class LibraryPathTest(unittest.TestCase):
    def test_kjarni_library_names_the_library_to_load(self):
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
            with mock.patch.dict(os.environ, {"KJARNI_LIBRARY": f.name}):
                self.assertEqual(_ffi._find_library(), f.name)

    def test_a_missing_kjarni_library_is_an_error(self):
        with mock.patch.dict(os.environ, {"KJARNI_LIBRARY": "/no/such/libkjarni_ffi.so"}):
            with self.assertRaisesRegex(OSError, "KJARNI_LIBRARY"):
                _ffi._find_library()


if __name__ == "__main__":
    unittest.main()
