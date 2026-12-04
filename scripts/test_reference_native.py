"""The C++ reference reads every kind of top-level declaration in kjarni.hpp."""

import tempfile
import unittest
from pathlib import Path

import reference_native

HEADER = """\
// Kjarni for C++.
//
//   auto x = kjarni::thing();
//
// More prose.

namespace kjarni {

/// A model name.
inline constexpr std::string_view speaker_model = "nemotron-diarization";

/// A sum.
[[nodiscard]] inline int add(int a, int b = 1) {
    return a + b;
}

/// A pair.
struct Pair {
    int a;
};

}  // namespace kjarni
"""


class CppHeaderTest(unittest.TestCase):
    def test_a_constant_is_listed_with_its_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "kjarni.hpp"
            header.write_text(HEADER)
            out = Path(tmp) / "kjarni.md"
            reference_native.cpp_header(str(header), str(out))
            text = out.read_text()
        self.assertIn("### speaker_model", text)
        self.assertIn('inline constexpr std::string_view speaker_model = "nemotron-diarization"', text)
        self.assertIn("### add", text)
        self.assertIn("### Pair", text)


if __name__ == "__main__":
    unittest.main()
