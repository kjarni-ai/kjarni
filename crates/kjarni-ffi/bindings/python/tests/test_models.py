import unittest

from _support import heavy
from kjarni import KjarniException, models


class ModelsTest(unittest.TestCase):
    def test_unknown_models_are_errors(self):
        for call in (models.is_downloaded, models.download_bytes, models.download):
            with self.assertRaises(KjarniException):
                call("no-such-model")

    def test_the_registry_gives_a_model_s_size(self):
        self.assertEqual(models.download_bytes(models.SPEAKER_MODEL), 397_000_000)

    @heavy
    def test_a_downloaded_model_is_not_fetched_again(self):
        if not models.is_downloaded("whisper-small"):
            self.skipTest("whisper-small is not downloaded")
        reports = []
        models.download("whisper-small", on_progress=reports.append)
        self.assertEqual(reports, [])


if __name__ == "__main__":
    unittest.main()
