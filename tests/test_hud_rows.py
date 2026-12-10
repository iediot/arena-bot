"""HUD OCR row grouping: words of the one HUD row stay together whatever their exact y (Windows OCR live bug)."""
from __future__ import annotations

from types import SimpleNamespace as Box
import unittest

from arena_bot.hud import parse_hud


class HudRows(unittest.TestCase):
    def test_label_and_digit_straddling_a_40px_boundary(self):
        # Windows OCR boxes from a 55-pixel-pitch HUD: "Vieti" at y 59.7, its "3" at y 60.5
        boxes = [Box(text="Vieti", rect=(29.8, 59.7, 36.3, 14.5)), Box(text="3", rect=(87.9, 60.5, 8.9, 13.7)),
                 Box(text="Scor 3360", rect=(525.7, 60.5, 99.2, 13.7)), Box(text="Timp 44", rect=(1086.0, 59.7, 83.0, 18.5))]
        self.assertEqual(parse_hud(boxes), {"lives": 3, "score": 3360, "time_left": 44})

    def test_order_by_x_within_the_row(self):
        boxes = [Box(text="44", rect=(300, 21, 20, 14)), Box(text="Timp", rect=(250, 19, 40, 16)),
                 Box(text="2", rect=(60, 22, 9, 13)), Box(text="Vieți", rect=(10, 20, 40, 15))]
        self.assertEqual(parse_hud(boxes), {"lives": 2, "time_left": 44})

    def test_plain_strings_still_parse(self):
        self.assertEqual(parse_hud(["Vieți 1", "Scor 120", "Timp 9"]), {"lives": 1, "score": 120, "time_left": 9})

    def test_letter_digit_slips(self):
        # live Windows OCR: "Timp IO", "Timp II", "Timp O", "Scor O"
        self.assertEqual(parse_hud(["Timp IO"]), {"time_left": 10})
        self.assertEqual(parse_hud(["Timp II"]), {"time_left": 11})
        self.assertEqual(parse_hud(["Scor O", "Timp O"]), {"score": 0, "time_left": 0})
        self.assertEqual(parse_hud(["Vieti l"]), {"lives": 1})


class LivesRetry(unittest.TestCase):
    """A whole-strip read without the lives pill gets a second read of the strip's left part."""

    class Reader:
        def __init__(self):
            self.shapes = []

        def read(self, rgb):
            self.shapes.append(rgb.shape)
            if len(self.shapes) == 1:
                return [Box(text="Scor 3715", rect=(306, 43, 90, 14)), Box(text="Timp 30", rect=(613, 43, 70, 14))]
            return [Box(text="Vieti 3", rect=(20, 80, 60, 28))]

    def test_second_read_finds_the_lives(self):
        import numpy as np
        from arena_bot.hud import HudReader
        reader = self.Reader()
        hud = HudReader(reader, threaded=False)
        strip = np.zeros((100, 700, 3), np.uint8)
        hud._run_one(strip, 1.0)
        self.assertEqual(hud.last_raw, {"lives": 3, "score": 3715, "time_left": 30})
        self.assertEqual(len(reader.shapes), 2)
        self.assertEqual(reader.shapes[1][:2], (200, 2 * round(700 * HudReader.LIVES_PART)))
        self.assertEqual(hud.hints(1.0)["lives"], 3)

    def test_no_second_read_when_lives_found(self):
        import numpy as np
        from arena_bot.hud import HudReader

        class One:
            calls = 0

            def read(self, rgb):
                One.calls += 1
                return [Box(text="Vieti 2", rect=(45, 34, 60, 14))]
        hud = HudReader(One(), threaded=False)
        hud._run_one(np.zeros((100, 700, 3), np.uint8), 1.0)
        self.assertEqual(One.calls, 1)
        self.assertEqual(hud.last_raw, {"lives": 2})


if __name__ == "__main__":
    unittest.main()
