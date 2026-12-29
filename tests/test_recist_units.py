"""Checks on the DLT release: stored RECIST diameters equal endpoint distances in pixels."""
import json, unittest
from pathlib import Path
import numpy as np

FILE = Path("data/deeplesion_dlt/test.json")


@unittest.skipUnless(FILE.exists(), "DLT annotations not downloaded")
class RecistUnits(unittest.TestCase):
    def test_pixels(self):
        d = json.loads(FILE.read_text()); d = d.values() if isinstance(d, dict) else d
        px, mm = [], []
        for p in d:
            for r in ("source", "target"):
                c = p[f"{r} recist coordinate"]; v = p[f"{r} recist diameter"][0]
                dist = np.hypot(c[0] - c[2], c[1] - c[3])
                px.append(abs(v - dist) < 0.15); mm.append(abs(v - dist * p[f"{r} spacing"][0]) < 0.15)
        self.assertGreater(np.mean(px), 0.99); self.assertLess(np.mean(mm), 0.05)
