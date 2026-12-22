"""Regression checks for the archive and independent image measurements."""
import unittest
from statistics import mean

import numpy as np

import analyze


class TestAnalysis(unittest.TestCase):
    def test_aggregate(self):
        data = analyze.pairs()
        p0, p1, l0, l1, c0, c1 = data["Mean"]
        self.assertAlmostEqual(p1-p0, 4.7745, places=4)
        self.assertAlmostEqual(l1-l0, -.24154, places=5)
        self.assertAlmostEqual(c1-c0, 4.8622, places=4)
        for table in data, analyze.earlier():
            for row in table.values():
                self.assertGreater(row[1], row[0])
                self.assertLess(row[3], row[2])

    def test_centering(self):
        # Check the identity independently on real pixels at full resolution.
        error = (analyze.block_means("step001_all", 1) -
                 analyze.block_means("probe_truth", 1))
        delta = error.mean(axis=(0,1))
        direct = np.square(error-delta).mean()
        recovered = np.square(error).mean() - np.square(delta).mean()
        self.assertAlmostEqual(direct, recovered, places=8)

    def test_pixel_measurement(self):
        for size in (8, 16, 32):
            a, off, first, last = analyze.probe(size)["1"]
            self.assertTrue(a < first < last < off)
        self.assertAlmostEqual(analyze.probe()["1"][0], 16.92, places=2)

    def test_adaptation(self):
        data = analyze.adaptation()
        changes = []
        for u in ("32", "128", "256"):
            changes = [data[c][u][5]-data[c][u][4] for c in ("street","park")]
            self.assertLess(mean(changes), 0)
        self.assertAlmostEqual(mean(changes), -.00560, places=5)
        self.assertGreater(data["street"]["256"][5], data["street"]["256"][3])


if __name__ == "__main__":
    unittest.main()
