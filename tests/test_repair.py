"""All tests use generated in-memory planes. No network or scroll data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import radial_repair as rr


def plane():
    row, column = np.indices((13, 15), dtype=np.float32)
    return np.stack((column + 50, row + 40, np.full_like(row, 90)), axis=-1)


def with_spike():
    grid = plane()
    grid[5, 7] = (grid[5, 7] + 1) * 0.75 - 1
    return grid


class GeometryTests(unittest.TestCase):
    def test_inward_spike_recovered(self):
        before = with_spike()
        after, report = rr.repair(before, b"{}")
        self.assertEqual(report["repaired"], 1)
        np.testing.assert_array_equal(after, plane())
        np.testing.assert_array_equal(before, with_spike())

    def test_outward_and_lateral_jumps_kept(self):
        grid = plane()
        grid[5, 7] *= 1.25
        grid[8, 4, 0] -= 12
        out, report = rr.repair(grid, b"{}")
        self.assertEqual(report["repaired"], 0)
        np.testing.assert_array_equal(out, grid)
        self.assertEqual(rr.undo_repair(out, b"{}", report).tobytes(), grid.tobytes())

    def test_holes_and_single_axis(self):
        grid = with_spike()
        grid[5, 6] = -1
        grid[5, 8] = np.nan
        out, report = rr.repair(grid, b"{}")
        self.assertEqual(report["repaired"], 1)
        np.testing.assert_array_equal(out[5, 7], plane()[5, 7])
        np.testing.assert_array_equal(out[5, 6], grid[5, 6])
        self.assertTrue(np.isnan(out[5, 8]).all())

    def test_missing_neighbors_and_no_wrapping(self):
        grid = with_spike()
        grid[4, 7] = -1
        grid[5, 6] = -1
        grid[0, 0] *= 0.7
        out, _ = rr.repair(grid, b"{}")
        np.testing.assert_array_equal(out, grid)

    def test_no_valid_edges(self):
        for mesh in (np.full_like(plane(), -1), np.zeros_like(plane())):
            with self.assertRaises(ValueError):
                rr.repair(mesh, b"{}")

    def test_no_cascading_estimate(self):
        grid = plane().astype(np.float64)
        mask = np.zeros(grid.shape[:2], bool)
        mask[4:7, 6:9] = True
        _, _, changed = rr.reconstruct(grid, mask, 1.0)
        self.assertFalse(changed[5, 7])

    def test_unsupported_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "meta.json").write_text('{"format":"other"}', encoding="ascii")
            with self.assertRaises(ValueError):
                rr.read_mesh(path)


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = self.root / "a.tifxyz"
        self.fixed = self.root / "b.tifxyz"
        self.restored = self.root / "c.tifxyz"
        self.meta = b'{  "format":"tifxyz", "custom": 4 }\r\n'
        rr.write_new(self.original, with_spike(), self.meta)

    def test_round_trip_preserves_metadata_and_input(self):
        saved = {f: f.read_bytes() for f in self.original.iterdir()}
        summary = rr.run("repair", self.original, self.fixed)
        self.assertNotIn("undo", summary)
        self.assertEqual((self.fixed / "meta.json").read_bytes(), self.meta)
        rr.run("undo", self.fixed, self.restored)
        actual, meta = rr.read_mesh(self.restored)
        self.assertEqual(actual.tobytes(), with_spike().tobytes())
        self.assertEqual(meta, self.meta)
        self.assertEqual(saved, {f: f.read_bytes() for f in self.original.iterdir()})
        self.assertEqual(set(rr.CORE), {p.name for p in self.restored.iterdir()})

    def test_existing_or_nested_output_refused(self):
        self.fixed.mkdir()
        with self.assertRaises(FileExistsError):
            rr.run("repair", self.original, self.fixed)
        with self.assertRaises(ValueError):
            rr.run("repair", self.original, self.original / "nested")
        self.assertEqual(list(self.fixed.iterdir()), [])

    def test_modified_record_refused(self):
        rr.run("repair", self.original, self.fixed)
        record = self.fixed / rr.REPORT
        journal = json.loads(record.read_bytes())
        journal["undo"]["original_bits"][0][0] ^= 1
        record.write_text(json.dumps(journal), encoding="utf-8")
        with self.assertRaises(ValueError):
            rr.run("undo", self.fixed, self.restored)
        self.assertFalse(self.restored.exists())

    def test_metadata_change_refused(self):
        rr.run("repair", self.original, self.fixed)
        (self.fixed / "meta.json").write_bytes(self.meta + b" ")
        with self.assertRaises(ValueError):
            rr.run("undo", self.fixed, self.restored)

    def test_extra_channel_refused(self):
        (self.original / "mask.tif").write_bytes(b"")
        with self.assertRaises(ValueError):
            rr.run("repair", self.original, self.fixed)

    def test_invalid_tiff_refused(self):
        (self.original / "y.tif").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            rr.run("repair", self.original, self.fixed)

    def test_multi_page_tiff_refused(self):
        second = plane()[..., 0].copy()
        file = self.original / "y.tif"
        self.assertTrue(rr.cv2.imwritemulti(str(file), [second, second]))
        with self.assertRaisesRegex(ValueError, "single-page TIFF"):
            rr.run("repair", self.original, self.fixed)

    def test_wrong_dtype_refused(self):
        image = plane()[..., 0].astype(np.uint16)
        self.assertTrue(rr.cv2.imwrite(str(self.original / "x.tif"), image))
        with self.assertRaisesRegex(ValueError, "float32"):
            rr.run("repair", self.original, self.fixed)

    def test_failed_encode_leaves_no_output(self):
        with patch.object(rr.cv2, "imencode", return_value=(False, None)):
            with self.assertRaises(ValueError):
                rr.run("repair", self.original, self.fixed)
        self.assertFalse(self.fixed.exists())


if __name__ == "__main__":
    unittest.main()
