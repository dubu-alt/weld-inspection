import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from weld_data.generate import OutputWriter, distributed_pick, select_cases, transform
from weld_data.regions import clipped_labels, crop_candidates


class RegionGenerationTests(unittest.TestCase):
    def test_box_coordinates_are_shifted_and_clipped(self):
        labels, ambiguous = clipped_labels([{"category_id": 2, "bbox": [80, 100, 100, 90]}],
                                          100, 80, 256, 8, 0.25)
        self.assertFalse(ambiguous)
        self.assertEqual(labels[0]["bbox"], [0, 20, 80, 90])

    def test_tiny_fragment_is_not_relabelled_as_normal(self):
        labels, ambiguous = clipped_labels([{"category_id": 1, "bbox": [254, 100, 30, 30]}],
                                          0, 0, 256, 8, 0.25)
        self.assertTrue(ambiguous)
        tile = {"width": 256, "height": 256}
        region = {"bead_boundary": [0, 128, 256, 128], "roles": ["normal", "defect"]}
        settings = {"size": 256, "grid_step": 32, "boundary_distance": 48,
                    "minimum_box_side": 8, "minimum_box_fraction": 0.25}
        candidates = crop_candidates(tile, [{"category_id": 1, "bbox": [254, 100, 30, 30]}], region, settings)
        self.assertEqual(candidates, [])

    def test_windows_away_from_the_reviewed_boundary_are_excluded(self):
        settings = {"size": 256, "grid_step": 256, "boundary_distance": 1,
                    "minimum_box_side": 8, "minimum_box_fraction": 0.25}
        tile = {"width": 512, "height": 512}
        region = {"bead_boundary": [0, 128, 512, 128], "roles": ["normal"]}
        rows = crop_candidates(tile, [], region, settings)
        self.assertTrue(rows)
        self.assertTrue(all(row["y"] == 0 for row in rows))

    def test_low_light_matches_integer_formula_without_overflow(self):
        original = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        changed, parameters = transform(original, "low_light", random.Random(123))
        q = parameters["q"]
        expected = np.array([(value * q + 127) // 255 for value in range(256)], dtype=np.uint8)
        self.assertTrue(np.array_equal(changed, np.tile(expected, (256, 1))))
        self.assertTrue(np.array_equal(original[0], np.arange(256, dtype=np.uint8)))

    def test_glare_changes_only_the_seeded_ellipse(self):
        original = np.full((256, 256), 100, dtype=np.uint8)
        changed, parameters = transform(original, "glare", random.Random(123))
        cx, cy = parameters["center"]
        rx, ry = parameters["radii"]
        self.assertTrue(96 <= cx <= 160 and 104 <= cy <= 152)
        self.assertTrue(24 <= rx <= 48 and 8 <= ry <= 20)
        y, x = np.ogrid[:256, :256]
        inside = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
        self.assertTrue(np.all(changed[inside] == 255))
        self.assertTrue(np.all(changed[~inside] == 100))

    def test_dev_counts_are_balanced_by_condition(self):
        pool = []
        for kind, count in [("defect", 45), ("normal", 50)]:
            for number in range(count):
                pool.append({"kind": kind, "tile": {"source_photo": str(number % 5)},
                             "labels": [{"category_id": 2, "bbox": [0, 0, 20, 20]}] if kind == "defect" else []})
        cases = select_cases(pool, "dev", {"train_defect": 18, "train_normal": 18}, 1)
        self.assertEqual(len(cases), 78)
        for condition in ["standard", "low_light", "glare"]:
            selected = [case for case in cases if case["condition"] == condition]
            self.assertEqual(len(selected), 26)
            self.assertEqual(sum(case["kind"] == "defect" for case in selected), 12)

    def test_insufficient_pool_is_reported(self):
        with self.assertRaises(ValueError):
            distributed_pick([], 1, random.Random(1))

    def test_writer_does_not_overwrite_existing_user_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "example.txt"
            target.write_bytes(b"user-content")
            writer = OutputWriter(root, {})
            with self.assertRaises(ValueError):
                writer.write(target, b"different-content")
            self.assertEqual(target.read_bytes(), b"user-content")

    def test_regeneration_only_removes_unchanged_managed_files(self):
        from weld_data.fetch import sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "data/weld"
            old = output / "dev/images/old.png"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"old-generated-image")
            user_file = old.parent / "user-note.txt"
            user_file.write_bytes(b"user-content")
            relative = old.relative_to(root).as_posix()
            writer = OutputWriter(root, {"managed_files": [relative], "files": {relative: sha256(old)}})
            writer.write(old.parent / "new.png", b"new-generated-image")
            writer.remove_stale_generated_files(output, ["dev"])
            self.assertFalse(old.exists())
            self.assertEqual(user_file.read_bytes(), b"user-content")


if __name__ == "__main__":
    unittest.main()
