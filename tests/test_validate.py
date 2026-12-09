import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from weld_data.generate import METADATA_FIELDS
from weld_data.validate import main, validate


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "data/weld"
        (self.root / "configs").mkdir()
        # 기존 설정 읽기 함수가 요구하는 최소 다운로드 설정이다.
        config = """dataset_id: f7j76vz53p
version: 1
source_folders: [test, train/train_fold_1]
raw_dir: data/raw
workers: 1
timeout_seconds: 30
attempts: 1
"""
        self.config = self.root / "configs/weld_data.yaml"
        self.config.write_text(config)
        self.plan = {"tiles": {}, "source_photos": {}}
        self.manifest = {"crop_origins": {}}
        ok, encoded = cv2.imencode(".png", np.full((256, 256), 100, dtype=np.uint8))
        assert ok
        self.png = encoded.tobytes()
        for number, split in enumerate(["train", "dev", "eval"], 1):
            photo = f"2026010{number}_120000"
            tile_hash = str(number) * 32
            filename = f"{photo}_jpg.rf.{tile_hash}.jpg"
            reference = f"data/raw/{split}/_annotations.coco.json"
            tile = {"path": f"data/raw/{split}/{filename}", "source_photo": photo,
                    "tile_hash": tile_hash, "annotation_file": reference, "annotation_image_id": 1}
            self.plan["tiles"][split] = [tile]
            self.plan["source_photos"][split] = [photo]
            self.write_json(self.root / reference, {
                "images": [{"id": 1, "file_name": filename, "width": 640, "height": 640}],
                "annotations": [{"image_id": 1, "bbox": [10, 10, 20, 20]}]})
            self.make_split(split, tile)
        self.save_tracking()

    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def make_split(self, split, tile):
        rows, images, annotations, origins = [], [], [], {}
        cases = [(condition, kind) for condition in ["standard", "low_light", "glare"]
                 for kind, count in [("defect", 12), ("normal", 14)] for _ in range(count)]
        if split == "train":
            cases = [("standard", "defect"), ("standard", "normal")]
        for number, (condition, kind) in enumerate(cases, 1):
            identifier = f"{split}_{number:04d}_r1"
            name = f"data/weld/{split}/images/{identifier}.png"
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.png)
            rows.append(dict(zip(METADATA_FIELDS, [identifier, f"{split}_w{number:04d}", split,
                condition, "1", "", tile["source_photo"], "256", "256", name])))
            images.append({"id": number, "file_name": name, "width": 256, "height": 256})
            if kind == "defect":
                annotations.append({"id": number, "image_id": number, "bbox": [10, 10, 20, 20]})
            origins[identifier] = {"source_path": tile["path"], "source_photo": tile["source_photo"],
                "tile_hash": tile["tile_hash"], "annotation_file": tile["annotation_file"],
                "annotation_image_id": 1, "x": 0 if kind == "defect" else 256, "y": 0,
                "width": 256, "height": 256}
        self.write_rows(split, rows)
        self.write_json(self.dataset / "labels" / f"annotations_{split}.json",
                        {"images": images, "annotations": annotations})
        (self.dataset / "labels" / f"review_outcomes_{split}.csv").write_text(
            "weld_id,final_label,review_note\n")
        self.manifest["crop_origins"][split] = origins

    def save_tracking(self):
        self.write_json(self.dataset / "source_split.json", self.plan)
        self.write_json(self.dataset / "manifest.json", self.manifest)

    def rows(self, split="dev"):
        with (self.dataset / split / "metadata.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    def write_rows(self, split, rows):
        path = self.dataset / split / "metadata.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=METADATA_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def results(self):
        return validate(self.root, self.dataset)[0]

    def test_valid_data_passes_all_eight_checks_and_reports_counts(self):
        errors, counts, skipped = validate(self.root, self.dataset)
        self.assertFalse(any(errors))
        self.assertFalse(skipped)
        self.assertEqual(counts["dev"]["round1"], 78)
        self.assertEqual(counts["dev"]["defect"], 36)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["--config", str(self.config)])
        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue().count("[Pass]"), 8)
        self.assertIn("standard_defect=12", output.getvalue())

    def test_missing_image_is_detected(self):
        (self.root / self.rows()[0]["image_path"]).unlink()
        self.assertTrue(self.results()[0])

    def test_color_image_is_not_silently_converted_to_grayscale(self):
        path = self.root / self.rows()[0]["image_path"]
        cv2.imwrite(str(path), np.zeros((256, 256, 3), dtype=np.uint8))
        self.assertTrue(self.results()[0])

    def test_outside_box_is_detected(self):
        path = self.dataset / "labels/annotations_dev.json"
        data = json.loads(path.read_text())
        data["annotations"][0]["bbox"] = [250, 0, 20, 20]
        self.write_json(path, data)
        self.assertTrue(self.results()[1])

    def test_duplicate_tile_in_plan_is_detected(self):
        self.plan["tiles"]["dev"].append(self.plan["tiles"]["dev"][0])
        self.save_tracking()
        self.assertTrue(self.results()[2])

    def test_source_leakage_is_detected(self):
        self.plan["source_photos"]["eval"].extend(self.plan["source_photos"]["dev"])
        self.save_tracking()
        self.assertTrue(self.results()[3])

    def test_removed_label_cannot_turn_a_raw_defect_into_a_normal_region(self):
        path = self.dataset / "labels/annotations_dev.json"
        data = json.loads(path.read_text())
        data["annotations"].pop(0)
        self.write_json(path, data)
        self.assertTrue(self.results()[4])

    def test_missing_raw_reference_does_not_pass_normal_check(self):
        (self.root / self.plan["tiles"]["dev"][0]["annotation_file"]).unlink()
        self.assertTrue(self.results()[4])

    def test_unknown_condition_is_detected(self):
        rows = self.rows()
        rows[0]["condition"] = "unknown"
        self.write_rows("dev", rows)
        self.assertTrue(self.results()[5])

    def test_duplicate_inspection_id_across_splits_is_detected(self):
        rows = self.rows()
        rows[0]["inspection_id"] = self.rows("train")[0]["inspection_id"]
        self.write_rows("dev", rows)
        self.assertTrue(self.results()[6])

    def test_round_two_does_not_inflate_primary_counts(self):
        rows = self.rows()
        rows[0]["inspection_round"] = "2"
        self.write_rows("dev", rows)
        self.assertTrue(self.results()[7])

    def test_alternate_input_uses_its_own_images(self):
        alternate = self.root / "copied_dataset"
        shutil.copytree(self.dataset, alternate)
        row = self.rows()[0]
        (alternate / "dev/images" / Path(row["image_path"]).name).unlink()
        self.assertTrue(validate(self.root, alternate)[0][0])
        self.assertTrue((self.root / row["image_path"]).is_file())

    def test_invalid_reports_exactly_four_fail_lines_and_nonzero_exit(self):
        invalid = self.dataset / "invalid_cases"
        rows = self.rows()[:4]
        images = []
        for number, row in enumerate(rows, 1):
            row.update(split="invalid", condition="unknown" if number == 3 else "standard",
                       inspection_id=f"invalid_{number:04d}_r1",
                       image_path=f"data/weld/invalid_cases/images/{number}.png")
            path = self.root / row["image_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if number != 1:
                path.write_bytes(self.png)
            images.append({"id": number, "file_name": row["image_path"], "width": 256, "height": 256})
        rows[-1]["inspection_id"] = rows[0]["inspection_id"]
        self.write_rows("invalid_cases", rows)
        self.write_json(invalid / "annotations_invalid.json", {"images": images,
            "annotations": [{"id": 1, "image_id": 2, "bbox": [-10, 20, 30, 30]}]})
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["--config", str(self.config), "--input", str(invalid)])
        self.assertEqual(result, 1)
        self.assertEqual(output.getvalue().count("[Fail]"), 4)

    def test_bad_metadata_exits_cleanly_without_printing_private_paths(self):
        (self.dataset / "dev/metadata.csv").write_text("wrong,header\n")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["--config", str(self.config)])
        self.assertEqual(result, 1)
        self.assertNotIn(str(self.root), output.getvalue())


if __name__ == "__main__":
    unittest.main()
