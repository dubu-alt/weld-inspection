import unittest

from weld_data.split import assign_sources, source_identity


def image(photo, tile, native=True, prefix=""):
    folder = "test" if native else "train/train_fold_1/images"
    return {"path": f"data/raw/{folder}/{prefix}{photo}_jpg.rf.{tile * 32}.jpg",
            "source_folder": folder}


class SourceSplitTests(unittest.TestCase):
    def setUp(self):
        self.photos = [f"20260101_{number:06d}" for number in range(1, 6)]
        self.images = [image(self.photos[i], tile) for i, tile in enumerate("abcd")]
        self.images += [image(self.photos[4], "e", False, "Blur_"),
                        image(self.photos[0], "a", False, "Flip_H_"),
                        image(self.photos[0], "f", False, "Color_Jitter_")]
        self.reserved = {self.photos[0]}

    def plan(self, seed=20260901, images=None):
        return assign_sources(self.images if images is None else images, 1, 1, seed, self.reserved)

    def test_variant_prefix_does_not_change_photo_identity(self):
        photo, tile = source_identity("Blur_IMG_20240516_142517_jpg.rf." + "a" * 32 + ".jpg")
        self.assertEqual(photo, "20240516_142517")
        self.assertEqual(tile, "a" * 32)

    def test_photo_groups_never_overlap(self):
        result = self.plan()
        groups = {name: set(photos) for name, photos in result["source_photos"].items()}
        self.assertEqual([len(groups[name]) for name in ["train", "dev", "eval"]], [3, 1, 1])
        self.assertFalse(groups["train"] & groups["dev"])
        self.assertFalse(groups["train"] & groups["eval"])
        self.assertFalse(groups["dev"] & groups["eval"])
        for name, tiles in result["tiles"].items():
            self.assertTrue(all(item["source_photo"] in groups[name] for item in tiles))

    def test_practice_photo_stays_in_dev_for_different_seeds(self):
        for seed in range(5):
            result = self.plan(seed)
            self.assertIn(self.photos[0], result["source_photos"]["dev"])
            self.assertNotIn(self.photos[0], result["source_photos"]["eval"])

    def test_duplicates_prefer_the_unmodified_photo(self):
        result = self.plan()
        self.assertEqual(result["merged_variants"], 1)
        matching = [item for tiles in result["tiles"].values() for item in tiles
                    if item["tile_hash"] == "a" * 32]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["source_folder"], "test")

    def test_dev_and_eval_exclude_augmented_tiles(self):
        result = self.plan()
        self.assertEqual(result["excluded_augmented_eval_tiles"], 1)
        for name in ["dev", "eval"]:
            self.assertTrue(all(item["source_folder"] == "test" for item in result["tiles"][name]))

    def test_same_input_and_seed_produce_same_plan(self):
        self.assertEqual(self.plan(), self.plan(images=list(reversed(self.images))))

    def test_not_enough_unmodified_photos_is_reported(self):
        with self.assertRaises(ValueError):
            assign_sources(self.images, 3, 2, 1, self.reserved)

    def test_conflicting_photo_for_same_tile_is_rejected(self):
        with self.assertRaises(ValueError):
            self.plan(images=self.images + [image(self.photos[1], "a", False, "Blur_")])

    def test_unknown_filename_is_rejected(self):
        with self.assertRaises(ValueError):
            source_identity("unknown.jpg")


if __name__ == "__main__":
    unittest.main()
