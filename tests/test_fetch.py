import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from weld_data import fetch


class Response(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {}


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = {"dataset_id": "f7j76vz53p", "version": 1,
                       "timeout_seconds": 1, "attempts": 1,
                       "source_folders": ["test", "train/train_fold_1"]}
        self.content = b"abcdef"
        self.item = {"id": "example-id", "path": "test/example.jpg", "size": 6,
                     "sha256": hashlib.sha256(self.content).hexdigest()}

    def tearDown(self):
        self.temporary.cleanup()

    def target(self):
        target = self.root / self.item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def test_existing_verified_file_is_reused(self):
        self.target().write_bytes(self.content)
        with patch.object(fetch, "urlopen") as network:
            self.assertEqual(fetch.download_file(self.item, self.root, self.config), "cached")
            network.assert_not_called()

    def test_existing_different_file_is_preserved(self):
        target = self.target()
        target.write_bytes(b"user-content")
        with patch.object(fetch, "urlopen") as network:
            with self.assertRaises(ValueError):
                fetch.download_file(self.item, self.root, self.config)
            network.assert_not_called()
        self.assertEqual(target.read_bytes(), b"user-content")

    def test_range_response_resumes_partial_file(self):
        target = self.target()
        target.with_name(target.name + ".part").write_bytes(b"abc")

        def respond(request, timeout):
            self.assertEqual(request.get_header("Range"), "bytes=3-")
            return Response(b"def", 206, {"Content-Range": "bytes 3-5/6"})

        with patch.object(fetch, "urlopen", side_effect=respond):
            self.assertEqual(fetch.download_file(self.item, self.root, self.config), "downloaded")
        self.assertEqual(target.read_bytes(), self.content)

    def test_server_ignoring_range_restarts_file(self):
        target = self.target()
        target.with_name(target.name + ".part").write_bytes(b"abc")
        with patch.object(fetch, "urlopen", return_value=Response(self.content)):
            fetch.download_file(self.item, self.root, self.config)
        self.assertEqual(target.read_bytes(), self.content)

    def test_wrong_checksum_does_not_publish_file(self):
        with patch.object(fetch, "urlopen", return_value=Response(b"broken")):
            with self.assertRaises(ValueError):
                fetch.download_file(self.item, self.root, self.config)
        self.assertFalse((self.root / self.item["path"]).exists())

    def test_catalog_excludes_val_and_other_training_folds(self):
        folders = [
            {"id": "test", "name": "test"},
            {"id": "train", "name": "train"},
            {"id": "fold1", "name": "train_fold_1", "parent_id": "train"},
            {"id": "images", "name": "images", "parent_id": "fold1"},
            {"id": "fold2", "name": "train_fold_2", "parent_id": "train"},
            {"id": "val", "name": "val"},
        ]
        requested = []

        def respond(url, config):
            if "/folders/" in url:
                return folders
            identifier = parse_qs(urlsplit(url).query)["folder_id"][0]
            requested.append(identifier)
            return [{"id": identifier, "filename": "example.jpg", "size": 6,
                     "content_details": {"sha256_hash": self.item["sha256"],
                                         "download_url": "temporary-download-address"}}]

        with patch.object(fetch, "read_json", side_effect=respond):
            plan, listings = fetch.build_plan(self.config)
        self.assertEqual(set(requested), {"test", "fold1", "images"})
        self.assertEqual(len(plan), 3)
        self.assertTrue(all("url" not in key for item in plan for key in item))

    def test_unsafe_file_name_is_rejected(self):
        for name in ["..", "../outside.jpg", "a/b.jpg", "a\\b.jpg"]:
            with self.assertRaises(ValueError):
                fetch.safe_component(name)

    def test_cycle_in_folder_tree_is_rejected(self):
        folders = [{"id": "a", "name": "a", "parent_id": "b"},
                   {"id": "b", "name": "b", "parent_id": "a"}]
        with self.assertRaises(ValueError):
            fetch.folder_paths(folders)


if __name__ == "__main__":
    unittest.main()
