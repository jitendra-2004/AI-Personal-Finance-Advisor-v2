from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from storage_helper import load_json_file, load_json_file_with_status, save_json_file


class StorageHelperTests(unittest.TestCase):
    def test_load_missing_file_returns_default_copy(self) -> None:
        default = {"users": {}}

        with TemporaryDirectory() as temp_dir:
            result = load_json_file(Path(temp_dir) / "missing.json", default)

        self.assertEqual(result, default)
        self.assertIsNot(result, default)

    def test_save_json_file_creates_backup_on_second_write(self) -> None:
        with TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "users.json"
            backup = target.with_suffix(target.suffix + ".bak")

            save_json_file(target, {"version": 1})
            save_json_file(target, {"version": 2})

            self.assertEqual(load_json_file(target, {}), {"version": 2})
            self.assertTrue(backup.exists())
            self.assertEqual(load_json_file(backup, {}), {"version": 1})

    def test_load_json_file_falls_back_to_backup_when_primary_is_corrupt(self) -> None:
        with TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "profile.json"
            backup = target.with_suffix(target.suffix + ".bak")

            save_json_file(backup, {"profile": "backup"}, make_backup=False)
            target.write_text("{invalid json", encoding="utf-8")

            self.assertEqual(load_json_file(target, {}), {"profile": "backup"})

    def test_load_json_file_with_status_reports_backup_usage(self) -> None:
        with TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "profile.json"
            backup = target.with_suffix(target.suffix + ".bak")

            save_json_file(backup, {"profile": "backup"}, make_backup=False)
            target.write_text("{invalid json", encoding="utf-8")

            status, payload = load_json_file_with_status(target, {})

            self.assertEqual(status, "backup")
            self.assertEqual(payload, {"profile": "backup"})


if __name__ == "__main__":
    unittest.main()
