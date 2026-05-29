from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from auth_helper import authenticate_user, register_user


class AuthHelperTests(unittest.TestCase):
    def test_register_rejects_blank_fields(self) -> None:
        success, message, normalized_username = register_user("   ", "   ")

        self.assertFalse(success)
        self.assertEqual(message, "Fields cannot be empty.")
        self.assertIsNone(normalized_username)

    def test_authenticate_rejects_blank_fields(self) -> None:
        success, message, normalized_username = authenticate_user("", "")

        self.assertFalse(success)
        self.assertEqual(message, "Fields cannot be empty.")
        self.assertIsNone(normalized_username)

    def test_username_is_normalized_on_register_and_login(self) -> None:
        with TemporaryDirectory() as temp_dir:
            users_file = Path(temp_dir) / "users.json"
            registered, _, normalized_username = register_user(
                "  JiTenDra  ",
                "Jitendra@123",
                users_file=users_file,
            )
            authenticated, _, authenticated_username = authenticate_user(
                "jitendra",
                "Jitendra@123",
                users_file=users_file,
            )

        self.assertTrue(registered)
        self.assertEqual(normalized_username, "jitendra")
        self.assertTrue(authenticated)
        self.assertEqual(authenticated_username, "jitendra")


if __name__ == "__main__":
    unittest.main()
