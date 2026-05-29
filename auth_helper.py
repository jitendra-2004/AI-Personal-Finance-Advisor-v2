from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from storage_helper import load_json_file, save_json_file


AUTH_ROOT = Path(__file__).resolve().parent / "local_auth"
USERS_FILE = AUTH_ROOT / "users.json"
PBKDF2_ITERATIONS = 200_000
MAX_LOGIN_ATTEMPTS = 5
LOGIN_LOCKOUT_MINUTES = 15
_FAILED_LOGIN_ATTEMPTS: dict[str, tuple[int, datetime]] = {}


def normalize_username(username: str) -> str:
    cleaned = "".join(character for character in username.strip().lower() if character.isalnum())
    return cleaned


def _is_blank(value: str) -> bool:
    return not value.strip()


def get_users_file(users_file: Path | None = None) -> Path:
    resolved = users_file or USERS_FILE
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _load_users(users_file: Path | None = None) -> dict[str, dict[str, str | int]]:
    resolved = get_users_file(users_file)
    payload = load_json_file(resolved, {"users": {}})
    if not isinstance(payload, dict):
        return {}
    users = payload.get("users", {})
    return users if isinstance(users, dict) else {}


def _save_users(users: dict[str, dict[str, str | int]], users_file: Path | None = None) -> None:
    resolved = get_users_file(users_file)
    payload = {"users": users}
    save_json_file(resolved, payload, indent=2, make_backup=True)


def _hash_password(password: str, salt: bytes, iterations: int = PBKDF2_ITERATIONS) -> str:
    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return derived_key.hex()


def _login_block_message() -> str:
    return f"Too many login attempts. Please wait {LOGIN_LOCKOUT_MINUTES} minutes and try again."


def _active_failed_login_entry(normalized_username: str) -> tuple[int, datetime] | None:
    entry = _FAILED_LOGIN_ATTEMPTS.get(normalized_username)
    if entry is None:
        return None

    attempts, last_attempt = entry
    if datetime.now(timezone.utc) - last_attempt >= timedelta(minutes=LOGIN_LOCKOUT_MINUTES):
        _FAILED_LOGIN_ATTEMPTS.pop(normalized_username, None)
        return None
    return attempts, last_attempt


def _record_failed_login(normalized_username: str) -> str | None:
    if not normalized_username:
        return None

    entry = _active_failed_login_entry(normalized_username)
    attempts = 0 if entry is None else entry[0]
    attempts += 1
    _FAILED_LOGIN_ATTEMPTS[normalized_username] = (attempts, datetime.now(timezone.utc))
    if attempts >= MAX_LOGIN_ATTEMPTS:
        return _login_block_message()
    return None


def _clear_failed_login_attempts(normalized_username: str) -> None:
    _FAILED_LOGIN_ATTEMPTS.pop(normalized_username, None)


def register_user(
    username: str,
    password: str,
    *,
    users_file: Path | None = None,
) -> tuple[bool, str, str | None]:
    if _is_blank(username) or _is_blank(password):
        return False, "Fields cannot be empty.", None

    normalized_username = normalize_username(username)
    if len(normalized_username) < 3:
        return False, "Username must contain at least 3 letters or numbers.", None
    if len(password) < 8:
        return False, "Password must be at least 8 characters long.", None

    users = _load_users(users_file)
    if normalized_username in users:
        return False, "That username is already registered.", None

    salt = secrets.token_bytes(16)
    users[normalized_username] = {
        "password_hash": _hash_password(password, salt),
        "salt": salt.hex(),
        "iterations": PBKDF2_ITERATIONS,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_users(users, users_file)
    return True, "Registration successful.", normalized_username


def authenticate_user(
    username: str,
    password: str,
    *,
    users_file: Path | None = None,
) -> tuple[bool, str, str | None]:
    if _is_blank(username) or _is_blank(password):
        return False, "Fields cannot be empty.", None

    normalized_username = normalize_username(username)
    if not normalized_username:
        return False, "Enter your username to log in.", None

    failed_login_entry = _active_failed_login_entry(normalized_username)
    if failed_login_entry is not None and failed_login_entry[0] >= MAX_LOGIN_ATTEMPTS:
        return False, _login_block_message(), None

    users = _load_users(users_file)
    record = users.get(normalized_username)
    if not isinstance(record, dict):
        blocked_message = _record_failed_login(normalized_username)
        return False, blocked_message or "No account found for that username.", None

    salt_hex = str(record.get("salt", ""))
    hash_hex = str(record.get("password_hash", ""))
    iterations = int(record.get("iterations", PBKDF2_ITERATIONS) or PBKDF2_ITERATIONS)

    try:
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False, "This account record is invalid. Please register again.", None

    attempted_hash = _hash_password(password, salt, iterations)
    if not hmac.compare_digest(attempted_hash, hash_hex):
        blocked_message = _record_failed_login(normalized_username)
        return False, blocked_message or "Incorrect password.", None

    _clear_failed_login_attempts(normalized_username)
    return True, "Login successful.", normalized_username
