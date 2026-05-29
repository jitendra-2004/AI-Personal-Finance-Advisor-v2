from __future__ import annotations

import json
import os
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, TypeVar


T = TypeVar("T")


def load_json_file_with_status(file_path: str | Path, default: T) -> tuple[str, T]:
    resolved = Path(file_path)
    fallback_value = deepcopy(default)
    backup_path = resolved.with_suffix(resolved.suffix + ".bak")
    candidate_paths = [(resolved, "ok"), (backup_path, "backup")]

    for candidate, status in candidate_paths:
        if not candidate.exists():
            continue
        try:
            with candidate.open("r", encoding="utf-8") as handle:
                return status, json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue

    if resolved.exists() or backup_path.exists():
        return "error", fallback_value
    return "missing", fallback_value


def load_json_file(file_path: str | Path, default: T) -> T:
    _, payload = load_json_file_with_status(file_path, default)
    return payload


def update_json_file(
    file_path: str | Path,
    updater: Callable[[T], T],
    *,
    default: T,
    indent: int = 2,
    make_backup: bool = True,
) -> T:
    current_payload = load_json_file(file_path, default)
    updated_payload = updater(deepcopy(current_payload))
    save_json_file(file_path, updated_payload, indent=indent, make_backup=make_backup)
    return updated_payload


def save_json_file(
    file_path: str | Path,
    data: object,
    *,
    indent: int = 2,
    make_backup: bool = True,
) -> None:
    resolved = Path(file_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    backup_path = resolved.with_suffix(resolved.suffix + ".bak")

    if make_backup and resolved.exists():
        shutil.copy2(resolved, backup_path)

    temp_file_path: Path | None = None
    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=resolved.parent,
            prefix=f".{resolved.stem}_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(data, handle, indent=indent)
            handle.write("\n")
            temp_file_path = Path(handle.name)
        os.replace(temp_file_path, resolved)
    finally:
        if temp_file_path is not None and temp_file_path.exists():
            temp_file_path.unlink(missing_ok=True)
