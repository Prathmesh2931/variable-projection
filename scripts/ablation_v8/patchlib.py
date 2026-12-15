"""Small helper shared by the AcceleratedVarPro patch scripts.

Every edit is anchor-based: the exact text must occur exactly once, or the
script stops with a non-zero exit code and prints the anchor it looked for.
Edits are idempotent (a marker string is checked first), and the first time a
file is modified a backup <file>.pre_accel is written next to it.
"""
import os
import shutil
import sys
from pathlib import Path

CHECK_ONLY = False


def die(msg: str) -> None:
    print(f"\n[FAIL] {msg}\n", file=sys.stderr)
    sys.exit(1)


def info(msg: str) -> None:
    print(f"[ ok ] {msg}")


def expand(p: str) -> Path:
    return Path(os.path.expanduser(p)).resolve()


def read(path: Path) -> str:
    if not path.is_file():
        die(f"missing file: {path}")
    return path.read_text()


def write(path: Path, text: str) -> None:
    backup = path.with_name(path.name + ".pre_accel")
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text)


def replace_once(path: Path, old: str, new: str, marker: str, label: str) -> None:
    """Replace the single occurrence of `old` with `new` unless `marker` is
    already present in the file."""
    text = read(path)
    if marker in text:
        info(f"{label}: already applied (marker found), skipping")
        return
    n = text.count(old)
    if n != 1:
        die(
            f"{label}: anchor found {n} times in {path} (expected exactly 1).\n"
            f"Your copy differs from the version these patches were written for.\n"
            f"---- anchor ----\n{old}\n---------------"
        )
    if CHECK_ONLY:
        info(f"{label}: anchor found (check only)")
        return
    write(path, text.replace(old, new, 1))
    info(f"{label}: patched {path}")


def copy_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        die(f"missing source file: {src}")
    if CHECK_ONLY:
        info(f"would copy {src} -> {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    info(f"copied {src.name} -> {dst}")
