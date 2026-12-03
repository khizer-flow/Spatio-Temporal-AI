"""SHA-256 checksum generation and verification for processed dataset bundles."""

from __future__ import annotations

import hashlib
from pathlib import Path

CHECKSUM_FILENAME = "checksums.sha256"
TARGET_SUFFIXES = frozenset({".parquet", ".json"})


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_checksums(root_dir: Path, filename: str = CHECKSUM_FILENAME) -> Path:
    """Write sorted ``<sha256>  <rel_posix_path>`` lines for all Parquet/JSON files under ``root_dir``.

    Args:
        root_dir: Directory containing processed Parquet and JSON artifacts.
        filename: Output checksum manifest filename inside ``root_dir``.

    Returns:
        Path to the written checksum file.
    """
    root = root_dir.resolve()
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name != filename and p.suffix.lower() in TARGET_SUFFIXES
    )
    lines = [f"{_sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in files]
    out_path = root / filename
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def verify_checksums(root_dir: Path, filename: str = CHECKSUM_FILENAME) -> list[str]:
    """Verify all files listed in ``checksums.sha256`` under ``root_dir``.

    Args:
        root_dir: Directory containing the checksum file and artifacts.
        filename: Checksum manifest filename inside ``root_dir``.

    Returns:
        List of human-readable error strings for missing or mismatched files.
        An empty list indicates 100% integrity.
    """
    root = root_dir.resolve()
    manifest_path = root / filename
    if not manifest_path.exists():
        return [f"Missing checksum manifest: {manifest_path}"]

    errors: list[str] = []
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            errors.append(f"Malformed checksum line: {line!r}")
            continue
        expected_hash, rel_posix = parts
        target = root / Path(rel_posix)
        if not target.exists():
            errors.append(f"Missing file: {rel_posix}")
            continue
        actual_hash = _sha256_file(target)
        if actual_hash != expected_hash:
            errors.append(
                f"Checksum mismatch for {rel_posix}: expected {expected_hash[:12]}..., "
                f"got {actual_hash[:12]}..."
            )
    return errors
