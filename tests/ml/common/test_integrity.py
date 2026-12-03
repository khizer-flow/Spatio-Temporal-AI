"""Unit tests for ``ml.common.integrity``."""

from __future__ import annotations

from pathlib import Path

from ml.common.integrity import verify_checksums, write_checksums


def test_checksums_roundtrip_and_tamper(tmp_path: Path) -> None:
    sub = tmp_path / "metrica" / "Sample_Game_1"
    sub.mkdir(parents=True)
    meta = sub / "meta.json"
    pq = sub / "frames.parquet"
    meta.write_text('{"match_id": "1"}\n', encoding="utf-8")
    pq.write_bytes(b"PAR1fakebytes")

    manifest = write_checksums(tmp_path)
    assert manifest.exists()
    assert verify_checksums(tmp_path) == []

    # Tamper with file
    meta.write_text('{"match_id": "TAMPERED"}\n', encoding="utf-8")
    errs = verify_checksums(tmp_path)
    assert len(errs) == 1
    assert "Checksum mismatch" in errs[0]

    # Delete file
    pq.unlink()
    errs2 = verify_checksums(tmp_path)
    assert any("Missing file" in e for e in errs2)


def test_verify_checksums_missing_manifest(tmp_path: Path) -> None:
    errs = verify_checksums(tmp_path)
    assert len(errs) == 1
    assert "Missing checksum manifest" in errs[0]
