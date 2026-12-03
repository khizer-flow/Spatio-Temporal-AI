"""Unit tests for ``ml.evaluation.splits``."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.evaluation.splits import assert_no_leakage, create_split, group_kfold, save_split


def _sample_manifest() -> dict[str, object]:
    matches = [{"provider": "metrica", "match_id": f"Sample_Game_{i}"} for i in (1, 2, 3)] + [
        {"provider": "skillcorner", "match_id": str(2000 + i)} for i in range(20)
    ]
    return {"config_hash": "abc123", "matches": matches}


def test_create_split_deterministic_and_stratified(tmp_path: Path) -> None:
    manifest = _sample_manifest()
    s1 = create_split(manifest, version="v1", seed=42)
    s2 = create_split(manifest, version="v1", seed=42)
    assert s1 == s2

    # Metrica 3 matches -> exactly 1 / 1 / 1
    m_split = s1["by_provider"]["metrica"]
    assert len(m_split["train"]) == 1
    assert len(m_split["val"]) == 1
    assert len(m_split["test"]) == 1

    # SkillCorner 20 matches -> all 3 splits non-empty and total = 20
    sc_split = s1["by_provider"]["skillcorner"]
    assert len(sc_split["train"]) >= 1
    assert len(sc_split["val"]) >= 1
    assert len(sc_split["test"]) >= 1
    assert len(sc_split["train"]) + len(sc_split["val"]) + len(sc_split["test"]) == 20

    assert_no_leakage(s1)
    saved = save_split(s1, tmp_path / "split_v1.json")
    assert saved.exists()


def test_assert_no_leakage_raises_on_overlap_or_empty() -> None:
    with pytest.raises(ValueError, match="Data leakage"):
        assert_no_leakage({"train": ["m1", "m2"], "val": ["m2"], "test": ["m3"]})

    with pytest.raises(ValueError, match="empty"):
        assert_no_leakage({"train": ["m1"], "val": [], "test": ["m2"]})


def test_group_kfold_disjoint_and_complete() -> None:
    ids = [f"m{i}" for i in range(10)]
    folds = group_kfold(ids, k=5, seed=42)
    assert len(folds) == 5
    all_val: list[str] = []
    for train, val in folds:
        assert set(train).isdisjoint(set(val))
        assert set(train) | set(val) == set(ids)
        all_val.extend(val)
    assert sorted(all_val) == sorted(ids)
