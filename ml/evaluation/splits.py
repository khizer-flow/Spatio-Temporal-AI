"""Strict match-level train/val/test splitting and Group K-Fold utilities (`AGENTS.md` §4).

Note on team recurrence:
    Australian A-League teams recur across SkillCorner Open Data matches. Per the
    official FYP governance rules, splits are grouped strictly by ``match_id`` (zero
    frame-level or temporal-window leakage across splits).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from ml.data_ops.config import REPO_ROOT, DataOpsSettings


def assert_no_leakage(split: dict[str, Any]) -> None:
    """Assert that ``train``, ``val``, and ``test`` match ID lists are pairwise disjoint.

    Raises:
        ValueError: If any ``match_id`` appears in more than one split or a split is empty.
    """
    sets = {name: set(split.get(name, [])) for name in ("train", "val", "test")}
    for name, s in sets.items():
        if not s:
            raise ValueError(f"Split '{name}' is empty.")

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        overlap = sets[a] & sets[b]
        if overlap:
            raise ValueError(f"Data leakage detected between '{a}' and '{b}': {sorted(overlap)}")


def create_split(
    manifest: dict[str, Any],
    version: str = "v1",
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, Any]:
    """Create a deterministic, provider-stratified match-level train/val/test split.

    Every provider with ``>= 3`` matches is guaranteed at least 1 match in each of
    ``train``, ``val``, and ``test`` (e.g. 3 Metrica matches -> 1/1/1).

    Args:
        manifest: Parsed ``manifest.json`` dict containing a ``matches`` list.
        version: Split identifier (e.g. ``"v1"``).
        seed: Deterministic random seed (default ``42``).
        ratios: Target ``(train, val, test)`` proportions summing to 1.0.

    Returns:
        Validated split dictionary ready to serialize to ``configs/splits/split_<version>.json``.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}.")

    by_provider: dict[str, list[str]] = defaultdict(list)
    for entry in manifest.get("matches", []):
        by_provider[str(entry["provider"])].append(str(entry["match_id"]))

    rng = random.Random(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    by_provider_summary: dict[str, dict[str, list[str]]] = {}

    for provider in sorted(by_provider):
        mids = sorted(by_provider[provider])
        rng.shuffle(mids)
        n = len(mids)
        if n >= 3:
            n_val = max(1, int(round(n * ratios[1])))
            n_test = max(1, int(round(n * ratios[2])))
            n_train = n - n_val - n_test
            if n_train < 1:
                n_train = 1
                remaining = n - 1
                n_val = remaining // 2
                n_test = remaining - n_val
        elif n == 2:
            n_train, n_val, n_test = 1, 1, 0
        else:
            n_train, n_val, n_test = n, 0, 0

        p_train = sorted(mids[:n_train])
        p_val = sorted(mids[n_train : n_train + n_val])
        p_test = sorted(mids[n_train + n_val :])

        train_ids.extend(p_train)
        val_ids.extend(p_val)
        test_ids.extend(p_test)
        by_provider_summary[provider] = {"train": p_train, "val": p_val, "test": p_test}

    manifest_hash = hashlib.sha256(
        json.dumps(manifest.get("matches", []), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    split = {
        "split_version": version,
        "seed": seed,
        "ratios": list(ratios),
        "config_hash": manifest.get("config_hash"),
        "manifest_hash": manifest_hash,
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
        "by_provider": by_provider_summary,
    }
    assert_no_leakage(split)
    return split


def group_kfold(
    match_ids: list[str],
    k: int = 5,
    seed: int = 42,
) -> list[tuple[list[str], list[str]]]:
    """Generate ``k`` deterministic match-level ``(train_ids, val_ids)`` folds."""
    unique_ids = sorted(set(match_ids))
    if k < 2 or k > len(unique_ids):
        raise ValueError(f"k={k} must satisfy 2 <= k <= {len(unique_ids)}.")

    shuffled = list(unique_ids)
    random.Random(seed).shuffle(shuffled)
    buckets: list[list[str]] = [[] for _ in range(k)]
    for idx, mid in enumerate(shuffled):
        buckets[idx % k].append(mid)

    folds: list[tuple[list[str], list[str]]] = []
    for i in range(k):
        val = sorted(buckets[i])
        train = sorted(m for j, b in enumerate(buckets) if j != i for m in b)
        folds.append((train, val))
    return folds


def save_split(split: dict[str, Any], out_path: Path) -> Path:
    """Persist validated split JSON to disk."""
    assert_no_leakage(split)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic match-level splits.")
    parser.add_argument("--create", action="store_true", help="Create and save split file.")
    parser.add_argument("--version", default="v1", help="Split version tag (default: v1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = DataOpsSettings()
    manifest_path = settings.processed_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"[FAIL] Manifest not found: {manifest_path}", flush=True)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split = create_split(manifest, version=args.version, seed=args.seed)
    out_path = REPO_ROOT / "configs" / "splits" / f"split_{args.version}.json"
    if args.create:
        save_split(split, out_path)
        print(
            f"[PASS] Saved {out_path} "
            f"(train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])})",
            flush=True,
        )
    else:
        print(json.dumps(split, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
