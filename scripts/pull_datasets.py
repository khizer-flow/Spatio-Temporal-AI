"""Automated open-source dataset downloader, LFS guard, and kloppy verifier.

Downloads public football tracking and event datasets into `${TACTICAL_DATA_DIR}/raw/`
(which must remain gitignored):
  1. Metrica Sports Open Data (3 matches @ 25 Hz: Sample_Game_1, 2, 3)
  2. SkillCorner Open Data (10 broadcast tracking matches @ 10 Hz)
  3. StatsBomb Open Data (Curated 5-match World Cup 2022 360 + Event pack)

Performs read-only `kloppy` ingestion smoke tests across all three providers and
writes `${TACTICAL_DATA_DIR}/raw/inventory_audit.json` for `RESULTS.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

METRICA_OWNER_REPO = ("metrica-sports", "sample-data", "master")
SKILLCORNER_OWNER_REPO = ("SkillCorner", "opendata", "master")
STATSBOMB_OWNER_REPO = ("statsbomb", "open-data", "master")

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _raw_url(owner: str, repo: str, branch: str, rel_path: str) -> str:
    return f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{rel_path}"


def _media_url(owner: str, repo: str, branch: str, rel_path: str) -> str:
    return f"https://media.githubusercontent.com/media/{owner}/{repo}/{branch}/{rel_path}"


def _is_lfs_pointer(file_path: Path) -> bool:
    if not file_path.exists():
        return False
    size = file_path.stat().st_size
    if size == 0 or size > 2048:
        return False
    head = file_path.read_bytes()[:64]
    return head.startswith(LFS_POINTER_PREFIX)


def download_file(
    client: httpx.Client,
    owner: str,
    repo: str,
    branch: str,
    repo_rel_path: str,
    dest_path: Path,
    force: bool = False,
) -> Path:
    """Stream-download a file with retries, atomic rename, and Git LFS guard."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if (
        dest_path.exists()
        and dest_path.stat().st_size > 0
        and not force
        and not _is_lfs_pointer(dest_path)
    ):
        return dest_path

    if repo_rel_path.endswith(".jsonl"):
        urls_to_try = [
            _media_url(owner, repo, branch, repo_rel_path),
            _raw_url(owner, repo, branch, repo_rel_path),
        ]
    else:
        urls_to_try = [
            _raw_url(owner, repo, branch, repo_rel_path),
            _media_url(owner, repo, branch, repo_rel_path),
        ]

    last_err: Exception | None = None
    for url in urls_to_try:
        for attempt in range(1, 4):
            tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
            try:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as handle:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            handle.write(chunk)
                tmp_path.replace(dest_path)
                if _is_lfs_pointer(dest_path):
                    # Try the media.githubusercontent.com URL next
                    break
                return dest_path
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Failed to download {owner}/{repo}:{repo_rel_path} -> {dest_path}: {last_err}"
    )


def pull_metrica(
    client: httpx.Client, metrica_dir: Path, force: bool = False
) -> list[dict[str, Any]]:
    """Download all 3 Metrica Sports sample games (25 Hz tracking + events)."""
    print("\n[1/3] Pulling Metrica Sports Open Data (3 matches @ 25 Hz)...")
    owner, repo, branch = METRICA_OWNER_REPO
    manifest = {
        "Sample_Game_1": [
            "Sample_Game_1_RawTrackingData_Home_Team.csv",
            "Sample_Game_1_RawTrackingData_Away_Team.csv",
            "Sample_Game_1_RawEventsData.csv",
        ],
        "Sample_Game_2": [
            "Sample_Game_2_RawTrackingData_Home_Team.csv",
            "Sample_Game_2_RawTrackingData_Away_Team.csv",
            "Sample_Game_2_RawEventsData.csv",
        ],
        "Sample_Game_3": [
            "Sample_Game_3_metadata.xml",
            "Sample_Game_3_tracking.txt",
            "Sample_Game_3_events.json",
        ],
    }

    downloaded: list[dict[str, Any]] = []
    for game_id, filenames in manifest.items():
        game_dir = metrica_dir / game_id
        for fname in filenames:
            rel_path = f"data/{game_id}/{fname}"
            dest = game_dir / fname
            download_file(client, owner, repo, branch, rel_path, dest, force=force)
            print(f"  - {game_id}/{fname} ({dest.stat().st_size / (1024**2):.2f} MB)")
        downloaded.append({"match_id": game_id, "dir": game_dir})
    return downloaded


def pull_skillcorner(
    client: httpx.Client,
    skillcorner_dir: Path,
    force: bool = False,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Download SkillCorner Open Data matches.json, aggregates, and matches (10 Hz)."""
    print("\n[2/3] Pulling SkillCorner Open Data (10 Hz broadcast tracking)...", flush=True)
    owner, repo, branch = SKILLCORNER_OWNER_REPO

    matches_json_path = download_file(
        client,
        owner,
        repo,
        branch,
        "data/matches.json",
        skillcorner_dir / "matches.json",
        force=force,
    )
    download_file(
        client,
        owner,
        repo,
        branch,
        "data/aggregates/aus1league_physicalaggregates_20242025.csv",
        skillcorner_dir / "aggregates" / "aus1league_physicalaggregates_20242025.csv",
        force=force,
    )

    matches = json.loads(matches_json_path.read_text(encoding="utf-8"))
    target_matches = matches if limit is None else matches[:limit]
    print(
        f"  Found {len(matches)} matches in SkillCorner matches.json "
        f"(selecting {len(target_matches)})",
        flush=True,
    )

    downloaded: list[dict[str, Any]] = []
    failed_ids: list[str] = []
    for idx, entry in enumerate(target_matches, start=1):
        match_id = str(entry["id"])
        match_dir = skillcorner_dir / "matches" / match_id
        files = [
            f"{match_id}_match.json",
            f"{match_id}_tracking_extrapolated.jsonl",
            f"{match_id}_dynamic_events.csv",
            f"{match_id}_phases_of_play.csv",
        ]
        try:
            for fname in files:
                rel_path = f"data/matches/{match_id}/{fname}"
                download_file(client, owner, repo, branch, rel_path, match_dir / fname, force=force)
        except Exception as exc:  # noqa: BLE001
            print(
                f"  [WARN] [{idx:2d}/{len(target_matches)}] match_id={match_id} failed: {exc}",
                flush=True,
            )
            failed_ids.append(match_id)
            continue

        trk_mb = (match_dir / f"{match_id}_tracking_extrapolated.jsonl").stat().st_size / (1024**2)
        print(
            f"  [{idx:2d}/{len(target_matches)}] match_id={match_id} "
            f"({entry.get('home_team', {}).get('short_name', '?')} vs "
            f"{entry.get('away_team', {}).get('short_name', '?')}) "
            f"tracking={trk_mb:.2f} MB",
            flush=True,
        )
        downloaded.append({"match_id": match_id, "meta": entry, "dir": match_dir})
    if failed_ids:
        print(f"  [WARN] Failed SkillCorner match IDs: {failed_ids}", flush=True)
    return downloaded, failed_ids


def pull_statsbomb(
    client: httpx.Client, statsbomb_dir: Path, force: bool = False, max_matches: int = 5
) -> list[dict[str, Any]]:
    """Download curated StatsBomb Open Data 360 + Event benchmark pack (WC 2022)."""
    print(f"\n[3/3] Pulling StatsBomb Open Data (Curated {max_matches}-match 360 Pack)...")
    owner, repo, branch = STATSBOMB_OWNER_REPO

    download_file(
        client,
        owner,
        repo,
        branch,
        "data/competitions.json",
        statsbomb_dir / "competitions.json",
        force=force,
    )
    wc_matches_path = download_file(
        client,
        owner,
        repo,
        branch,
        "data/matches/43/106.json",
        statsbomb_dir / "matches" / "43" / "106.json",
        force=force,
    )

    wc_matches = json.loads(wc_matches_path.read_text(encoding="utf-8"))
    # Prioritize WC 2022 Final (3869685) first, then take top N
    wc_matches_sorted = sorted(
        wc_matches,
        key=lambda m: (0 if str(m["match_id"]) == "3869685" else 1, str(m["match_date"])),
    )

    selected: list[dict[str, Any]] = []
    for match_meta in wc_matches_sorted:
        if len(selected) >= max_matches:
            break
        match_id = str(match_meta["match_id"])
        try:
            download_file(
                client,
                owner,
                repo,
                branch,
                f"data/three-sixty/{match_id}.json",
                statsbomb_dir / "three-sixty" / f"{match_id}.json",
                force=force,
            )
            download_file(
                client,
                owner,
                repo,
                branch,
                f"data/events/{match_id}.json",
                statsbomb_dir / "events" / f"{match_id}.json",
                force=force,
            )
            download_file(
                client,
                owner,
                repo,
                branch,
                f"data/lineups/{match_id}.json",
                statsbomb_dir / "lineups" / f"{match_id}.json",
                force=force,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [SKIP] StatsBomb match {match_id} missing 360/event file: {exc}")
            continue

        home = match_meta.get("home_team", {}).get("home_team_name", "?")
        away = match_meta.get("away_team", {}).get("away_team_name", "?")
        print(f"  [{len(selected) + 1}/{max_matches}] match_id={match_id} ({home} vs {away})")
        selected.append({"match_id": match_id, "meta": match_meta})

    return selected


def _audit_metrica_match(game_dir: Path, game_id: str) -> dict[str, Any]:
    """Stream-audit frame count, missing-ball %, and disk bytes for one Metrica match."""
    total_bytes = sum(p.stat().st_size for p in game_dir.rglob("*") if p.is_file())

    if game_id in {"Sample_Game_1", "Sample_Game_2"}:
        home_csv = game_dir / f"{game_id}_RawTrackingData_Home_Team.csv"
        frames = 0
        missing_ball = 0
        with home_csv.open("r", encoding="utf-8", errors="replace") as handle:
            for line_idx, line in enumerate(handle):
                if line_idx < 3:
                    continue  # 3 header rows in Metrica CSV
                frames += 1
                parts = line.rstrip("\r\n").split(",")
                if len(parts) < 2:
                    missing_ball += 1
                    continue
                bx, by = parts[-2].strip(), parts[-1].strip()
                if not bx or not by or bx.lower() == "nan" or by.lower() == "nan":
                    missing_ball += 1
        fmt = "Metrica CSV"
    else:
        txt_path = game_dir / "Sample_Game_3_tracking.txt"
        frames = 0
        missing_ball = 0
        with txt_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                frames += 1
                # EPTS format: frame_id:players;ball_x,ball_y,...
                if ";" not in line:
                    missing_ball += 1
                    continue
                ball_seg = line.split(";", maxsplit=1)[1].strip()
                if not ball_seg or ball_seg.startswith("NaN") or "NaN,NaN" in ball_seg:
                    missing_ball += 1
        fmt = "FIFA EPTS"

    return {
        "provider": "Metrica",
        "match_id": game_id,
        "format": fmt,
        "native_fps": 25,
        "native_frames": frames,
        "frames_at_10hz_equiv": round(frames * (10.0 / 25.0)),
        "missing_ball_frames": missing_ball,
        "missing_ball_pct": round((missing_ball / frames) * 100.0, 2) if frames else 0.0,
        "disk_mb": round(total_bytes / (1024**2), 2),
    }


def _audit_skillcorner_match(
    match_dir: Path, match_id: str, meta: dict[str, Any]
) -> dict[str, Any]:
    """Stream-audit frame count and ball visibility for one SkillCorner JSONL match."""
    total_bytes = sum(p.stat().st_size for p in match_dir.rglob("*") if p.is_file())
    jsonl_path = match_dir / f"{match_id}_tracking_extrapolated.jsonl"

    frames = 0
    non_empty_frames = 0
    missing_ball = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            frames += 1
            rec = json.loads(line)
            if rec.get("player_data"):
                non_empty_frames += 1
            ball = rec.get("ball_data") or {}
            if ball.get("x") is None or ball.get("y") is None:
                missing_ball += 1

    home = meta.get("home_team", {}).get("short_name", "?")
    away = meta.get("away_team", {}).get("short_name", "?")
    return {
        "provider": "SkillCorner",
        "match_id": match_id,
        "fixture": f"{home} vs {away}",
        "native_fps": 10,
        "native_frames": frames,
        "non_empty_frames": non_empty_frames,
        "frames_at_10hz_equiv": frames,
        "missing_ball_frames": missing_ball,
        "missing_ball_pct": round((missing_ball / frames) * 100.0, 2) if frames else 0.0,
        "disk_mb": round(total_bytes / (1024**2), 2),
    }


def _audit_statsbomb_match(
    statsbomb_dir: Path, match_id: str, meta: dict[str, Any]
) -> dict[str, Any]:
    """Audit event count and 360 freeze-frame count for one StatsBomb match."""
    ev_path = statsbomb_dir / "events" / f"{match_id}.json"
    lu_path = statsbomb_dir / "lineups" / f"{match_id}.json"
    ts_path = statsbomb_dir / "three-sixty" / f"{match_id}.json"

    events = json.loads(ev_path.read_text(encoding="utf-8"))
    freeze_frames = json.loads(ts_path.read_text(encoding="utf-8"))
    total_bytes = ev_path.stat().st_size + lu_path.stat().st_size + ts_path.stat().st_size

    home = meta.get("home_team", {}).get("home_team_name", "?")
    away = meta.get("away_team", {}).get("away_team_name", "?")
    return {
        "provider": "StatsBomb 360",
        "match_id": match_id,
        "fixture": f"{home} vs {away}",
        "event_count": len(events),
        "freeze_frames": len(freeze_frames),
        "disk_mb": round(total_bytes / (1024**2), 2),
    }


def _coord_sys_label(coord_sys: Any) -> str:
    """Return a clean provider/class label for a kloppy coordinate system."""
    provider = getattr(coord_sys, "provider", None)
    if provider is not None:
        return str(getattr(provider, "name", provider))
    return type(coord_sys).__name__


def run_kloppy_smoke_tests(raw_dir: Path, sc_match_id: str, sb_match_id: str) -> dict[str, Any]:
    """Run read-only kloppy ingestion smoke tests across Metrica, SkillCorner, and StatsBomb."""
    from kloppy import metrica, skillcorner, statsbomb

    print("\n[Verify] Running kloppy ingestion smoke tests...", flush=True)
    results: dict[str, Any] = {}

    # 1. Metrica Sample_Game_1 (CSV)
    m1_dir = raw_dir / "metrica" / "Sample_Game_1"
    m1_ds = metrica.load_tracking_csv(
        home_data=m1_dir / "Sample_Game_1_RawTrackingData_Home_Team.csv",
        away_data=m1_dir / "Sample_Game_1_RawTrackingData_Away_Team.csv",
        limit=500,
    )
    m1_df = m1_ds.to_df()
    results["metrica_sample_game_1"] = {
        "status": "PASS",
        "frame_rate": m1_ds.metadata.frame_rate,
        "pitch_dims": f"{m1_ds.metadata.pitch_dimensions.pitch_length}x{m1_ds.metadata.pitch_dimensions.pitch_width}",
        "coordinate_system": _coord_sys_label(m1_ds.metadata.coordinate_system),
        "sampled_frames": len(m1_ds.records),
        "df_shape": list(m1_df.shape),
    }
    print(
        f"  [PASS] kloppy.metrica (Sample_Game_1): fps={m1_ds.metadata.frame_rate}, "
        f"sampled={len(m1_ds.records)}, df_shape={m1_df.shape}"
    )

    # 2. Metrica Sample_Game_3 (EPTS)
    m3_dir = raw_dir / "metrica" / "Sample_Game_3"
    m3_ds = metrica.load_tracking_epts(
        meta_data=m3_dir / "Sample_Game_3_metadata.xml",
        raw_data=m3_dir / "Sample_Game_3_tracking.txt",
        limit=500,
    )
    results["metrica_sample_game_3_epts"] = {
        "status": "PASS",
        "frame_rate": m3_ds.metadata.frame_rate,
        "sampled_frames": len(m3_ds.records),
    }
    print(
        f"  [PASS] kloppy.metrica (Sample_Game_3 EPTS): fps={m3_ds.metadata.frame_rate}, "
        f"sampled={len(m3_ds.records)}"
    )

    # 3. SkillCorner
    sc_dir = raw_dir / "skillcorner" / "matches" / sc_match_id
    sc_ds = skillcorner.load(
        meta_data=sc_dir / f"{sc_match_id}_match.json",
        raw_data=sc_dir / f"{sc_match_id}_tracking_extrapolated.jsonl",
        include_empty_frames=False,
        limit=500,
    )
    sc_df = sc_ds.to_df()
    results[f"skillcorner_{sc_match_id}"] = {
        "status": "PASS",
        "frame_rate": sc_ds.metadata.frame_rate,
        "pitch_dims": f"{sc_ds.metadata.pitch_dimensions.pitch_length}x{sc_ds.metadata.pitch_dimensions.pitch_width}",
        "coordinate_system": _coord_sys_label(sc_ds.metadata.coordinate_system),
        "sampled_frames": len(sc_ds.records),
        "df_shape": list(sc_df.shape),
    }
    print(
        f"  [PASS] kloppy.skillcorner ({sc_match_id}): fps={sc_ds.metadata.frame_rate}, "
        f"pitch={results[f'skillcorner_{sc_match_id}']['pitch_dims']}, "
        f"sampled={len(sc_ds.records)}, df_shape={sc_df.shape}"
    )

    # 4. StatsBomb 360
    sb_dir = raw_dir / "statsbomb"
    sb_ds = statsbomb.load(
        event_data=sb_dir / "events" / f"{sb_match_id}.json",
        lineup_data=sb_dir / "lineups" / f"{sb_match_id}.json",
        three_sixty_data=sb_dir / "three-sixty" / f"{sb_match_id}.json",
    )
    sb_df = sb_ds.to_df()
    results[f"statsbomb_{sb_match_id}"] = {
        "status": "PASS",
        "events_loaded": len(sb_ds.records),
        "df_shape": list(sb_df.shape),
    }
    print(
        f"  [PASS] kloppy.statsbomb ({sb_match_id} + 360): events={len(sb_ds.records)}, "
        f"df_shape={sb_df.shape}"
    )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pull and verify Tactical-AI open datasets.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloads and run inventory + kloppy smoke tests only.",
    )
    parser.add_argument(
        "--skip-statsbomb",
        action="store_true",
        help="Skip StatsBomb 360 download.",
    )
    parser.add_argument(
        "--skillcorner-limit",
        type=int,
        default=None,
        help="Optional cap on SkillCorner matches to pull (default: None = all matches).",
    )
    parser.add_argument(
        "--skillcorner-all",
        action="store_true",
        help="Alias to pull all SkillCorner matches listed in matches.json (already the default).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")

    raw_env_dir = os.getenv("TACTICAL_DATA_DIR", "./data")
    data_dir = Path(raw_env_dir)
    if not data_dir.is_absolute():
        data_dir = (repo_root / data_dir).resolve()

    raw_dir = data_dir / "raw"
    metrica_dir = raw_dir / "metrica"
    skillcorner_dir = raw_dir / "skillcorner"
    statsbomb_dir = raw_dir / "statsbomb"

    print(f"Resolved TACTICAL_DATA_DIR -> {data_dir}", flush=True)

    sc_limit = None if args.skillcorner_all else args.skillcorner_limit
    if not args.verify_only:
        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
            pull_metrica(client, metrica_dir, force=args.force)
            pull_skillcorner(client, skillcorner_dir, force=args.force, limit=sc_limit)
            if not args.skip_statsbomb:
                pull_statsbomb(client, statsbomb_dir, force=args.force, max_matches=5)

    # Full Inventory Audit
    print("\n[Audit] Computing match-level inventory statistics...", flush=True)
    metrica_audit = [
        _audit_metrica_match(metrica_dir / gid, gid)
        for gid in ("Sample_Game_1", "Sample_Game_2", "Sample_Game_3")
        if (metrica_dir / gid).exists()
    ]

    sc_matches_meta = json.loads((skillcorner_dir / "matches.json").read_text(encoding="utf-8"))
    skillcorner_audit = []
    for m in sc_matches_meta:
        mid = str(m["id"])
        mdir = skillcorner_dir / "matches" / mid
        trk_file = mdir / f"{mid}_tracking_extrapolated.jsonl"
        if trk_file.exists() and not _is_lfs_pointer(trk_file) and trk_file.stat().st_size > 1024:
            skillcorner_audit.append(_audit_skillcorner_match(mdir, mid, m))

    statsbomb_audit: list[dict[str, Any]] = []
    wc_path = statsbomb_dir / "matches" / "43" / "106.json"
    if wc_path.exists():
        wc_meta_map = {
            str(m["match_id"]): m for m in json.loads(wc_path.read_text(encoding="utf-8"))
        }
        for ts_file in sorted((statsbomb_dir / "three-sixty").glob("*.json")):
            mid = ts_file.stem
            if mid in wc_meta_map:
                statsbomb_audit.append(_audit_statsbomb_match(statsbomb_dir, mid, wc_meta_map[mid]))

    first_sc_id = skillcorner_audit[0]["match_id"]
    first_sb_id = statsbomb_audit[0]["match_id"] if statsbomb_audit else "3869685"
    kloppy_checks = run_kloppy_smoke_tests(raw_dir, first_sc_id, first_sb_id)

    total_native_frames = sum(x["native_frames"] for x in metrica_audit) + sum(
        x["native_frames"] for x in skillcorner_audit
    )
    total_10hz_frames = sum(x["frames_at_10hz_equiv"] for x in metrica_audit) + sum(
        x["frames_at_10hz_equiv"] for x in skillcorner_audit
    )
    total_non_empty_10hz = sum(x["frames_at_10hz_equiv"] for x in metrica_audit) + sum(
        x["non_empty_frames"] for x in skillcorner_audit
    )
    total_disk_mb = (
        sum(x["disk_mb"] for x in metrica_audit)
        + sum(x["disk_mb"] for x in skillcorner_audit)
        + sum(x["disk_mb"] for x in statsbomb_audit)
    )

    audit_payload = {
        "data_dir": str(data_dir),
        "summary": {
            "metrica_matches": len(metrica_audit),
            "skillcorner_matches": len(skillcorner_audit),
            "statsbomb_360_matches": len(statsbomb_audit),
            "total_native_tracking_frames": total_native_frames,
            "total_10hz_equivalent_frames": total_10hz_frames,
            "total_non_empty_10hz_frames": total_non_empty_10hz,
            "total_disk_mb": round(total_disk_mb, 2),
        },
        "metrica": metrica_audit,
        "skillcorner": skillcorner_audit,
        "statsbomb": statsbomb_audit,
        "kloppy_smoke_tests": kloppy_checks,
    }

    audit_path = raw_dir / "inventory_audit.json"
    audit_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("DATASET AUDIT SUMMARY")
    print("=" * 72)
    print(f"  Metrica Matches        : {len(metrica_audit)}")
    print(f"  SkillCorner Matches    : {len(skillcorner_audit)}")
    print(f"  StatsBomb 360 Matches  : {len(statsbomb_audit)}")
    print(f"  Native Tracking Frames : {total_native_frames:,}")
    print(f"  10 Hz Equiv. Frames    : {total_10hz_frames:,}")
    print(f"  Non-Empty 10 Hz Frames : {total_non_empty_10hz:,}")
    print(f"  Total Raw Disk Usage   : {total_disk_mb:.2f} MB")
    print(f"  Audit Report Written   : {audit_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
