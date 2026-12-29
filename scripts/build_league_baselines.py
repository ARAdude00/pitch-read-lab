#!/usr/bin/env python3
"""Offline ETL pipeline to build compact, pre-aggregated MLB Statcast league Parquet baselines.

Examples:
    python3 scripts/build_league_baselines.py --seasons 2026
    python3 scripts/build_league_baselines.py --seasons 2024 2025 2026
"""

from __future__ import annotations

import argparse
import gc
import io
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import (
    ALL_COUNTS,
    LEAGUE_DATA_DIR,
    LEAGUE_PARQUET_FILES,
    OPTIONAL_LEAGUE_PARQUET_FILES,
    SAVANT_HEADERS,
    SAVANT_STATCAST_COLS,
)
from src.data_loaders import enrich_statcast_df
from src.metrics import (
    build_team_count_pitch_from_flags,
    downcast_additive_table,
    get_additive_agg_specs,
    prepare_additive_pitch_flags,
)

SAVANT_ROW_CAP_THRESHOLD = 24000


def _build_date_chunks(season: int, chunk_days: int = 4) -> list[tuple[date, date]]:
    start = date(season, 3, 18)
    end = date(season, 10, 5)
    chunks: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=chunk_days - 1))
        chunks.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return chunks


def _fetch_chunk_raw(season: int, d1: date, d2: date, max_retries: int = 4) -> pd.DataFrame:
    d1_str = d1.isoformat()
    d2_str = d2.isoformat()
    url = (
        "https://baseballsavant.mlb.com/statcast_search/csv"
        f"?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium=&hfBBL=&hfNewZones=&hfGT=R%7C"
        f"&hfC=&hfSea={season}%7C&hfSit=&player_type=pitcher&hfOuts=&opponent=&pitcher_throws="
        f"&batter_stands=&hfSA=&game_date_gt={d1_str}&game_date_lt={d2_str}&hfInfield=&team="
        f"&position=&hfOutfield=&hfRO=&home_road=&hfFlag=&hfPull=&metric_1=&hfInn="
        f"&min_pitches=0&min_results=0&group_by=name&sort_col=pitches"
        f"&player_event_sort=h_launch_speed&sort_order=desc&min_abs=0&type=details&"
    )
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=SAVANT_HEADERS, timeout=90)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait_s = 2.0 * (2 ** attempt) + random.uniform(0.2, 1.0)
                print(f"  [retry {attempt + 1}/{max_retries}] {d1_str}..{d2_str} HTTP {resp.status_code}, sleeping {wait_s:.1f}s", flush=True)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            raw_bytes = resp.content
            head = raw_bytes[:128].lstrip(b"\xef\xbb\xbf \t\r\n")
            if not head:
                return pd.DataFrame()
            if head.startswith(b"<"):
                wait_s = 2.0 * (2 ** attempt) + random.uniform(0.2, 1.0)
                print(f"  [retry {attempt + 1}/{max_retries}] {d1_str}..{d2_str} HTML response, sleeping {wait_s:.1f}s", flush=True)
                time.sleep(wait_s)
                continue
            df_chunk = pd.read_csv(
                io.BytesIO(raw_bytes),
                low_memory=False,
                encoding="utf-8-sig",
                usecols=lambda c: str(c).strip().lstrip("\ufeff") in SAVANT_STATCAST_COLS,
            )
            del raw_bytes
            df_chunk.columns = [str(c).strip().lstrip("\ufeff") for c in df_chunk.columns]
            return df_chunk
        except Exception as exc:
            if attempt == max_retries - 1:
                print(f"  [FAILED] {d1_str}..{d2_str}: {exc}", flush=True)
                return pd.DataFrame()
            wait_s = 2.0 * (2 ** attempt) + random.uniform(0.2, 1.0)
            print(f"  [retry {attempt + 1}/{max_retries}] {d1_str}..{d2_str} error ({exc}), sleeping {wait_s:.1f}s", flush=True)
            time.sleep(wait_s)
    return pd.DataFrame()


def fetch_chunk_with_bisection(season: int, d1: date, d2: date) -> list[pd.DataFrame]:
    """Fetch a date range, recursively bisecting if rows hit Savant's ~25k cap."""
    df_c = _fetch_chunk_raw(season, d1, d2)
    n_rows = len(df_c)
    if n_rows >= SAVANT_ROW_CAP_THRESHOLD and d1 < d2:
        mid = d1 + timedelta(days=(d2 - d1).days // 2)
        print(
            f"  [bisect] {d1}..{d2} returned {n_rows:,} rows (>= {SAVANT_ROW_CAP_THRESHOLD:,}); "
            f"splitting into {d1}..{mid} and {mid + timedelta(days=1)}..{d2}",
            flush=True,
        )
        left = fetch_chunk_with_bisection(season, d1, mid)
        right = fetch_chunk_with_bisection(season, mid + timedelta(days=1), d2)
        return left + right
    return [df_c] if n_rows > 0 else []


def download_season_raw(season: int, workers: int = 4, chunk_days: int = 4) -> pd.DataFrame:
    chunks = _build_date_chunks(season, chunk_days=chunk_days)
    print(f"Downloading {season} regular season in {len(chunks)} chunks ({chunk_days}-day windows, {workers} workers)...", flush=True)
    t0 = time.time()
    frames: list[pd.DataFrame] = []
    done_n = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_chunk_with_bisection, season, d1, d2): (d1, d2) for d1, d2 in chunks}
        for fut in as_completed(futures):
            d1, d2 = futures[fut]
            res_list = fut.result()
            done_n += 1
            rows_added = sum(len(x) for x in res_list)
            frames.extend(res_list)
            if done_n % 10 == 0 or done_n == len(chunks):
                print(
                    f"  [{season}] {done_n}/{len(chunks)} chunks done ({d1}..{d2}: {rows_added:,} rows) | elapsed {time.time() - t0:.1f}s",
                    flush=True,
                )

    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    if "game_type" in raw.columns:
        raw = raw[raw["game_type"] == "R"].copy()
    if {"game_pk", "at_bat_number", "pitch_number"}.issubset(raw.columns):
        raw = raw.drop_duplicates(subset=["game_pk", "at_bat_number", "pitch_number"]).copy()

    print(f"  [{season}] Downloaded {len(raw):,} unique regular-season pitches in {time.time() - t0:.1f}s", flush=True)
    return raw


def build_season_tables(df: pd.DataFrame, season: int, sample_per_season: int = 18000) -> dict[str, pd.DataFrame]:
    """Compute the 5 compact league baseline tables for one enriched season."""
    df = df[df["count_str"].isin(ALL_COUNTS)].copy()
    df["season"] = np.int16(season)

    flags = prepare_additive_pitch_flags(df, include_pitcher_cols=True)
    co_spec, seq_spec, lb_spec = get_additive_agg_specs()

    # 1. league_count_outcomes
    co_keys = ["season", "count_str", "stand", "p_throws", "staff_role", "base_bucket", "pitch_name"]
    co = downcast_additive_table(flags.groupby(co_keys, as_index=False, observed=True).agg(**co_spec))

    # 2. league_sequencing
    seq_keys = [
        "season", "count_str", "stand", "p_throws", "staff_role", "base_bucket",
        "prev_pitch", "prev_height", "prev_result", "pitch_name",
    ]
    seq = downcast_additive_table(flags.groupby(seq_keys, as_index=False, observed=True).agg(**seq_spec))

    # 3. league_location_sample (stratified proportional sample, chronologically sorted)
    total_n = len(df)
    target_n = min(sample_per_season, total_n)
    strat_cols = ["count_str", "stand", "role_code"]
    frac = target_n / max(1, total_n)
    rng = np.random.default_rng(42 + season)
    sample_indices: list[np.ndarray] = []
    for _, grp_idx in df.groupby(strat_cols, observed=True).groups.items():
        arr = np.asarray(grp_idx)
        k_take = max(1, int(round(len(arr) * frac)))
        k_take = min(k_take, len(arr))
        chosen = rng.choice(arr, size=k_take, replace=False)
        sample_indices.append(chosen)
    chosen_idx = np.concatenate(sample_indices)
    if len(chosen_idx) > target_n:
        chosen_idx = rng.choice(chosen_idx, size=target_n, replace=False)
    loc_raw = df.loc[chosen_idx].copy()
    sort_cols = [c for c in ("game_date", "game_pk", "at_bat_number", "pitch_number") if c in loc_raw.columns]
    if sort_cols:
        loc_raw = loc_raw.sort_values(sort_cols).reset_index(drop=True)

    loc = pd.DataFrame(
        {
            "season": loc_raw["season"].astype(np.int16),
            "stand": loc_raw["stand"].astype(str),
            "p_throws": loc_raw["p_throws"].astype(str),
            "staff_role": loc_raw["role_code"].astype(str),
            "base_bucket": loc_raw["base_bucket"].astype(str),
            "r1": loc_raw["r1"].astype(np.int8),
            "r2": loc_raw["r2"].astype(np.int8),
            "r3": loc_raw["r3"].astype(np.int8),
            "balls": loc_raw["balls"].fillna(0).astype(np.int8),
            "strikes": loc_raw["strikes"].fillna(0).astype(np.int8),
            "outs_when_up": loc_raw["outs_when_up"].fillna(0).astype(np.int8),
            "pitch_number": loc_raw["pitch_number"].fillna(1).astype(np.int8),
            "tto": loc_raw["tto"].astype(object).fillna("1st").astype(str),
            "opp_team": loc_raw["opp_team"].astype(object).fillna("UNK").astype(str),
            "count_str": loc_raw["count_str"].astype(str),
            "count_grp": loc_raw["count_grp"].astype(str),
            "prev_pitch": loc_raw["prev_pitch"].astype(str),
            "prev_height": loc_raw["prev_height"].astype(str),
            "prev_result": loc_raw["prev_result"].astype(str),
            "pitch_name": loc_raw["pitch_name"].astype(str),
            "plate_x": loc_raw["plate_x"].astype(np.float32),
            "plate_z": loc_raw["plate_z"].astype(np.float32),
            "sz_top": loc_raw["sz_top"].fillna(3.5).astype(np.float32),
            "sz_bot": loc_raw["sz_bot"].fillna(1.5).astype(np.float32),
            "target_quad": loc_raw["target_quad"].astype(str),
            "is_whiff": loc_raw["is_whiff"].astype(bool),
            "is_called_strike": loc_raw["is_called_strike"].astype(bool),
            "is_bip": (
                loc_raw["is_bip"].astype(bool)
                if "is_bip" in loc_raw.columns
                else (loc_raw["description"].astype(str) == "hit_into_play")
            ),
            "is_csw": loc_raw["is_csw"].astype(bool),
            "pitcher_rv": loc_raw["pitcher_rv"].astype(np.float32),
            "pitcher_xrv": (
                loc_raw["pitcher_xrv"].astype(np.float32)
                if "pitcher_xrv" in loc_raw.columns
                else loc_raw["pitcher_rv"].astype(np.float32)
            ),
            "events": loc_raw["events"].astype(object).fillna("").astype(str),
        }
    )

    # 4. league_team_staff_summary
    team_keys = ["season", "pitching_team", "staff_role", "p_throws", "stand", "count_grp"]
    team_sum = downcast_additive_table(flags.groupby(team_keys, as_index=False, observed=True).agg(**lb_spec))

    # 5. league_pitcher_leaderboard (>= 50 pitches in season)
    p_counts = flags.groupby("pitcher", observed=True)["pitches"].sum()
    qual_ids = p_counts[p_counts >= 50].index
    p_flags = flags[flags["pitcher"].isin(qual_ids)].copy()

    # Assign primary team per pitcher in season for clean display
    p_team_mode = (
        p_flags.groupby(["pitcher", "pitching_team"], as_index=False, observed=True)["pitches"]
        .sum()
        .sort_values("pitches", ascending=False)
        .drop_duplicates("pitcher")
        .set_index("pitcher")["pitching_team"]
    )
    p_name_map = p_flags.groupby("pitcher", observed=True)["pitcher_name"].last()
    p_flags["pitching_team"] = p_flags["pitcher"].map(p_team_mode)
    p_flags["pitcher_name"] = p_flags["pitcher"].map(p_name_map)

    pit_keys = ["season", "pitcher", "pitcher_name", "pitching_team", "staff_role", "p_throws", "stand", "count_grp"]
    pit_sum = downcast_additive_table(p_flags.groupby(pit_keys, as_index=False, observed=True).agg(**lb_spec))

    # Compact categorical/int dtypes before Parquet write
    for tbl in (co, seq, loc, team_sum, pit_sum):
        downcast_additive_table(tbl)

    return {
        "count_outcomes": co,
        "sequencing": seq,
        "location_sample": loc,
        "team_staff_summary": team_sum,
        "pitcher_leaderboard": pit_sum,
    }


def build_team_count_pitch_table(df: pd.DataFrame, season: int) -> pd.DataFrame:
    """Build compact team x count x pitch additive summary (< 5 MB across 3 MLB seasons)."""
    work = df[df["count_str"].isin(ALL_COUNTS)].copy()
    work["season"] = np.int16(season)
    flags = prepare_additive_pitch_flags(work, include_pitcher_cols=False)
    return build_team_count_pitch_from_flags(flags)


def merge_and_write_parquet(
    new_tables_by_key: dict[str, list[pd.DataFrame]],
    built_seasons: list[int],
    output_dir: Path,
    overwrite_all: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    print("\nWriting Parquet files to:", output_dir, flush=True)

    active_files = dict(LEAGUE_PARQUET_FILES)
    for opt_k, opt_fname in OPTIONAL_LEAGUE_PARQUET_FILES.items():
        if new_tables_by_key.get(opt_k):
            active_files[opt_k] = opt_fname

    for key, fname in active_files.items():
        path = output_dir / fname
        parts: list[pd.DataFrame] = []
        if not overwrite_all and path.exists():
            existing = pd.read_parquet(path)
            if "season" in existing.columns:
                existing = existing[~existing["season"].isin(built_seasons)].copy()
            if not existing.empty:
                parts.append(existing)
        parts.extend(new_tables_by_key.get(key, []))
        if not parts:
            print(f"  [skip] {fname} (no rows)", flush=True)
            continue

        merged = pd.concat(parts, ignore_index=True)
        if "season" in merged.columns:
            merged = merged.sort_values("season", kind="mergesort").reset_index(drop=True)
        # Convert low-cardinality string columns to category/dictionary-friendly types
        for col in merged.select_dtypes(include=["object", "str"]).columns:
            merged[col] = merged[col].astype("category")

        tmp_path = output_dir / f".{fname}.tmp"
        merged.to_parquet(
            tmp_path,
            index=False,
            engine="pyarrow",
            compression="zstd",
            row_group_size=25000,
        )
        tmp_path.replace(path)

        size_bytes = path.stat().st_size
        total_bytes += size_bytes
        seasons_present = sorted(int(s) for s in merged["season"].unique().tolist())
        print(
            f"  [saved] {fname:35s} | rows={len(merged):>9,} | seasons={seasons_present} | size={size_bytes / (1024 * 1024):.2f} MB",
            flush=True,
        )

    print(f"Total league Parquet size: {total_bytes / (1024 * 1024):.2f} MB", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pre-aggregated MLB Statcast league baseline Parquet files.")
    parser.add_argument("--seasons", nargs="+", type=int, default=[2024, 2025, 2026], help="Season years to download and aggregate.")
    parser.add_argument("--output-dir", type=Path, default=LEAGUE_DATA_DIR, help="Output directory for Parquet files.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel chunk download workers.")
    parser.add_argument("--chunk-days", type=int, default=4, help="Date window size in days per Savant request.")
    parser.add_argument("--sample-per-season", type=int, default=18000, help="Stratified location sample size per season.")
    parser.add_argument("--overwrite-all", action="store_true", help="Replace existing Parquet files instead of merging seasons.")
    parser.add_argument("--skip-team-count-pitch", action="store_true", help="Skip generating optional league_team_count_pitch.parquet.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seasons = sorted(set(args.seasons))
    t_start = time.time()

    all_keys = {**LEAGUE_PARQUET_FILES, **OPTIONAL_LEAGUE_PARQUET_FILES}
    new_tables_by_key: dict[str, list[pd.DataFrame]] = {k: [] for k in all_keys}
    built_seasons: list[int] = []

    for yr in seasons:
        raw = download_season_raw(yr, workers=args.workers, chunk_days=args.chunk_days)
        if raw.empty:
            print(f"  [warn] No data downloaded for season {yr}; skipping.", flush=True)
            continue

        print(f"  [{yr}] Enriching {len(raw):,} pitches...", flush=True)
        enriched = enrich_statcast_df(raw, keep_sort_ids=True)
        del raw
        gc.collect()

        print(f"  [{yr}] Building 5 pre-aggregated tables (after plate_x/z filter: {len(enriched):,} pitches)...", flush=True)
        tables = build_season_tables(enriched, season=yr, sample_per_season=args.sample_per_season)
        if not args.skip_team_count_pitch:
            tcp_tbl = build_team_count_pitch_table(enriched, season=yr)
            if not tcp_tbl.empty:
                tables["team_count_pitch"] = tcp_tbl
        del enriched
        gc.collect()

        for k, tbl in tables.items():
            new_tables_by_key[k].append(tbl)
            print(f"    - {k}: {len(tbl):,} rows", flush=True)
        built_seasons.append(yr)

    if not built_seasons:
        print("No seasons built. Exiting with error.", flush=True)
        return 1

    merge_and_write_parquet(
        new_tables_by_key=new_tables_by_key,
        built_seasons=built_seasons,
        output_dir=args.output_dir,
        overwrite_all=args.overwrite_all,
    )
    print(f"\nDone! Built seasons {built_seasons} in {time.time() - t_start:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
