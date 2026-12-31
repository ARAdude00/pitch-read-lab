import ctypes
import gc
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.constants import (
    LEAGUE_DATA_DIR,
    LEAGUE_PARQUET_FILES,
    OPTIONAL_LEAGUE_PARQUET_FILES,
    PA_EVENTS,
    SAVANT_HEADERS,
    SAVANT_STATCAST_COLS,
    SWING_DESCS,
    WHIFF_DESCS,
    assign_base_bucket,
    bucket_result,
    canonical_pitch_name,
    count_group,
    format_player_name,
    normalize_team_code,
    pitch_family,
)


def _release_memory() -> None:
    """Release Python GC objects, PyArrow buffers, and glibc heap arenas when available."""
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def fetch_savant_csv(
    url: str,
    timeout: int = 30,
    usecols: set[str] | None = None,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch a Baseball Savant CSV endpoint using BytesIO to avoid multi-copy text spikes."""
    for attempt in range(max_retries):
        resp = None
        raw_bytes = None
        try:
            resp = requests.get(url, headers=SAVANT_HEADERS, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                return pd.DataFrame()
            resp.raise_for_status()
            raw_bytes = resp.content
            del resp
            resp = None

            head = raw_bytes[:128].lstrip(b"\xef\xbb\xbf \t\r\n")
            if not head or head.startswith(b"<"):
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                return pd.DataFrame()

            read_kwargs: dict = {"low_memory": False, "encoding": "utf-8-sig"}
            if usecols is not None:
                read_kwargs["usecols"] = lambda c: str(c).strip().lstrip("\ufeff") in usecols
            df_csv = pd.read_csv(io.BytesIO(raw_bytes), **read_kwargs)
            del raw_bytes
            raw_bytes = None
            df_csv.columns = [str(c).strip().lstrip("\ufeff") for c in df_csv.columns]
            return df_csv
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
                continue
            return pd.DataFrame()
        finally:
            if raw_bytes is not None:
                del raw_bytes
            if resp is not None:
                del resp
    return pd.DataFrame()


def extract_player_name_col(df_csv: pd.DataFrame) -> pd.Series:
    for col in ("last_name, first_name", "player_name", "name"):
        if col in df_csv.columns:
            return df_csv[col].apply(format_player_name)
    if "first_name" in df_csv.columns and "last_name" in df_csv.columns:
        return (
            df_csv["first_name"].astype(str).str.strip()
            + " "
            + df_csv["last_name"].astype(str).str.strip()
        )
    return pd.Series(["Unknown"] * len(df_csv), index=df_csv.index)


def enrich_statcast_df(df: pd.DataFrame, keep_sort_ids: bool = False) -> pd.DataFrame:
    """Standardize, enrich, and downcast raw Statcast pitch-level data."""
    if df.empty:
        return df

    keep_present = [c for c in df.columns if c in SAVANT_STATCAST_COLS]
    df = df[keep_present].copy()

    if {"game_pk", "at_bat_number", "pitch_number"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["game_pk", "at_bat_number", "pitch_number"])

    sort_cols = [c for c in ("game_date", "game_pk", "at_bat_number", "pitch_number") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).copy()

    if "pitch_name" in df.columns:
        pitch_src = df["pitch_name"]
        if "pitch_type" in df.columns:
            pitch_src = pitch_src.fillna(df["pitch_type"])
        df["pitch_name"] = pitch_src.fillna("Unknown").apply(canonical_pitch_name)
    elif "pitch_type" in df.columns:
        df["pitch_name"] = df["pitch_type"].fillna("Unknown").apply(canonical_pitch_name)
    else:
        df["pitch_name"] = "Unknown"

    for col in (
        "balls", "strikes", "outs_when_up", "inning", "plate_x", "plate_z", "sz_top", "sz_bot",
        "batter", "pitcher", "launch_speed", "launch_angle", "estimated_ba_using_speedangle",
        "estimated_woba_using_speedangle", "estimated_slg_using_speedangle",
        "woba_value", "woba_denom", "hit_distance_sc", "launch_speed_angle", "game_year",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    for bcol in ("on_1b", "on_2b", "on_3b"):
        if bcol not in df.columns:
            df[bcol] = np.nan

    if "bb_type" not in df.columns:
        df["bb_type"] = np.nan
    if "p_throws" not in df.columns:
        df["p_throws"] = "R"
    else:
        df["p_throws"] = df["p_throws"].fillna("R").astype(str)
    if "stand" not in df.columns:
        df["stand"] = "R"
    else:
        df["stand"] = df["stand"].fillna("R").astype(str)
    if "description" not in df.columns:
        df["description"] = ""
    if "events" not in df.columns:
        df["events"] = np.nan

    # Season year column
    if "game_date" in df.columns and df["game_date"].notna().any():
        parsed_yr = pd.to_numeric(df["game_date"].astype(str).str.slice(0, 4), errors="coerce")
        df["season"] = parsed_yr.fillna(df["game_year"]).fillna(0).astype(np.int16)
    else:
        df["season"] = df["game_year"].fillna(0).astype(np.int16)

    if "player_name" in df.columns and df["player_name"].notna().any():
        df["pitcher_name"] = df["player_name"].fillna("Unknown").apply(format_player_name)
    else:
        df["pitcher_name"] = df["pitcher"].apply(
            lambda x: f"Pitcher {int(x)}" if pd.notna(x) else "Unknown"
        )

    if "delta_run_exp" in df.columns:
        df["delta_run_exp"] = pd.to_numeric(df["delta_run_exp"], errors="coerce")
    else:
        df["delta_run_exp"] = np.nan

    # Positive pitcher_rv = runs SAVED by pitcher; negative = runs allowed
    df["pitcher_rv"] = -df["delta_run_exp"]

    # Pitching team vs opponent team (Top = home pitches / away bats; Bot = away pitches / home bats)
    if {"inning_topbot", "home_team", "away_team"}.issubset(df.columns):
        raw_p_team = np.where(df["inning_topbot"] == "Top", df["home_team"], df["away_team"])
        raw_o_team = np.where(df["inning_topbot"] == "Top", df["away_team"], df["home_team"])
        df["pitching_team"] = pd.Series(raw_p_team, index=df.index).map(normalize_team_code)
        df["opp_team"] = pd.Series(raw_o_team, index=df.index).map(normalize_team_code)
    else:
        df["pitching_team"] = "UNK"
        df["opp_team"] = "UNK"

    # Identify Starter (SP) vs Reliever (RP) per game_pk (1st pitcher of inning 1 for pitching_team)
    first_pitches = (
        df.sort_values(["game_pk", "inning", "at_bat_number", "pitch_number"])
        .groupby(["game_pk", "pitching_team"], as_index=False)
        .first()[["game_pk", "pitching_team", "pitcher", "inning"]]
    )
    first_pitches["starter_id"] = np.where(first_pitches["inning"] == 1, first_pitches["pitcher"], np.nan)
    df = df.merge(
        first_pitches[["game_pk", "pitching_team", "starter_id"]],
        on=["game_pk", "pitching_team"],
        how="left",
    )
    df["role_code"] = np.where(df["pitcher"] == df["starter_id"], "SP", "RP")
    df["staff_role"] = np.where(df["role_code"] == "SP", "Starter (SP)", "Reliever (RP)")
    df = df.drop(columns=["starter_id"])

    # Clean count string (e.g., "1-2")
    valid_cnt = df["balls"].notna() & df["strikes"].notna()
    df["count_str"] = ""
    df.loc[valid_cnt, "count_str"] = (
        df.loc[valid_cnt, "balls"].astype(int).astype(str)
        + "-"
        + df.loc[valid_cnt, "strikes"].astype(int).astype(str)
    )
    df["count_grp"] = [
        count_group(int(b), int(s)) if pd.notna(b) and pd.notna(s) else "Other"
        for b, s in zip(df["balls"], df["strikes"])
    ]

    # Disjoint base bucket + runner indicators
    df["base_bucket"] = assign_base_bucket(df["on_1b"], df["on_2b"], df["on_3b"])
    df["r1"] = df["on_1b"].notna().astype(np.int8)
    df["r2"] = df["on_2b"].notna().astype(np.int8)
    df["r3"] = df["on_3b"].notna().astype(np.int8)

    # Times Through the Order per (game_pk, pitcher, batter)
    pa_order = (
        df[["game_pk", "pitcher", "batter", "at_bat_number"]]
        .drop_duplicates()
        .sort_values(["game_pk", "at_bat_number"])
    )
    pa_order["tto_num"] = pa_order.groupby(["game_pk", "pitcher", "batter"]).cumcount() + 1
    pa_order["tto"] = np.select(
        [pa_order["tto_num"] >= 3, pa_order["tto_num"] == 1],
        ["3rd+", "1st"],
        default="2nd",
    )
    df = df.merge(
        pa_order[["game_pk", "pitcher", "at_bat_number", "tto"]],
        on=["game_pk", "pitcher", "at_bat_number"],
        how="left",
    )

    # Pitch height & batter-relative quadrant (catcher's view: -x = RHB box, +x = LHB box)
    sz_top = df["sz_top"].fillna(3.5)
    sz_bot = df["sz_bot"].fillna(1.5)
    zone_h = (sz_top - sz_bot).clip(lower=1.0)
    df["pitch_height"] = np.select(
        [df["plate_z"] >= (sz_top - zone_h / 3), df["plate_z"] <= (sz_bot + zone_h / 3)],
        ["Up / Elevated", "Down / Low"],
        default="Middle",
    )
    short_h = np.select(
        [df["plate_z"] >= (sz_top - zone_h / 3), df["plate_z"] <= (sz_bot + zone_h / 3)],
        ["Up", "Down"],
        default="Mid",
    )
    inside_sign = np.where(df["stand"] == "L", -1.0, 1.0)
    adj_x = df["plate_x"] * inside_sign
    horiz = np.select(
        [adj_x <= -0.28, adj_x >= 0.28],
        ["In", "Away"],
        default="Mid",
    )
    df["target_quad"] = [
        "Middle / Heart" if (h == "Mid" and x == "Mid") else f"{h} & {x}"
        for h, x in zip(short_h, horiz)
    ]
    df["in_zone"] = (
        df["plate_x"].abs().le(0.83)
        & df["plate_z"].ge(sz_bot)
        & df["plate_z"].le(sz_top)
    )

    # Outcome & swing flags
    df["pitch_result"] = df["description"].fillna("").apply(bucket_result)
    df["is_swing"] = df["description"].isin(SWING_DESCS)
    df["is_whiff"] = df["description"].isin(WHIFF_DESCS)
    df["is_called_strike"] = df["description"].eq("called_strike")
    df["is_take"] = ~df["is_swing"]
    df["is_ball"] = df["is_take"] & (~df["is_called_strike"])
    df["is_foul"] = df["description"].isin({"foul", "foul_bunt"})
    df["is_bip"] = df["description"].eq("hit_into_play")
    df["is_csw"] = df["is_whiff"] | df["is_called_strike"]
    df["is_pa_end"] = df["events"].isin(PA_EVENTS)

    # Luck-adjusted expected run value (positive = runs saved by pitcher)
    bip_xw_mask = (
        df["is_bip"]
        & df["estimated_woba_using_speedangle"].notna()
        & df["woba_value"].notna()
        & df["delta_run_exp"].notna()
    )
    df["pitcher_xrv"] = np.where(
        bip_xw_mask,
        -(df["delta_run_exp"] + (df["estimated_woba_using_speedangle"] - df["woba_value"]) / 1.22),
        df["pitcher_rv"],
    )

    # PA-level xwOBA value (Statcast convention: xwOBA on BIP when available, else woba_value for K/BB/HBP/BIP)
    is_woba_pa = df["woba_denom"] == 1
    df["xwoba_val"] = np.where(
        is_woba_pa,
        np.where(
            df["is_bip"] & df["estimated_woba_using_speedangle"].notna(),
            df["estimated_woba_using_speedangle"],
            df["woba_value"],
        ),
        np.nan,
    )

    # Previous pitch context within the same at-bat
    ab_grp = df.groupby(["game_pk", "at_bat_number"])
    df["prev_pitch"] = ab_grp["pitch_name"].shift(1).fillna("First Pitch of AB")
    df["prev_height"] = ab_grp["pitch_height"].shift(1).fillna("First Pitch of AB")
    df["prev_result"] = ab_grp["pitch_result"].shift(1).fillna("First Pitch of AB")

    df = df.dropna(subset=["plate_x", "plate_z"]).copy()

    # Downcast numeric fields compactly to keep Streamlit Cloud RAM well under 500 MB
    for fcol in (
        "plate_x", "plate_z", "sz_top", "sz_bot",
        "launch_speed", "launch_angle", "estimated_ba_using_speedangle",
        "estimated_woba_using_speedangle", "estimated_slg_using_speedangle",
        "woba_value", "xwoba_val",
        "pitcher_rv", "pitcher_xrv", "launch_speed_angle",
    ):
        if fcol in df.columns:
            df[fcol] = df[fcol].astype(np.float32)

    if "woba_denom" in df.columns:
        df["woba_denom"] = df["woba_denom"].fillna(0).astype(np.int8)

    for icol in ("balls", "strikes", "outs_when_up", "pitch_number"):
        if icol in df.columns:
            df[icol] = df[icol].fillna(0).astype(np.int8)
    for idcol in ("pitcher", "batter"):
        if idcol in df.columns:
            df[idcol] = df[idcol].fillna(-1).astype(np.int32)

    if not keep_sort_ids:
        drop_unused = [
            "player_name", "pitch_type", "game_type", "game_year",
            "inning_topbot", "home_team", "away_team", "on_1b", "on_2b", "on_3b",
            "delta_run_exp", "hit_distance_sc",
            "inning", "game_date", "game_pk", "at_bat_number",
        ]
        drop_present = [c for c in drop_unused if c in df.columns]
        if drop_present:
            df = df.drop(columns=drop_present)

    # Convert low-cardinality strings to category to shrink runtime DataFrame RAM
    for ccol in (
        "pitch_name", "pitcher_name", "pitching_team", "opp_team", "staff_role",
        "role_code", "p_throws", "stand", "count_str", "count_grp", "base_bucket",
        "tto", "pitch_height", "target_quad", "pitch_result", "prev_pitch",
        "prev_height", "prev_result", "description", "events", "bb_type",
    ):
        if ccol in df.columns:
            df[ccol] = df[ccol].astype("category")

    return df


@st.cache_data(show_spinner="Downloading Statcast pitch data...", ttl=86400, max_entries=5)
def load_pitcher_data(
    last_name: str,
    first_name: str,
    start_dt: str,
    end_dt: str,
    known_id: int | None = None,
) -> pd.DataFrame:
    from pybaseball import playerid_lookup, statcast_pitcher

    if known_id is not None:
        mlbam_id = int(known_id)
    else:
        lookup = playerid_lookup(last_name.strip().lower(), first_name.strip().lower())
        if lookup.empty:
            return pd.DataFrame()
        mlbam_id = int(
            lookup.sort_values("mlb_played_last", ascending=False, na_position="last")
            .iloc[0]["key_mlbam"]
        )

    # Fetch direct Savant CSV per calendar year with usecols to skip ~80 unused columns (~100 MB peak savings)
    p_frames: list[pd.DataFrame] = []
    start_yr = int(start_dt[:4])
    end_yr = int(end_dt[:4])
    for yr in range(start_yr, end_yr + 1):
        d1 = max(start_dt, f"{yr}-01-01")
        d2 = min(end_dt, f"{yr}-12-31")
        if d1 > d2:
            continue
        url = (
            "https://baseballsavant.mlb.com/statcast_search/csv"
            f"?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium=&hfBBL=&hfNewZones=&hfGT=R%7CPO%7CS%7C="
            f"&hfSea=&hfSit=&player_type=pitcher&hfOuts=&opponent=&pitcher_throws=&batter_stands="
            f"&hfSA=&game_date_gt={d1}&game_date_lt={d2}&pitchers_lookup%5B%5D={mlbam_id}"
            f"&team=&position=&hfRO=&home_road=&hfFlag=&metric_1=&hfInn=&min_pitches=0"
            f"&min_results=0&group_by=name&sort_col=pitches&player_event_sort=h_launch_speed"
            f"&sort_order=desc&min_abs=0&type=details&"
        )
        chunk = fetch_savant_csv(url, timeout=45, usecols=SAVANT_STATCAST_COLS)
        if not chunk.empty:
            p_frames.append(chunk)

    if p_frames:
        df = pd.concat(p_frames, ignore_index=True)
        del p_frames
    else:
        df = statcast_pitcher(start_dt, end_dt, player_id=mlbam_id)
    if df.empty:
        return df
    out = enrich_statcast_df(df)
    del df
    _release_memory()
    return out


def _fetch_team_chunk(team_code: str, yr: int, d1: str, d2: str) -> pd.DataFrame:
    url = (
        "https://baseballsavant.mlb.com/statcast_search/csv"
        f"?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium=&hfBBL=&hfNewZones=&hfGT=R%7C"
        f"&hfC=&hfSea={yr}%7C&hfSit=&player_type=pitcher&hfOuts=&opponent=&pitcher_throws="
        f"&batter_stands=&hfSA=&game_date_gt={d1}&game_date_lt={d2}&hfInfield=&team={team_code}"
        f"&position=&hfOutfield=&hfRO=&home_road=&hfFlag=&hfPull=&metric_1=&hfInn="
        f"&min_pitches=0&min_results=0&group_by=name&sort_col=pitches"
        f"&player_event_sort=h_launch_speed&sort_order=desc&min_abs=0&type=details&"
    )
    chunk = fetch_savant_csv(url, timeout=45, usecols=SAVANT_STATCAST_COLS)
    if chunk.empty:
        # Fallback parameter form in case Savant requires hfTeam
        url_fb = url.replace(f"&team={team_code}", f"&team=&hfTeam={team_code}%7C")
        chunk = fetch_savant_csv(url_fb, timeout=45, usecols=SAVANT_STATCAST_COLS)
    if chunk.empty:
        return chunk

    # Strictly keep pitches thrown BY this team's pitching staff
    if {"inning_topbot", "home_team", "away_team"}.issubset(chunk.columns):
        p_team = np.where(chunk["inning_topbot"] == "Top", chunk["home_team"], chunk["away_team"])
        chunk = chunk[p_team == team_code].copy()
    return chunk


def _load_team_pitching_data_impl(team_code: str, years_tuple: tuple[int, ...]) -> pd.DataFrame:
    tasks = []
    for yr in years_tuple:
        # Handle Athletics team code change (OAK in 2024 -> ATH in 2025+)
        yr_code = "OAK" if (team_code == "ATH" and yr <= 2024) else team_code
        windows = [
            (f"{yr}-03-20", f"{yr}-05-15"),
            (f"{yr}-05-16", f"{yr}-06-30"),
            (f"{yr}-07-01", f"{yr}-08-15"),
            (f"{yr}-08-16", f"{yr}-10-05"),
        ]
        for d1, d2 in windows:
            tasks.append((yr_code, yr, d1, d2))

    frames = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_fetch_team_chunk, c, y, d1, d2) for c, y, d1, d2 in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None and not res.empty:
                frames.append(res)

    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    del frames
    out = enrich_statcast_df(raw)
    del raw
    _release_memory()
    return out


@st.cache_data(show_spinner="Downloading full team pitching staff Statcast data...", ttl=86400, max_entries=1)
def load_team_pitching_data(team_code: str, years_tuple: tuple[int, ...]) -> pd.DataFrame:
    return _load_team_pitching_data_impl(team_code, years_tuple)


@st.cache_data(show_spinner="Loading benchmark team Statcast data...", ttl=86400, max_entries=1)
def load_team_benchmark_bundle(team_code: str, years_tuple: tuple[int, ...]) -> dict:
    """Build compact pre-aggregated benchmark tables from a specific MLB team's pitching staff."""
    from src.metrics import build_benchmark_tables_from_pitch_df

    team_df = _load_team_pitching_data_impl(team_code, years_tuple)
    bundle = build_benchmark_tables_from_pitch_df(team_df)
    del team_df
    _release_memory()
    return bundle


def _read_parquet_low_mem(path: Path, available_seasons: set[int]) -> pd.DataFrame:
    """Read a Parquet file one row group at a time without multi-threaded Arrow peak-RAM spikes."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    season_idx = pf.schema_arrow.get_field_index("season")
    min_req = min(available_seasons)
    max_req = max(available_seasons)
    parts: list[pd.DataFrame] = []

    for rg_i in range(pf.num_row_groups):
        if season_idx >= 0:
            col_meta = pf.metadata.row_group(rg_i).column(season_idx)
            stats = col_meta.statistics if col_meta is not None else None
            if stats is not None and stats.has_min_max:
                if stats.max < min_req or stats.min > max_req:
                    continue
        rg_tbl = pf.read_row_group(rg_i, use_threads=False)
        rg_df = rg_tbl.to_pandas(self_destruct=True, split_blocks=True)
        del rg_tbl
        if "season" in rg_df.columns:
            rg_df = rg_df[rg_df["season"].isin(available_seasons)]
        if not rg_df.empty:
            parts.append(rg_df)

    del pf
    if not parts:
        return pd.DataFrame()
    if len(parts) == 1:
        return parts[0].reset_index(drop=True)
    return pd.concat(parts, ignore_index=True)


def _load_league_parquet_bundle_impl(
    years_tuple: tuple[int, ...],
    data_dir: str | Path | None = None,
) -> dict:
    """Load pre-aggregated full-league Parquet tables with low-memory row-group pushdown."""
    import pyarrow.parquet as pq

    base_dir = Path(data_dir) if data_dir is not None else LEAGUE_DATA_DIR
    req_paths = {k: base_dir / fname for k, fname in LEAGUE_PARQUET_FILES.items()}
    missing_files = [p.name for p in req_paths.values() if not p.exists()]

    empty_result = {
        "has_data": False,
        "all_built_seasons": [],
        "available_seasons": [],
        "missing_seasons": sorted(set(years_tuple)),
        "missing_files": missing_files,
        "data_dir": str(base_dir),
        "count_outcomes": pd.DataFrame(),
        "sequencing": pd.DataFrame(),
        "location_sample": pd.DataFrame(),
        "team_staff_summary": pd.DataFrame(),
        "pitcher_leaderboard": pd.DataFrame(),
        "team_count_pitch": pd.DataFrame(),
    }

    if missing_files:
        return empty_result

    try:
        season_tbl = pq.read_table(req_paths["count_outcomes"], columns=["season"], use_threads=False)
        season_col_s = season_tbl.to_pandas(self_destruct=True)["season"]
        del season_tbl
        all_built_seasons = sorted(int(s) for s in season_col_s.dropna().unique().tolist())
        del season_col_s
        _release_memory()
    except Exception:
        return empty_result

    requested = sorted(set(int(y) for y in years_tuple))
    available_seasons = sorted(set(requested) & set(all_built_seasons))
    missing_seasons = sorted(set(requested) - set(all_built_seasons))

    if not available_seasons:
        empty_result["all_built_seasons"] = all_built_seasons
        empty_result["missing_seasons"] = missing_seasons
        return empty_result

    avail_set = set(available_seasons)
    bundle: dict = {
        "has_data": True,
        "all_built_seasons": all_built_seasons,
        "available_seasons": available_seasons,
        "missing_seasons": missing_seasons,
        "missing_files": [],
        "data_dir": str(base_dir),
    }

    for key, path in req_paths.items():
        try:
            bundle[key] = _read_parquet_low_mem(path, avail_set)
            _release_memory()
        except Exception:
            bundle["has_data"] = False
            bundle["missing_files"].append(path.name)
            return empty_result

    for opt_key, opt_fname in OPTIONAL_LEAGUE_PARQUET_FILES.items():
        opt_path = base_dir / opt_fname
        if opt_path.exists():
            try:
                bundle[opt_key] = _read_parquet_low_mem(opt_path, avail_set)
                _release_memory()
            except Exception:
                bundle[opt_key] = pd.DataFrame()
        else:
            bundle[opt_key] = pd.DataFrame()

    return bundle


@st.cache_data(show_spinner=False, ttl=3600, max_entries=1)
def load_league_parquet_bundle(
    years_tuple: tuple[int, ...],
    data_dir: str | None = None,
) -> dict:
    """Cached Streamlit wrapper for loading pre-aggregated MLB league Parquet baselines."""
    return _load_league_parquet_bundle_impl(years_tuple, data_dir=data_dir)


@st.cache_data(
    show_spinner="Downloading live MLB Statcast batter profiles & clustering archetypes...",
    ttl=86400,
    max_entries=1,
)
def load_statcast_batter_profiles(years_tuple: tuple[int, ...]):
    arsenal_frames = []
    custom_frames = []

    for yr in years_tuple:
        url_ars = (
            f"https://baseballsavant.mlb.com/leaderboard/pitch-arsenal-stats"
            f"?type=batter&pitchType=&year={yr}&team=&min=10&csv=true"
        )
        df_a = fetch_savant_csv(url_ars)
        if not df_a.empty:
            df_a["season_year"] = yr
            arsenal_frames.append(df_a)

        url_cust = (
            f"https://baseballsavant.mlb.com/leaderboard/custom"
            f"?year={yr}&type=batter&filter=&min=50"
            f"&selections=pa,k_percent,bb_percent,xwoba,barrel_batted_rate,hard_hit_percent,"
            f"oz_swing_percent,z_swing_percent,z_swing_miss_percent,oz_swing_miss_percent,whiff_percent"
            f"&chart=false&x=pa&y=pa&r=no&chartType=beeswarm&csv=true"
        )
        df_c = fetch_savant_csv(url_cust)
        if not df_c.empty:
            df_c["season_year"] = yr
            custom_frames.append(df_c)

    if not arsenal_frames:
        return None

    ars = pd.concat(arsenal_frames, ignore_index=True)
    ars["batter_name"] = extract_player_name_col(ars)

    if "player_id" not in ars.columns:
        return None
    ars["player_id"] = pd.to_numeric(ars["player_id"], errors="coerce")
    ars = ars.dropna(subset=["player_id"]).copy()
    ars["player_id"] = ars["player_id"].astype(int)

    pitch_col = (
        "pitch_name"
        if "pitch_name" in ars.columns
        else ("pitch_type" if "pitch_type" in ars.columns else None)
    )
    if pitch_col is None:
        return None
    ars["pitch_name"] = ars[pitch_col].apply(canonical_pitch_name)
    ars["pitch_family"] = ars["pitch_name"].apply(pitch_family)

    for num_c in ("pitches", "pa", "run_value", "run_value_per_100", "whiff_percent", "woba", "ba", "slg", "k_percent"):
        if num_c in ars.columns:
            ars[num_c] = pd.to_numeric(ars[num_c], errors="coerce")
        else:
            ars[num_c] = np.nan

    ars["pitches"] = ars["pitches"].fillna(0.0)
    ars["pa"] = ars["pa"].fillna(0.0)

    valid_sign = ars[["run_value_per_100", "woba", "pitches"]].dropna()
    valid_sign = valid_sign[valid_sign["pitches"] >= 40]
    rv_sign = 1.0
    if len(valid_sign) >= 30:
        corr = valid_sign["run_value_per_100"].corr(valid_sign["woba"])
        if pd.notna(corr) and corr < 0:
            rv_sign = -1.0

    ars["signed_rv"] = np.where(
        ars["run_value"].notna(),
        ars["run_value"] * rv_sign,
        (ars["run_value_per_100"].fillna(0.0) * rv_sign) * (ars["pitches"] / 100.0),
    )

    ars["whiff_x_p"] = ars["whiff_percent"].fillna(0.0) * ars["pitches"]
    ars["woba_x_pa"] = ars["woba"].fillna(0.0) * ars["pa"]
    ars["has_whiff_p"] = np.where(ars["whiff_percent"].notna(), ars["pitches"], 0.0)
    ars["has_woba_pa"] = np.where(ars["woba"].notna(), ars["pa"], 0.0)

    ars_agg = (
        ars.groupby(["player_id", "pitch_name", "pitch_family"], as_index=False)
        .agg(
            batter_name=("batter_name", "last"),
            pitches=("pitches", "sum"),
            pa=("pa", "sum"),
            signed_rv=("signed_rv", "sum"),
            whiff_x_p=("whiff_x_p", "sum"),
            has_whiff_p=("has_whiff_p", "sum"),
            woba_x_pa=("woba_x_pa", "sum"),
            has_woba_pa=("has_woba_pa", "sum"),
        )
    )
    ars_agg["batter_rv100"] = np.where(
        ars_agg["pitches"] > 0, (ars_agg["signed_rv"] / ars_agg["pitches"]) * 100.0, 0.0
    )
    ars_agg["whiff_percent"] = np.where(
        ars_agg["has_whiff_p"] > 0, ars_agg["whiff_x_p"] / ars_agg["has_whiff_p"], np.nan
    )
    ars_agg["woba"] = np.where(
        ars_agg["has_woba_pa"] > 0, ars_agg["woba_x_pa"] / ars_agg["has_woba_pa"], np.nan
    )

    fam_agg = (
        ars_agg.groupby(["player_id", "pitch_family"], as_index=False)
        .agg(
            pitches=("pitches", "sum"),
            signed_rv=("signed_rv", "sum"),
            whiff_x_p=("whiff_x_p", "sum"),
            has_whiff_p=("has_whiff_p", "sum"),
        )
    )
    fam_agg["batter_rv100"] = np.where(
        fam_agg["pitches"] > 0, (fam_agg["signed_rv"] / fam_agg["pitches"]) * 100.0, 0.0
    )
    fam_agg["whiff_percent"] = np.where(
        fam_agg["has_whiff_p"] > 0, fam_agg["whiff_x_p"] / fam_agg["has_whiff_p"], np.nan
    )

    fam_pivot_rv = fam_agg.pivot(index="player_id", columns="pitch_family", values="batter_rv100").fillna(0.0)
    for f_col in ("Fastball", "Breaking", "Offspeed"):
        if f_col not in fam_pivot_rv.columns:
            fam_pivot_rv[f_col] = 0.0
    fam_pivot_rv = fam_pivot_rv[["Fastball", "Breaking", "Offspeed"]].rename(
        columns={"Fastball": "fb_rv100", "Breaking": "brk_rv100", "Offspeed": "off_rv100"}
    )

    if custom_frames:
        cust = pd.concat(custom_frames, ignore_index=True)
        cust["batter_name"] = extract_player_name_col(cust)
        cust["player_id"] = pd.to_numeric(cust.get("player_id"), errors="coerce")
        cust = cust.dropna(subset=["player_id"]).copy()
        cust["player_id"] = cust["player_id"].astype(int)

        rate_cols = [
            "k_percent", "bb_percent", "xwoba", "barrel_batted_rate", "hard_hit_percent",
            "oz_swing_percent", "z_swing_percent", "z_swing_miss_percent", "whiff_percent",
        ]
        cust["pa"] = pd.to_numeric(cust.get("pa"), errors="coerce").fillna(0.0)
        for rc in rate_cols:
            if rc in cust.columns:
                cust[rc] = pd.to_numeric(cust[rc], errors="coerce")
            else:
                cust[rc] = np.nan

        agg_dict = {"batter_name": ("batter_name", "last"), "pa": ("pa", "sum")}
        for rc in rate_cols:
            cust[f"_w_{rc}"] = cust[rc].fillna(0.0) * cust["pa"]
            cust[f"_p_{rc}"] = np.where(cust[rc].notna(), cust["pa"], 0.0)
            agg_dict[f"_w_{rc}"] = (f"_w_{rc}", "sum")
            agg_dict[f"_p_{rc}"] = (f"_p_{rc}", "sum")

        batters = cust.groupby("player_id", as_index=False).agg(**agg_dict)
        for rc in rate_cols:
            batters[rc] = np.where(
                batters[f"_p_{rc}"] > 0, batters[f"_w_{rc}"] / batters[f"_p_{rc}"], np.nan
            )
            batters = batters.drop(columns=[f"_w_{rc}", f"_p_{rc}"])
    else:
        batters = (
            ars_agg.groupby("player_id", as_index=False)
            .agg(
                batter_name=("batter_name", "last"),
                pa=("pa", "sum"),
                whiff_x_p=("whiff_x_p", "sum"),
                has_whiff_p=("has_whiff_p", "sum"),
                woba_x_pa=("woba_x_pa", "sum"),
                has_woba_pa=("has_woba_pa", "sum"),
            )
        )
        batters["whiff_percent"] = np.where(
            batters["has_whiff_p"] > 0, batters["whiff_x_p"] / batters["has_whiff_p"], np.nan
        )
        batters["xwoba"] = np.where(
            batters["has_woba_pa"] > 0, batters["woba_x_pa"] / batters["has_woba_pa"], np.nan
        )
        for rc in (
            "k_percent", "bb_percent", "barrel_batted_rate", "hard_hit_percent",
            "oz_swing_percent", "z_swing_percent", "z_swing_miss_percent",
        ):
            batters[rc] = np.nan
        batters = batters.drop(columns=["whiff_x_p", "has_whiff_p", "woba_x_pa", "has_woba_pa"])

    batters = batters.merge(fam_pivot_rv.reset_index(), on="player_id", how="inner")

    for pc in (
        "k_percent", "bb_percent", "barrel_batted_rate", "hard_hit_percent",
        "oz_swing_percent", "z_swing_percent", "z_swing_miss_percent", "whiff_percent",
    ):
        if pc in batters.columns and batters[pc].notna().any():
            if batters[pc].median() <= 1.0:
                batters[pc] = batters[pc] * 100.0

    min_pa_cluster = 120 if len(years_tuple) == 1 else 200
    min_pa_dropdown = 75 if len(years_tuple) == 1 else 120
    batters = batters[batters["pa"] >= min_pa_dropdown].copy()
    if len(batters) < 25:
        return None

    qual_mask = batters["pa"] >= min_pa_cluster
    qual = batters[qual_mask].copy() if qual_mask.sum() >= 30 else batters.copy()

    cluster_feats = [
        "oz_swing_percent",
        "whiff_percent",
        "z_swing_miss_percent",
        "bb_percent",
        "barrel_batted_rate",
        "fb_rv100",
        "brk_rv100",
        "off_rv100",
    ]
    available_feats = [c for c in cluster_feats if qual[c].notna().sum() >= max(20, int(len(qual) * 0.5))]
    if len(available_feats) < 3:
        available_feats = ["fb_rv100", "brk_rv100", "off_rv100"]

    medians = qual[available_feats].median()
    X_qual = qual[available_feats].fillna(medians)
    scaler = StandardScaler()
    X_qual_s = scaler.fit_transform(X_qual)

    n_clusters = 5 if len(qual) >= 50 else 3
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(X_qual_s)

    X_all = batters[available_feats].fillna(medians)
    batters["cluster_id"] = km.predict(scaler.transform(X_all))

    centroids = pd.DataFrame(km.cluster_centers_, columns=available_feats)
    remaining = list(range(n_clusters))
    label_map = {}

    def pick_cluster(score_series: pd.Series, label: str):
        nonlocal remaining
        if not remaining:
            return
        best_cid = score_series.loc[remaining].idxmax()
        label_map[int(best_cid)] = label
        remaining.remove(int(best_cid))

    power_score = (
        centroids.get("barrel_batted_rate", pd.Series(0.0, index=centroids.index)) * 1.3
        + centroids.get("fb_rv100", pd.Series(0.0, index=centroids.index)) * 0.9
        + centroids.get("brk_rv100", pd.Series(0.0, index=centroids.index)) * 0.5
    )
    pick_cluster(power_score, "Power / Damage Threats")

    contact_score = (
        -centroids.get("whiff_percent", pd.Series(0.0, index=centroids.index)) * 1.2
        - centroids.get("z_swing_miss_percent", pd.Series(0.0, index=centroids.index)) * 1.0
    )
    pick_cluster(contact_score, "Contact / Low-Whiff Pests")

    chase_score = (
        centroids.get("oz_swing_percent", pd.Series(0.0, index=centroids.index)) * 1.4
        + centroids.get("whiff_percent", pd.Series(0.0, index=centroids.index)) * 0.5
        - centroids.get("bb_percent", pd.Series(0.0, index=centroids.index)) * 0.6
    )
    pick_cluster(chase_score, "Aggressive Chasers")

    patient_score = (
        centroids.get("bb_percent", pd.Series(0.0, index=centroids.index)) * 1.3
        - centroids.get("oz_swing_percent", pd.Series(0.0, index=centroids.index)) * 1.1
    )
    pick_cluster(patient_score, "Patient / Disciplined")

    for idx_rem, cid in enumerate(remaining):
        label_map[int(cid)] = "Balanced / Everyday Hitters" if idx_rem == 0 else f"Hitter Group {cid + 1}"

    batters["archetype"] = batters["cluster_id"].map(label_map)

    ars_with_arch = ars_agg.merge(batters[["player_id", "archetype"]], on="player_id", how="inner")
    cluster_pitch = (
        ars_with_arch.groupby(["archetype", "pitch_name"], as_index=False)
        .agg(
            pitches=("pitches", "sum"),
            signed_rv=("signed_rv", "sum"),
            whiff_x_p=("whiff_x_p", "sum"),
            has_whiff_p=("has_whiff_p", "sum"),
        )
    )
    cluster_pitch["batter_rv100"] = np.where(
        cluster_pitch["pitches"] > 0, (cluster_pitch["signed_rv"] / cluster_pitch["pitches"]) * 100.0, 0.0
    )
    cluster_pitch["whiff_percent"] = np.where(
        cluster_pitch["has_whiff_p"] > 0, cluster_pitch["whiff_x_p"] / cluster_pitch["has_whiff_p"], np.nan
    )

    cluster_fam = (
        ars_with_arch.groupby(["archetype", "pitch_family"], as_index=False)
        .agg(
            pitches=("pitches", "sum"),
            signed_rv=("signed_rv", "sum"),
            whiff_x_p=("whiff_x_p", "sum"),
            has_whiff_p=("has_whiff_p", "sum"),
        )
    )
    cluster_fam["batter_rv100"] = np.where(
        cluster_fam["pitches"] > 0, (cluster_fam["signed_rv"] / cluster_fam["pitches"]) * 100.0, 0.0
    )
    cluster_fam["whiff_percent"] = np.where(
        cluster_fam["has_whiff_p"] > 0, cluster_fam["whiff_x_p"] / cluster_fam["has_whiff_p"], np.nan
    )

    summary_rows = []
    for arch, grp in batters.groupby("archetype"):
        top_examples = grp.sort_values("pa", ascending=False)["batter_name"].head(5).tolist()
        summary_rows.append({
            "Archetype": arch,
            "Hitters": len(grp),
            "Chase%": grp["oz_swing_percent"].mean(),
            "Whiff%": grp["whiff_percent"].mean(),
            "Z-Whiff%": grp["z_swing_miss_percent"].mean(),
            "BB%": grp["bb_percent"].mean(),
            "Barrel%": grp["barrel_batted_rate"].mean(),
            "xwOBA": grp["xwoba"].mean(),
            "vs FB (RV/100)": grp["fb_rv100"].mean(),
            "vs Brk (RV/100)": grp["brk_rv100"].mean(),
            "vs Off (RV/100)": grp["off_rv100"].mean(),
            "Example MLB Hitters": ", ".join(top_examples),
        })
    cluster_summary = pd.DataFrame(summary_rows).sort_values("xwOBA", ascending=False).reset_index(drop=True)

    league_stats = {
        "chase_mean": float(batters["oz_swing_percent"].mean()) if batters["oz_swing_percent"].notna().any() else 28.5,
        "chase_std": float(batters["oz_swing_percent"].std()) if batters["oz_swing_percent"].notna().sum() > 5 else 5.5,
        "whiff_mean": float(batters["whiff_percent"].mean()) if batters["whiff_percent"].notna().any() else 24.5,
        "whiff_std": float(batters["whiff_percent"].std()) if batters["whiff_percent"].notna().sum() > 5 else 5.5,
        "bb_mean": float(batters["bb_percent"].mean()) if batters["bb_percent"].notna().any() else 8.5,
        "barrel_mean": float(batters["barrel_batted_rate"].mean()) if batters["barrel_batted_rate"].notna().any() else 8.0,
        "xwoba_mean": float(batters["xwoba"].mean()) if batters["xwoba"].notna().any() else 0.315,
    }
    if league_stats["chase_std"] <= 0.1 or pd.isna(league_stats["chase_std"]):
        league_stats["chase_std"] = 5.5
    if league_stats["whiff_std"] <= 0.1 or pd.isna(league_stats["whiff_std"]):
        league_stats["whiff_std"] = 5.5

    _release_memory()
    return {
        "batters": batters.sort_values("batter_name").reset_index(drop=True),
        "ars_agg": ars_agg,
        "fam_agg": fam_agg,
        "cluster_pitch": cluster_pitch,
        "cluster_fam": cluster_fam,
        "cluster_summary": cluster_summary,
        "league_stats": league_stats,
        "years": years_tuple,
    }


def build_mlb_pitcher_catalog(league_bundle: dict | None) -> list[dict]:
    """Build a compact sorted catalog of MLB pitchers from league Parquet + preset pitchers."""
    from src.constants import PRESET_PITCHERS

    catalog: list[dict] = []
    seen_ids: set[int] = set()
    seen_names: set[str] = set()

    pit_tbl = (league_bundle or {}).get("pitcher_leaderboard", pd.DataFrame())
    if pit_tbl is not None and not pit_tbl.empty and "pitcher" in pit_tbl.columns:
        work = pit_tbl.copy()
        work["pitcher"] = pd.to_numeric(work["pitcher"], errors="coerce")
        work = work.dropna(subset=["pitcher"]).copy()
        work["pitcher"] = work["pitcher"].astype(int)

        totals = work.groupby("pitcher", observed=True)["pitches"].sum().sort_values(ascending=False)
        name_map = work.groupby("pitcher", observed=True)["pitcher_name"].last().to_dict() if "pitcher_name" in work.columns else {}
        t_grp = work.groupby(["pitcher", "pitching_team"], as_index=False, observed=True)["pitches"].sum() if "pitching_team" in work.columns else pd.DataFrame()
        team_map = (
            t_grp.sort_values("pitches", ascending=False).drop_duplicates("pitcher").set_index("pitcher")["pitching_team"].to_dict()
            if not t_grp.empty
            else {}
        )
        r_grp = work.groupby(["pitcher", "staff_role"], as_index=False, observed=True)["pitches"].sum() if "staff_role" in work.columns else pd.DataFrame()
        role_map = (
            r_grp.sort_values("pitches", ascending=False).drop_duplicates("pitcher").set_index("pitcher")["staff_role"].to_dict()
            if not r_grp.empty
            else {}
        )
        h_grp = work.groupby(["pitcher", "p_throws"], as_index=False, observed=True)["pitches"].sum() if "p_throws" in work.columns else pd.DataFrame()
        hand_map = (
            h_grp.sort_values("pitches", ascending=False).drop_duplicates("pitcher").set_index("pitcher")["p_throws"].to_dict()
            if not h_grp.empty
            else {}
        )

        for pid, p_n in totals.items():
            pid_int = int(pid)
            p_name = format_player_name(str(name_map.get(pid_int, f"Pitcher {pid_int}")))
            parts = p_name.split()
            first_n = parts[0] if parts else ""
            last_n = " ".join(parts[1:]) if len(parts) > 1 else p_name
            team = str(team_map.get(pid_int, "MLB"))
            role = str(role_map.get(pid_int, "RP"))
            throws = str(hand_map.get(pid_int, "R"))
            catalog.append({
                "mlbam_id": pid_int,
                "name": p_name,
                "first_name": first_n,
                "last_name": last_n,
                "team": team,
                "role": role,
                "throws": throws,
                "pitches": int(p_n),
                "option_label": f"{p_name} ({team} • {role}, {throws}HP • {int(p_n):,}p)",
            })
            seen_ids.add(pid_int)
            seen_names.add(p_name.lower())

    for label, spec in PRESET_PITCHERS.items():
        if spec is None:
            continue
        last_n, first_n, known_id = spec
        if known_id is not None and int(known_id) in seen_ids:
            continue
        if label.lower() in seen_names:
            continue
        catalog.append({
            "mlbam_id": int(known_id) if known_id is not None else None,
            "name": label,
            "first_name": first_n.title(),
            "last_name": last_n.title(),
            "team": "MLB",
            "role": "SP",
            "throws": "R",
            "pitches": 0,
            "option_label": f"{label} (Preset MLB)",
        })
        if known_id is not None:
            seen_ids.add(int(known_id))
        seen_names.add(label.lower())

    return catalog

