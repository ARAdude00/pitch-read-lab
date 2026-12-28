import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import streamlit as st
import lightgbm as lgb
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pybaseball import playerid_lookup, statcast_pitcher

st.set_page_config(
    page_title="Pitch Read & Sequencing Lab",
    page_icon="⚾",
    layout="wide",
)

# Verified MLBAM IDs included where confirmed to skip slow registry lookups
PRESET_PITCHERS = {
    "Logan Gilbert": ("gilbert", "logan", 669302),
    "George Kirby": ("kirby", "george", 669923),
    "Bryan Woo": ("woo", "bryan", 693433),
    "Luis Castillo": ("castillo", "luis", None),
    "Bryce Miller": ("miller", "bryce", None),
    "Tarik Skubal": ("skubal", "tarik", 669373),
    "Paul Skenes": ("skenes", "paul", None),
    "Garrett Crochet": ("crochet", "garrett", None),
    "Look Up Any MLB Pitcher...": None,
}

# Baseball Savant official team codes (Athletics transitioned OAK -> ATH after 2024)
MLB_TEAMS = {
    "Seattle Mariners (SEA)": "SEA",
    "Arizona Diamondbacks (AZ)": "AZ",
    "Athletics (ATH)": "ATH",
    "Atlanta Braves (ATL)": "ATL",
    "Baltimore Orioles (BAL)": "BAL",
    "Boston Red Sox (BOS)": "BOS",
    "Chicago Cubs (CHC)": "CHC",
    "Chicago White Sox (CWS)": "CWS",
    "Cincinnati Reds (CIN)": "CIN",
    "Cleveland Guardians (CLE)": "CLE",
    "Colorado Rockies (COL)": "COL",
    "Detroit Tigers (DET)": "DET",
    "Houston Astros (HOU)": "HOU",
    "Kansas City Royals (KC)": "KC",
    "Los Angeles Angels (LAA)": "LAA",
    "Los Angeles Dodgers (LAD)": "LAD",
    "Miami Marlins (MIA)": "MIA",
    "Milwaukee Brewers (MIL)": "MIL",
    "Minnesota Twins (MIN)": "MIN",
    "New York Mets (NYM)": "NYM",
    "New York Yankees (NYY)": "NYY",
    "Philadelphia Phillies (PHI)": "PHI",
    "Pittsburgh Pirates (PIT)": "PIT",
    "San Diego Padres (SD)": "SD",
    "San Francisco Giants (SF)": "SF",
    "St. Louis Cardinals (STL)": "STL",
    "Tampa Bay Rays (TB)": "TB",
    "Texas Rangers (TEX)": "TEX",
    "Toronto Blue Jays (TOR)": "TOR",
    "Washington Nationals (WSH)": "WSH",
}

SEASON_RANGES = {
    "2026 Season": ("2026-03-20", "2026-10-05", [2026]),
    "2025–2026 (2 Seasons)": ("2025-03-20", "2026-10-05", [2025, 2026]),
    "2024–2026 (3 Seasons)": ("2024-03-20", "2026-10-05", [2024, 2025, 2026]),
}

ALL_COUNTS = [
    "0-0", "0-1", "0-2",
    "1-0", "1-1", "1-2",
    "2-0", "2-1", "2-2",
    "3-0", "3-1", "3-2",
]

HIT_EVENTS = {"single", "double", "triple", "home_run"}
BB_EVENTS = {"walk", "intent_walk"}
HBP_EVENTS = {"hit_by_pitch"}
K_EVENTS = {"strikeout", "strikeout_double_play"}
SF_EVENTS = {"sac_fly", "sac_fly_double_play"}
SH_EVENTS = {"sac_bunt", "sac_bunt_double_play"}
CI_EVENTS = {"catcher_interf"}
ERR_EVENTS = {"field_error"}
BIP_OUT_EVENTS = {
    "field_out",
    "force_out",
    "grounded_into_double_play",
    "double_play",
    "triple_play",
    "fielders_choice",
    "fielders_choice_out",
}
PA_EVENTS = (
    HIT_EVENTS
    | BB_EVENTS
    | HBP_EVENTS
    | K_EVENTS
    | SF_EVENTS
    | SH_EVENTS
    | CI_EVENTS
    | ERR_EVENTS
    | BIP_OUT_EVENTS
)

SWING_DESCS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "hit_into_play",
    "foul_bunt",
    "missed_bunt",
}
WHIFF_DESCS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul_tip",
    "missed_bunt",
}

SAVANT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
}


def bucket_result(desc: str) -> str:
    if desc in WHIFF_DESCS:
        return "Whiff"
    if desc == "called_strike":
        return "Called Strike"
    if desc in ("foul", "foul_bunt"):
        return "Foul"
    if desc in ("ball", "blocked_ball", "pitchout", "hit_by_pitch"):
        return "Ball"
    return "Other"


def pitch_family(pitch_name: str) -> str:
    name = str(pitch_name).lower()
    if any(k in name for k in ("fastball", "sinker", "cutter")):
        return "Fastball"
    if any(k in name for k in ("slider", "sweeper", "curve", "slurve", "knuckle")):
        return "Breaking"
    if any(k in name for k in ("split", "change", "fork", "screw")):
        return "Offspeed"
    return "Other"


def canonical_pitch_name(name: str) -> str:
    raw = str(name).strip()
    low = raw.lower()
    mapping = {
        "4-seam fastball": "4-Seam Fastball",
        "4-seamer": "4-Seam Fastball",
        "ff": "4-Seam Fastball",
        "sinker": "Sinker",
        "si": "Sinker",
        "cutter": "Cutter",
        "fc": "Cutter",
        "slider": "Slider",
        "sl": "Slider",
        "sweeper": "Sweeper",
        "st": "Sweeper",
        "slurve": "Slurve",
        "sv": "Slurve",
        "curveball": "Curveball",
        "cu": "Curveball",
        "knuckle curve": "Knuckle Curve",
        "kc": "Knuckle Curve",
        "changeup": "Changeup",
        "ch": "Changeup",
        "split-finger": "Split-Finger",
        "splitter": "Split-Finger",
        "fs": "Split-Finger",
    }
    return mapping.get(low, raw)


def count_group(balls: int, strikes: int) -> str:
    if balls == 0 and strikes == 0:
        return "First Pitch (0-0)"
    if balls == 3 and strikes == 2:
        return "Full (3-2)"
    if strikes == 2:
        return "Two Strikes"
    if balls > strikes:
        return "Hitter Ahead"
    if strikes > balls:
        return "Pitcher Ahead"
    return "Even"


def fmt_avg(val) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val:.3f}".lstrip("0") if val < 1.0 else f"{val:.3f}"


def fmt_pct(val) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val * 100:.1f}%"


def fmt_pct_already100(val) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val:.1f}%"


def fmt_num(val, suffix: str = "", decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "---"
    return f"{val:.{decimals}f}{suffix}"


def format_player_name(raw_name: str) -> str:
    s = str(raw_name).strip().strip('"')
    if "," in s:
        parts = [p.strip() for p in s.split(",", 1)]
        return f"{parts[1]} {parts[0]}".strip()
    return s


def apply_base_filter(sub: pd.DataFrame, runners: str) -> pd.DataFrame:
    if runners == "Bases Empty":
        return sub[sub["on_1b"].isna() & sub["on_2b"].isna() & sub["on_3b"].isna()]
    if runners == "Runners On":
        return sub[sub["on_1b"].notna() | sub["on_2b"].notna() | sub["on_3b"].notna()]
    if runners == "RISP (2nd/3rd)":
        return sub[sub["on_2b"].notna() | sub["on_3b"].notna()]
    return sub


def fetch_savant_csv(url: str, timeout: int = 30) -> pd.DataFrame:
    try:
        resp = requests.get(url, headers=SAVANT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        text = resp.text.lstrip("\ufeff")
        if not text.strip() or text.strip().startswith("<"):
            return pd.DataFrame()
        df_csv = pd.read_csv(io.StringIO(text), low_memory=False)
        df_csv.columns = [str(c).strip().lstrip("\ufeff") for c in df_csv.columns]
        return df_csv
    except Exception:
        return pd.DataFrame()


def extract_player_name_col(df_csv: pd.DataFrame) -> pd.Series:
    for col in ("last_name, first_name", "player_name", "name"):
        if col in df_csv.columns:
            return df_csv[col].apply(format_player_name)
    if "first_name" in df_csv.columns and "last_name" in df_csv.columns:
        return (df_csv["first_name"].astype(str).str.strip() + " " + df_csv["last_name"].astype(str).str.strip())
    return pd.Series(["Unknown"] * len(df_csv), index=df_csv.index)


def enrich_statcast_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()
    if {"game_pk", "at_bat_number", "pitch_number"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["game_pk", "at_bat_number", "pitch_number"])

    sort_cols = [c for c in ("game_date", "game_pk", "at_bat_number", "pitch_number") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).copy()

    df["pitch_name"] = df["pitch_name"].fillna("Unknown").apply(canonical_pitch_name)

    for col in (
        "balls", "strikes", "outs_when_up", "inning", "plate_x", "plate_z", "sz_top", "sz_bot",
        "batter", "pitcher", "launch_speed", "launch_angle", "estimated_ba_using_speedangle",
        "estimated_woba_using_speedangle", "hit_distance_sc", "launch_speed_angle",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "bb_type" not in df.columns:
        df["bb_type"] = np.nan
    if "p_throws" not in df.columns:
        df["p_throws"] = "R"

    if "player_name" in df.columns and df["player_name"].notna().any():
        df["pitcher_name"] = df["player_name"].fillna("Unknown").apply(format_player_name)
    else:
        df["pitcher_name"] = df["pitcher"].apply(lambda x: f"Pitcher {int(x)}" if pd.notna(x) else "Unknown")

    if "delta_run_exp" in df.columns:
        df["delta_run_exp"] = pd.to_numeric(df["delta_run_exp"], errors="coerce")
    else:
        df["delta_run_exp"] = np.nan

    # Positive pitcher_rv = runs SAVED by pitcher; negative = runs allowed
    df["pitcher_rv"] = -df["delta_run_exp"]

    # Pitching team vs opponent team (Top = home pitches / away bats; Bot = away pitches / home bats)
    df["pitching_team"] = np.where(df["inning_topbot"] == "Top", df["home_team"], df["away_team"])
    df["opp_team"] = np.where(df["inning_topbot"] == "Top", df["away_team"], df["home_team"])

    # Identify Starter (SP) vs Reliever (RP) per game_pk (1st pitcher of inning 1 for pitching_team)
    first_pitches = (
        df.sort_values(["game_pk", "inning", "at_bat_number", "pitch_number"])
        .groupby(["game_pk", "pitching_team"], as_index=False)
        .first()[["game_pk", "pitching_team", "pitcher", "inning"]]
    )
    first_pitches["starter_id"] = np.where(first_pitches["inning"] == 1, first_pitches["pitcher"], np.nan)
    df = df.merge(first_pitches[["game_pk", "pitching_team", "starter_id"]], on=["game_pk", "pitching_team"], how="left")
    df["staff_role"] = np.where(df["pitcher"] == df["starter_id"], "Starter (SP)", "Reliever (RP)")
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

    # Times Through the Order per (game_pk, pitcher, batter)
    pa_order = (
        df[["game_pk", "pitcher", "batter", "at_bat_number"]]
        .drop_duplicates()
        .sort_values(["game_pk", "at_bat_number"])
    )
    pa_order["tto_num"] = pa_order.groupby(["game_pk", "pitcher", "batter"]).cumcount() + 1
    pa_order["tto"] = pa_order["tto_num"].apply(
        lambda x: "3rd+" if x >= 3 else ("1st" if x == 1 else "2nd")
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
    df["pitch_result"] = df["description"].apply(bucket_result)
    df["is_swing"] = df["description"].isin(SWING_DESCS)
    df["is_whiff"] = df["description"].isin(WHIFF_DESCS)
    df["is_called_strike"] = df["description"].eq("called_strike")
    df["is_csw"] = df["is_whiff"] | df["is_called_strike"]
    df["is_pa_end"] = df["events"].isin(PA_EVENTS)

    # Previous pitch context within the same at-bat
    ab_grp = df.groupby(["game_pk", "at_bat_number"])
    df["prev_pitch"] = ab_grp["pitch_name"].shift(1).fillna("First Pitch of AB")
    df["prev_height"] = ab_grp["pitch_height"].shift(1).fillna("First Pitch of AB")
    df["prev_result"] = ab_grp["pitch_result"].shift(1).fillna("First Pitch of AB")

    return df.dropna(subset=["plate_x", "plate_z"]).copy()


@st.cache_data(show_spinner="Downloading Statcast pitch data...", ttl=86400)
def load_pitcher_data(
    last_name: str,
    first_name: str,
    start_dt: str,
    end_dt: str,
    known_id: int | None = None,
) -> pd.DataFrame:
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

    df = statcast_pitcher(start_dt, end_dt, player_id=mlbam_id)
    if df.empty:
        return df
    return enrich_statcast_df(df)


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
    chunk = fetch_savant_csv(url, timeout=45)
    if chunk.empty:
        # Fallback parameter form in case Savant requires hfTeam
        url_fb = url.replace(f"&team={team_code}", f"&team=&hfTeam={team_code}%7C")
        chunk = fetch_savant_csv(url_fb, timeout=45)
    if chunk.empty:
        return chunk

    # Strictly keep pitches thrown BY this team's pitching staff
    if {"inning_topbot", "home_team", "away_team"}.issubset(chunk.columns):
        p_team = np.where(chunk["inning_topbot"] == "Top", chunk["home_team"], chunk["away_team"])
        chunk = chunk[p_team == team_code].copy()
    return chunk


@st.cache_data(show_spinner="Downloading full team pitching staff Statcast data...", ttl=86400)
def load_team_pitching_data(team_code: str, years_tuple: tuple[int, ...]) -> pd.DataFrame:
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
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_fetch_team_chunk, c, y, d1, d2) for c, y, d1, d2 in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None and not res.empty:
                frames.append(res)

    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    return enrich_statcast_df(raw)


@st.cache_data(show_spinner="Downloading live MLB Statcast batter profiles & clustering archetypes...", ttl=86400)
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

    pitch_col = "pitch_name" if "pitch_name" in ars.columns else ("pitch_type" if "pitch_type" in ars.columns else None)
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
        batters["whiff_percent"] = np.where(batters["has_whiff_p"] > 0, batters["whiff_x_p"] / batters["has_whiff_p"], np.nan)
        batters["xwoba"] = np.where(batters["has_woba_pa"] > 0, batters["woba_x_pa"] / batters["has_woba_pa"], np.nan)
        for rc in ("k_percent", "bb_percent", "barrel_batted_rate", "hard_hit_percent", "oz_swing_percent", "z_swing_percent", "z_swing_miss_percent"):
            batters[rc] = np.nan
        batters = batters.drop(columns=["whiff_x_p", "has_whiff_p", "woba_x_pa", "has_woba_pa"])

    batters = batters.merge(fam_pivot_rv.reset_index(), on="player_id", how="inner")

    for pc in ("k_percent", "bb_percent", "barrel_batted_rate", "hard_hit_percent", "oz_swing_percent", "z_swing_percent", "z_swing_miss_percent", "whiff_percent"):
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


def summarize_pa_group(pa_df: pd.DataFrame) -> dict:
    pa = len(pa_df)
    ev = pa_df["events"]
    singles = int((ev == "single").sum())
    doubles = int((ev == "double").sum())
    triples = int((ev == "triple").sum())
    hrs = int((ev == "home_run").sum())
    hits = singles + doubles + triples + hrs
    tb = singles + 2 * doubles + 3 * triples + 4 * hrs

    bb = int(ev.isin(BB_EVENTS).sum())
    hbp = int(ev.isin(HBP_EVENTS).sum())
    ks = int(ev.isin(K_EVENTS).sum())
    sf = int(ev.isin(SF_EVENTS).sum())
    sh = int(ev.isin(SH_EVENTS).sum())
    ci = int(ev.isin(CI_EVENTS).sum())
    bip_outs = int(ev.isin(BIP_OUT_EVENTS).sum())
    outs = ks + bip_outs + sf + sh

    ab = pa - bb - hbp - sf - sh - ci
    obp_denom = ab + bb + hbp + sf

    ba = hits / ab if ab > 0 else np.nan
    obp = (hits + bb + hbp) / obp_denom if obp_denom > 0 else np.nan
    slg = tb / ab if ab > 0 else np.nan
    k_rate = ks / pa if pa > 0 else np.nan
    bb_rate = bb / pa if pa > 0 else np.nan

    top_pitch = "---"
    if pa > 0:
        out_rows = pa_df[ev.isin(K_EVENTS | BIP_OUT_EVENTS | SF_EVENTS | SH_EVENTS)]
        if not out_rows.empty:
            vc = out_rows["pitch_name"].value_counts()
            top_pitch = f"{vc.index[0]} ({vc.iloc[0]} outs)"

    return {
        "PA": pa,
        "AB": ab,
        "Hits": hits,
        "Outs": outs,
        "K": ks,
        "BIP_Outs": bip_outs + sf + sh,
        "BB": bb,
        "HBP": hbp,
        "HR": hrs,
        "BA": ba,
        "OBP": obp,
        "SLG": slg,
        "K%": k_rate,
        "BB%": bb_rate,
        "Top Put-Away Pitch": top_pitch,
    }


def summarize_bip_data(sub_df: pd.DataFrame) -> dict:
    bip = sub_df[sub_df["description"] == "hit_into_play"]
    bip_n = len(bip)
    ev_series = bip["launch_speed"].dropna()
    la_series = bip["launch_angle"].dropna()
    xba_series = bip["estimated_ba_using_speedangle"].dropna()
    barrel_series = bip["launch_speed_angle"].dropna()
    bb_series = bip["bb_type"].dropna()

    return {
        "BIP": bip_n,
        "Tracked_BIP": len(ev_series),
        "Avg_EV": float(ev_series.mean()) if len(ev_series) > 0 else np.nan,
        "Max_EV": float(ev_series.max()) if len(ev_series) > 0 else np.nan,
        "Avg_LA": float(la_series.mean()) if len(la_series) > 0 else np.nan,
        "HardHit%": float((ev_series >= 95.0).mean()) if len(ev_series) > 0 else np.nan,
        "Barrel%": float((barrel_series == 6).mean()) if len(barrel_series) > 0 else np.nan,
        "BIP_xBA": float(xba_series.mean()) if len(xba_series) > 0 else np.nan,
        "GB%": float((bb_series == "ground_ball").mean()) if len(bb_series) > 0 else np.nan,
        "LD%": float((bb_series == "line_drive").mean()) if len(bb_series) > 0 else np.nan,
        "FB%": float(bb_series.isin(["fly_ball", "popup"]).mean()) if len(bb_series) > 0 else np.nan,
    }


def compute_optimal_pitch_call_v2(
    df: pd.DataFrame,
    batter_hand: str,
    balls: int,
    strikes: int,
    runners: str,
    matchup_mode: str,
    selected_batter_row: pd.Series | None,
    selected_archetype: str | None,
    statcast_bundle: dict | None,
) -> pd.DataFrame:
    p_counts = df["pitch_name"].value_counts()
    min_thresh = max(20, int(len(df) * 0.015))
    arsenal = p_counts[p_counts >= min_thresh].index.tolist()
    if not arsenal:
        arsenal = p_counts.index.tolist()

    hand_df = df if batter_hand == "All" else df[df["stand"] == batter_hand]
    if hand_df.empty:
        hand_df = df

    grp_label = count_group(balls, strikes)
    grp_df = hand_df[hand_df["count_grp"] == grp_label]
    exact_df = hand_df[(hand_df["balls"] == balls) & (hand_df["strikes"] == strikes)]
    exact_df = apply_base_filter(exact_df, runners)
    exact_total = len(exact_df)

    chase_z = 0.0
    whiff_z = 0.0
    if statcast_bundle is not None:
        ls = statcast_bundle["league_stats"]
        if matchup_mode == "Specific MLB Hitter" and selected_batter_row is not None:
            b_chase = selected_batter_row.get("oz_swing_percent", np.nan)
            b_whiff = selected_batter_row.get("whiff_percent", np.nan)
            if pd.notna(b_chase):
                chase_z = float(np.clip((b_chase - ls["chase_mean"]) / ls["chase_std"], -2.5, 2.5))
            if pd.notna(b_whiff):
                whiff_z = float(np.clip((b_whiff - ls["whiff_mean"]) / ls["whiff_std"], -2.5, 2.5))
        elif matchup_mode == "Statcast Archetype (K-Means)" and selected_archetype and selected_archetype != "League Average / Neutral":
            cs = statcast_bundle["cluster_summary"]
            row_c = cs[cs["Archetype"] == selected_archetype]
            if not row_c.empty:
                c_chase = row_c.iloc[0]["Chase%"]
                c_whiff = row_c.iloc[0]["Whiff%"]
                if pd.notna(c_chase):
                    chase_z = float(np.clip((c_chase - ls["chase_mean"]) / ls["chase_std"], -2.5, 2.5))
                if pd.notna(c_whiff):
                    whiff_z = float(np.clip((c_whiff - ls["whiff_mean"]) / ls["whiff_std"], -2.5, 2.5))

    rows = []
    for p in arsenal:
        p_all = hand_df[hand_df["pitch_name"] == p]
        p_grp = grp_df[grp_df["pitch_name"] == p]
        p_ex = exact_df[exact_df["pitch_name"] == p]

        n_all = int(p_all["pitcher_rv"].notna().sum())
        n_grp = int(p_grp["pitcher_rv"].notna().sum())
        n_ex = int(p_ex["pitcher_rv"].notna().sum())

        rv_all = float(p_all["pitcher_rv"].mean() * 100) if n_all > 0 else 0.0
        rv_grp = float(p_grp["pitcher_rv"].mean() * 100) if n_grp > 0 else rv_all
        rv_ex = float(p_ex["pitcher_rv"].mean() * 100) if n_ex > 0 else rv_grp

        shrunk_grp = (n_grp * rv_grp + 15.0 * rv_all) / (n_grp + 15.0) if (n_grp + 15.0) > 0 else rv_all
        pitcher_rv100 = (n_ex * rv_ex + 18.0 * shrunk_grp) / (n_ex + 18.0) if (n_ex + 18.0) > 0 else shrunk_grp

        metric_src = p_ex if len(p_ex) >= 10 else (p_grp if len(p_grp) >= 10 else p_all)
        csw = float(metric_src["is_csw"].mean()) if len(metric_src) > 0 else 0.0
        swings = int(metric_src["is_swing"].sum())
        whiffs = int(metric_src["is_whiff"].sum())
        pitcher_whiff = (whiffs / swings) if swings > 0 else 0.0
        zone_rate = float(metric_src["in_zone"].mean()) if len(metric_src) > 0 else 0.5

        pa_src = p_ex[p_ex["is_pa_end"]]
        if len(pa_src) < 5:
            pa_src = p_grp[p_grp["is_pa_end"]]
        pa_stats = summarize_pa_group(pa_src) if len(pa_src) > 0 else {"BA": np.nan}

        fam = pitch_family(p)
        hitter_raw_rv100 = np.nan
        hitter_pitch_n = 0
        hitter_pitch_whiff = np.nan
        shrunk_hitter_rv100 = 0.0

        if statcast_bundle is not None:
            if matchup_mode == "Specific MLB Hitter" and selected_batter_row is not None:
                pid = int(selected_batter_row["player_id"])
                b_fam = statcast_bundle["fam_agg"]
                f_row = b_fam[(b_fam["player_id"] == pid) & (b_fam["pitch_family"] == fam)]
                fam_rv = float(f_row.iloc[0]["batter_rv100"]) if not f_row.empty else 0.0
                fam_n = float(f_row.iloc[0]["pitches"]) if not f_row.empty else 0.0
                shrunk_fam_rv = (fam_n * fam_rv) / (fam_n + 220.0) if fam_n > 0 else 0.0

                b_ars = statcast_bundle["ars_agg"]
                p_row = b_ars[(b_ars["player_id"] == pid) & (b_ars["pitch_name"] == p)]
                if not p_row.empty:
                    hitter_raw_rv100 = float(p_row.iloc[0]["batter_rv100"])
                    hitter_pitch_n = int(p_row.iloc[0]["pitches"])
                    hitter_pitch_whiff = float(p_row.iloc[0]["whiff_percent"]) if pd.notna(p_row.iloc[0]["whiff_percent"]) else np.nan
                    shrunk_hitter_rv100 = (hitter_pitch_n * hitter_raw_rv100 + 140.0 * shrunk_fam_rv) / (hitter_pitch_n + 140.0)
                else:
                    shrunk_hitter_rv100 = shrunk_fam_rv
                    if not f_row.empty and pd.notna(f_row.iloc[0]["whiff_percent"]):
                        hitter_pitch_whiff = float(f_row.iloc[0]["whiff_percent"])

            elif matchup_mode == "Statcast Archetype (K-Means)" and selected_archetype and selected_archetype != "League Average / Neutral":
                c_fam = statcast_bundle["cluster_fam"]
                f_row = c_fam[(c_fam["archetype"] == selected_archetype) & (c_fam["pitch_family"] == fam)]
                fam_rv = float(f_row.iloc[0]["batter_rv100"]) if not f_row.empty else 0.0

                c_ars = statcast_bundle["cluster_pitch"]
                p_row = c_ars[(c_ars["archetype"] == selected_archetype) & (c_ars["pitch_name"] == p)]
                if not p_row.empty:
                    hitter_raw_rv100 = float(p_row.iloc[0]["batter_rv100"])
                    hitter_pitch_n = int(p_row.iloc[0]["pitches"])
                    hitter_pitch_whiff = float(p_row.iloc[0]["whiff_percent"]) if pd.notna(p_row.iloc[0]["whiff_percent"]) else np.nan
                    shrunk_hitter_rv100 = (hitter_pitch_n * hitter_raw_rv100 + 600.0 * fam_rv) / (hitter_pitch_n + 600.0)
                else:
                    shrunk_hitter_rv100 = fam_rv

        pitch_matchup_edge = -shrunk_hitter_rv100 * 0.70

        disc_mod = 0.0
        if strikes == 2:
            disc_mod += 0.35 * chase_z * (1.0 if fam in ("Breaking", "Offspeed") else -0.3)
            disc_mod += 0.35 * whiff_z * ((pitcher_whiff - 0.25) / 0.15)
        elif balls >= 2 and balls > strikes:
            if zone_rate < 0.44:
                disc_mod += 0.45 * chase_z
            else:
                disc_mod -= 0.20 * chase_z

        disc_mod = float(np.clip(disc_mod, -0.85, 0.85))
        total_matchup_adj = pitch_matchup_edge + disc_mod
        final_score = pitcher_rv100 + total_matchup_adj

        actual_usage = (len(p_ex) / exact_total * 100.0) if exact_total > 0 else (len(p_all) / len(hand_df) * 100.0)

        quad_src = p_grp if len(p_grp) >= 12 else p_all
        best_quad = "N/A"
        if not quad_src.empty:
            q_stats = (
                quad_src.groupby("target_quad", observed=True)
                .agg(n=("pitcher_rv", "size"), rv=("pitcher_rv", "mean"), csw=("is_csw", "mean"))
                .reset_index()
            )
            q_valid = q_stats[q_stats["n"] >= max(3, int(len(quad_src) * 0.08))]
            if q_valid.empty:
                q_valid = q_stats
            q_valid = q_valid.sort_values(["rv", "csw"], ascending=False)
            best_quad = str(q_valid.iloc[0]["target_quad"])

        rows.append({
            "Pitch": p,
            "Family": fam,
            "Pitcher RV/100": pitcher_rv100,
            "Hitter Raw RV/100": hitter_raw_rv100,
            "Hitter Pitches": hitter_pitch_n,
            "Hitter Whiff%": hitter_pitch_whiff,
            "Matchup Edge": total_matchup_adj,
            "Final Score": final_score,
            "Actual Usage %": actual_usage,
            "Spot Pitches": len(p_ex),
            "CSW%": csw,
            "Pitcher Whiff%": pitcher_whiff,
            "Ending BA": pa_stats["BA"],
            "Best Target": best_quad,
        })

    res = pd.DataFrame(rows)
    if res.empty:
        return res

    scores = res["Final Score"].values
    temp = 1.80
    shifted = (scores - np.max(scores)) / temp
    weights = np.exp(shifted)
    res["Optimal Mix %"] = (weights / weights.sum()) * 100.0
    res["Gap (Opt - Act)"] = res["Optimal Mix %"] - res["Actual Usage %"]
    return res.sort_values("Optimal Mix %", ascending=False).reset_index(drop=True)


@st.cache_resource(show_spinner="Training next-pitch prediction model...")
def train_pitch_model(cache_key: str, df: pd.DataFrame):
    model_df = df.copy()
    if len(model_df) > 40000:
        model_df = model_df.iloc[-40000:].copy()

    pitch_counts = model_df["pitch_name"].value_counts()
    min_class_n = max(15, int(len(model_df) * 0.01))
    valid_pitches = pitch_counts[pitch_counts >= min_class_n].index.tolist()
    model_df = model_df[model_df["pitch_name"].isin(valid_pitches)].copy()

    if len(valid_pitches) < 2 or len(model_df) < 80:
        return None

    model_df["r1"] = model_df["on_1b"].notna().astype(int)
    model_df["r2"] = model_df["on_2b"].notna().astype(int)
    model_df["r3"] = model_df["on_3b"].notna().astype(int)

    cat_cols = ["stand", "tto", "opp_team", "prev_pitch", "prev_height", "prev_result"]
    num_cols = ["balls", "strikes", "outs_when_up", "r1", "r2", "r3", "pitch_number"]
    feature_cols = cat_cols + num_cols

    categories = {}
    for col in cat_cols:
        model_df[col] = model_df[col].astype("category")
        categories[col] = model_df[col].cat.categories.tolist()

    classes = sorted(model_df["pitch_name"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    model_df["target"] = model_df["pitch_name"].map(class_to_idx)

    split_idx = int(len(model_df) * 0.80)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=20,
        subsample_for_bin=5000,
        random_state=42,
        verbose=-1,
    )
    clf.fit(train_df[feature_cols], train_df["target"])

    probs = clf.predict_proba(test_df[feature_cols])
    preds = probs.argmax(axis=1)
    y_test = test_df["target"].values

    top1 = accuracy_score(y_test, preds) * 100
    top2 = np.mean([y in np.argsort(p)[-2:] for y, p in zip(y_test, probs)]) * 100
    ll = log_loss(y_test, probs, labels=list(range(len(classes))))
    naive_acc = (y_test == train_df["target"].mode()[0]).mean() * 100

    return {
        "clf": clf,
        "classes": classes,
        "cat_cols": cat_cols,
        "categories": categories,
        "metrics": {
            "test_n": len(test_df),
            "naive_acc": naive_acc,
            "top1": top1,
            "top2": top2,
            "log_loss": ll,
        },
    }


# --- Header & Built-In Instructions ---
st.title("⚾ Pitch Read & Sequencing Lab")
st.caption("Analyze an individual pitcher or an entire MLB team's pitching staff — sequencing, exit data, count outcomes, real MLB hitter matchups, and staff leaderboards.")

with st.expander("📖 How to Use This Tool (Quick Guide)", expanded=False):
    st.markdown(
        """
        **1. Choose Scope (Left Sidebar):** Switch between **Individual Pitcher** and **Team Pitching Staff** (all 30 MLB teams). In Team Staff mode, you can filter instantly by **Starters vs. Relievers**, **RHP vs. LHP**, or pick specific arms from that roster without re-downloading.

        **2. Tab 1 — Sequencing Lab:** See what a pitcher or team staff throws in any count, base state, or right after a specific previous pitch & height—plus **Whiff%**, **Batting Average**, and **Ball-in-Play Exit Data** (Exit Velo, Launch Angle, Hard-Hit%, Barrel%, BIP xBA, GB%).

        **3. Tab 2 — Count Outcomes (BA / Outs):** See the exact Batting Average, OBP, SLG, Hits, Outs, Strikeouts, Walks, and HBP on **every ending count (`0-0` to `3-2`)**, plus the **percentage of each pitch type thrown** across every count.

        **4. Tab 3 — Optimal Pitch Call (v2 Statcast Matchup):** Blend the pitcher or staff's Runs Saved / 100 pitches with **real MLB Statcast batter profiles** (pick any MLB hitter or one of 5 K-Means archetypes).

        **5. Tab 4 — Coach vs. Model:** Lock in what pitch you expect next and compare your read against the LightGBM tendency model.

        **6. Tab 5 — Staff Leaderboard:** In Team Pitching Staff mode, sort and compare every pitcher on the staff side-by-side by Whiff%, BA, CSW%, Exit Velo, Hard-Hit%, Barrel%, and Runs Saved / 100.
        """
    )

# --- Sidebar: Scope, Pitcher/Team, Season & Staff Filters ---
with st.sidebar:
    st.header("1. Choose Scope")
    scope_mode = st.radio(
        "Analyze:",
        ["Individual Pitcher", "Team Pitching Staff"],
        index=0,
        key="scope_mode",
    )

    season_label = st.selectbox("Data Window", list(SEASON_RANGES.keys()), index=0)
    start_dt, end_dt, years_list = SEASON_RANGES[season_label]

    if scope_mode == "Individual Pitcher":
        pitcher_choice = st.selectbox("Pitcher", list(PRESET_PITCHERS.keys()))
        if PRESET_PITCHERS[pitcher_choice] is None:
            first_name = st.text_input("First Name", value="tarik")
            last_name = st.text_input("Last Name", value="skubal")
            known_id = None
            entity_label = f"{first_name.strip().title()} {last_name.strip().title()}"
        else:
            last_name, first_name, known_id = PRESET_PITCHERS[pitcher_choice]
            entity_label = pitcher_choice
        model_cache_key = f"pit_{last_name}_{first_name}_{start_dt}_{end_dt}"
    else:
        team_label = st.selectbox("MLB Team Pitching Staff", list(MLB_TEAMS.keys()), index=0)
        team_code = MLB_TEAMS[team_label]
        entity_label = f"{team_label} Pitching Staff"
        model_cache_key = f"team_{team_code}_{start_dt}_{end_dt}"

    st.divider()
    if scope_mode == "Team Pitching Staff":
        st.caption("Tip: First load for a 1-season team staff (~23k pitches) takes ~6–12 seconds, then caches for 24 hrs. Use the Staff Filters below to slice instantly.")
    else:
        st.caption("Tip: Switch to 2–3 Seasons for deeper sample sizes on rare counts, exit data, and hitter pitch-type splits.")

# Load base dataset
if scope_mode == "Individual Pitcher":
    base_df = load_pitcher_data(last_name, first_name, start_dt, end_dt, known_id=known_id)
else:
    base_df = load_team_pitching_data(team_code, tuple(years_list))

if base_df.empty:
    st.warning(
        f"No Statcast pitches found for **{entity_label}** in **{season_label}**. "
        "Double-check spelling or switch to a wider Data Window in the sidebar."
    )
    st.stop()

# Sidebar Staff Sub-Filters when in Team Pitching Staff mode
df = base_df.copy()
active_staff_tag = ""
if scope_mode == "Team Pitching Staff":
    with st.sidebar:
        st.header("2. Filter Team Staff")
        staff_role_filter = st.selectbox(
            "Pitcher Role",
            ["All Staff", "Starters (SP)", "Relievers (RP)"],
            index=0,
            key="staff_role_filter",
        )
        staff_hand_filter = st.selectbox(
            "Pitcher Hand (Throws)",
            ["All", "RHP (R)", "LHP (L)"],
            index=0,
            key="staff_hand_filter",
        )

        # Build roster list after Role/Hand filter, ordered by pitch count
        roster_df = base_df.copy()
        if staff_role_filter != "All Staff":
            roster_df = roster_df[roster_df["staff_role"] == staff_role_filter]
        if staff_hand_filter == "RHP (R)":
            roster_df = roster_df[roster_df["p_throws"] == "R"]
        elif staff_hand_filter == "LHP (L)":
            roster_df = roster_df[roster_df["p_throws"] == "L"]

        roster_counts = roster_df["pitcher_name"].value_counts()
        roster_names = roster_counts.index.tolist()
        selected_arms = st.multiselect(
            f"Isolate Specific Pitcher(s) (optional — {len(roster_names)} arms):",
            options=roster_names,
            default=[],
            key="staff_selected_arms",
        )

    df = roster_df
    if selected_arms:
        df = df[df["pitcher_name"].isin(selected_arms)]

    filter_tags = []
    if staff_role_filter != "All Staff":
        filter_tags.append(staff_role_filter)
    if staff_hand_filter != "All":
        filter_tags.append(staff_hand_filter.split()[0])
    if selected_arms:
        filter_tags.append(", ".join(selected_arms[:3]) + ("..." if len(selected_arms) > 3 else ""))
    if filter_tags:
        active_staff_tag = " | " + " • ".join(filter_tags)
        entity_label = f"{team_label} ({' • '.join(filter_tags)})"

    model_cache_key = f"{model_cache_key}_{staff_role_filter}_{staff_hand_filter}_{'_'.join(sorted(selected_arms))}"

if df.empty:
    st.warning("No pitches match your current Team Staff sub-filters in the sidebar. Reset one filter to view data.")
    st.stop()

pitch_list = sorted(df["pitch_name"].unique().tolist())
opp_list = ["All"] + sorted(df["opp_team"].dropna().unique().tolist())

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Sequencing Lab",
    "📋 Count Outcomes (BA / Outs)",
    "🧠 Optimal Pitch Call (v2 Matchup)",
    "🎯 Coach vs. Model",
    "👥 Staff Leaderboard",
])

# =========================================================
# TAB 1: SEQUENCING & TENDENCY LAB
# =========================================================
with tab1:
    n_arms_total = int(df["pitcher"].nunique())
    arms_suffix = f" across {n_arms_total} pitchers" if scope_mode == "Team Pitching Staff" else ""
    st.subheader(f"{entity_label} — {season_label} ({len(df):,} total pitches{arms_suffix})")

    st.markdown("**Game Situation**")
    r1c1, r1c2, r1c3, r1c4, r1c5, r1c6 = st.columns(6)
    batter_hand = r1c1.selectbox("Batter Hand", ["All", "R", "L"], key="t1_hand")
    balls = r1c2.selectbox("Balls", ["Any", "0", "1", "2", "3"], index=2, key="t1_balls")
    strikes = r1c3.selectbox("Strikes", ["Any", "0", "1", "2"], index=3, key="t1_strikes")
    outs = r1c4.selectbox("Outs", ["Any", "0", "1", "2"], key="t1_outs")
    runners = r1c5.selectbox("Bases", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], key="t1_bases")
    tto = r1c6.selectbox("Times Thru Order", ["Any", "1st", "2nd", "3rd+"], key="t1_tto")

    st.markdown("**Previous Pitch & Matchup Context**")
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    prev_p_opts = ["Any", "First Pitch of AB"] + pitch_list
    default_prev = prev_p_opts.index("4-Seam Fastball") if "4-Seam Fastball" in prev_p_opts else 0
    prev_pitch = r2c1.selectbox("Previous Pitch", prev_p_opts, index=default_prev, key="t1_prev_p")
    prev_height = r2c2.selectbox(
        "Previous Pitch Height",
        ["Any", "Up / Elevated", "Middle", "Down / Low", "First Pitch of AB"],
        index=1 if default_prev > 0 else 0,
        key="t1_prev_h",
    )
    prev_result = r2c3.selectbox(
        "Previous Pitch Result",
        ["Any", "Ball", "Called Strike", "Whiff", "Foul", "First Pitch of AB"],
        key="t1_prev_r",
    )
    opp_team = r2c4.selectbox("Opponent Team", opp_list, key="t1_opp")

    sub = df.copy()
    if batter_hand != "All":
        sub = sub[sub["stand"] == batter_hand]
    if balls != "Any":
        sub = sub[sub["balls"] == int(balls)]
    if strikes != "Any":
        sub = sub[sub["strikes"] == int(strikes)]
    if outs != "Any":
        sub = sub[sub["outs_when_up"] == int(outs)]
    sub = apply_base_filter(sub, runners)
    if tto != "Any":
        sub = sub[sub["tto"] == tto]
    if opp_team != "All":
        sub = sub[sub["opp_team"] == opp_team]
    if prev_pitch != "Any":
        sub = sub[sub["prev_pitch"] == prev_pitch]
    if prev_height != "Any":
        sub = sub[sub["prev_height"] == prev_height]
    if prev_result != "Any":
        sub = sub[sub["prev_result"] == prev_result]

    n = len(sub)
    if n == 0:
        st.info("No pitches matched that exact combination. Try setting one filter back to **Any** or widening the Data Window in the sidebar.")
    else:
        if n < 15:
            st.warning(f"Small sample size ({n} pitches). Consider loosening one filter or switching to 2–3 Seasons in the sidebar.")

        mix = sub["pitch_name"].value_counts(normalize=True).mul(100).round(1)
        swings = int(sub["is_swing"].sum())
        whiffs = int(sub["is_whiff"].sum())
        whiff_str = f"{(whiffs / swings * 100):.1f}%" if swings > 0 else "N/A"

        seq_pa = summarize_pa_group(sub[sub["is_pa_end"]])
        seq_bip = summarize_bip_data(sub)

        # Row 1: Core Pitch Mix, Whiff & Batting Average
        m1, m2, m3, m4 = st.columns(4)
        p_delta = f"{int(sub['pitcher'].nunique())} pitchers" if scope_mode == "Team Pitching Staff" else None
        m1.metric("Matching Pitches", f"{n:,}", delta=p_delta, delta_color="off")
        m2.metric("Most Likely Next Pitch", f"{mix.index[0]} ({mix.iloc[0]:.1f}%)")
        m3.metric("Whiff / Swing Rate", whiff_str, delta=f"{whiffs} whiffs / {swings} swings", delta_color="off")
        ba_delta = f"{seq_pa['Hits']}-for-{seq_pa['AB']} ({seq_pa['PA']} PA ended)" if seq_pa["AB"] > 0 else f"{seq_pa['PA']} PA ended"
        m4.metric("Batting Average (BA)", fmt_avg(seq_pa["BA"]), delta=ba_delta, delta_color="off")

        # Row 2: Ball-in-Play Exit Data
        st.markdown("**Ball-in-Play (BIP) Exit Data**")
        b1, b2, b3, b4, b5, b6 = st.columns(6)
        b1.metric("Balls in Play (BIP)", f"{seq_bip['BIP']:,}")
        ev_delta = f"Max {seq_bip['Max_EV']:.1f} mph" if pd.notna(seq_bip["Max_EV"]) else None
        b2.metric("Avg Exit Velo", fmt_num(seq_bip["Avg_EV"], " mph"), delta=ev_delta, delta_color="off")
        b3.metric("Avg Launch Angle", fmt_num(seq_bip["Avg_LA"], "°"))
        b4.metric("Hard-Hit% (95+ mph)", fmt_pct(seq_bip["HardHit%"]))
        b5.metric("Barrel%", fmt_pct(seq_bip["Barrel%"]))
        gb_ld_delta = (
            f"GB {fmt_pct(seq_bip['GB%'])} | LD {fmt_pct(seq_bip['LD%'])}"
            if pd.notna(seq_bip["GB%"])
            else None
        )
        b6.metric("BIP xBA", fmt_avg(seq_bip["BIP_xBA"]), delta=gb_ld_delta, delta_color="off")

        focus_opts = ["All"] + sorted(sub["pitch_name"].unique().tolist())
        map_focus = st.radio("Focus Location Heatmap on:", focus_opts, horizontal=True)
        heat_df = sub if map_focus == "All" else sub[sub["pitch_name"] == map_focus]

        col_left, col_right = st.columns(2)
        with col_left:
            fig1, ax1 = plt.subplots(figsize=(6.5, 5))
            sns.barplot(x=mix.values, y=mix.index, ax=ax1, palette="viridis", hue=mix.index, legend=False)
            ax1.set_title(f"{entity_label} — Next Pitch Mix (n={n:,})")
            ax1.set_xlabel("Usage (%)")
            ax1.set_ylabel("")
            ax1.set_xlim(0, 108)
            for i, v in enumerate(mix.values):
                ax1.text(v + 1.5, i, f"{v:.1f}%", va="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_right:
            # Cap scatterplot points to 1,500 random points for crisp plotting on massive team samples
            plot_pts = heat_df.sample(1500, random_state=42) if len(heat_df) > 1500 else heat_df
            fig2, ax2 = plt.subplots(figsize=(6.5, 5.5))
            if len(heat_df) >= 8:
                try:
                    kde_src = heat_df.sample(4000, random_state=42) if len(heat_df) > 4000 else heat_df
                    sns.kdeplot(
                        data=kde_src, x="plate_x", y="plate_z",
                        fill=True, cmap="Reds", alpha=0.65, levels=8, thresh=0.1, ax=ax2,
                    )
                except Exception:
                    pass
            sns.scatterplot(
                data=plot_pts, x="plate_x", y="plate_z",
                hue="pitch_name", s=40 if len(plot_pts) > 400 else 55,
                alpha=0.65 if len(plot_pts) > 400 else 0.85,
                edgecolor="white", linewidth=0.4, ax=ax2,
            )
            sz_bot = heat_df["sz_bot"].median() if heat_df["sz_bot"].notna().any() else 1.5
            sz_top = heat_df["sz_top"].median() if heat_df["sz_top"].notna().any() else 3.5
            ax2.add_patch(
                patches.Rectangle((-0.83, sz_bot), 1.66, sz_top - sz_bot, fill=False, edgecolor="black", linewidth=2)
            )
            ax2.set_xlim(-2.2, 2.2)
            ax2.set_ylim(0.5, 4.5)
            ax2.set_aspect("equal")
            ax2.set_title(f"Catcher's View Location (n={len(heat_df):,})")
            ax2.set_xlabel("Horizontal Position (ft)  [← RHB Box | LHB Box →]")
            ax2.set_ylabel("Height from Ground (ft)")
            ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        # Breakdown table by Next Pitch Type: Whiff%, BA, and Exit Data
        st.divider()
        st.markdown("**Results & Ball-in-Play Exit Data by Next Pitch Type**")
        seq_rows = []
        for p_name, grp in sub.groupby("pitch_name"):
            p_sw = int(grp["is_swing"].sum())
            p_wh = int(grp["is_whiff"].sum())
            p_pa = summarize_pa_group(grp[grp["is_pa_end"]])
            p_bip = summarize_bip_data(grp)
            seq_rows.append({
                "Pitch Type": p_name,
                "Pitches": len(grp),
                "Usage %": f"{(len(grp) / n * 100):.1f}%",
                "Whiff%": f"{(p_wh / p_sw * 100):.1f}%" if p_sw > 0 else "---",
                "BA": fmt_avg(p_pa["BA"]),
                "H / AB": f"{p_pa['Hits']}/{p_pa['AB']}" if p_pa["AB"] > 0 else "0/0",
                "BIP": p_bip["BIP"],
                "Avg EV": fmt_num(p_bip["Avg_EV"], " mph"),
                "Max EV": fmt_num(p_bip["Max_EV"], " mph"),
                "Avg LA": fmt_num(p_bip["Avg_LA"], "°"),
                "Hard-Hit%": fmt_pct(p_bip["HardHit%"]),
                "Barrel%": fmt_pct(p_bip["Barrel%"]),
                "BIP xBA": fmt_avg(p_bip["BIP_xBA"]),
                "GB%": fmt_pct(p_bip["GB%"]),
            })
        seq_tbl = pd.DataFrame(seq_rows).sort_values("Pitches", ascending=False)
        st.dataframe(seq_tbl, width="stretch", hide_index=True)

# =========================================================
# TAB 2: COUNT-BY-COUNT TERMINAL OUTCOMES & PITCH USAGE
# =========================================================
with tab2:
    st.subheader(f"{entity_label} — Batting Average, Terminal Outcomes & Pitch Mix by Count")
    st.caption("Every plate appearance that ended (Out, Hit, Strikeout, Walk, or HBP) plus the exact percentage of each pitch type thrown in every count.")

    c2_1, c2_2, c2_3, c2_4 = st.columns(4)
    co_hand = c2_1.selectbox("Batter Hand", ["All", "R", "L"], key="co_hand")
    co_bases = c2_2.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], key="co_bases")
    co_pitch = c2_3.selectbox("Ending Pitch Type", ["All"] + pitch_list, key="co_pitch")
    co_tto = c2_4.selectbox("Times Thru Order", ["Any", "1st", "2nd", "3rd+"], key="co_tto")

    all_cnt_sub = df.copy()
    if co_hand != "All":
        all_cnt_sub = all_cnt_sub[all_cnt_sub["stand"] == co_hand]
    all_cnt_sub = apply_base_filter(all_cnt_sub, co_bases)
    if co_tto != "Any":
        all_cnt_sub = all_cnt_sub[all_cnt_sub["tto"] == co_tto]

    pa_sub = all_cnt_sub[all_cnt_sub["is_pa_end"]].copy()
    if co_pitch != "All":
        pa_sub = pa_sub[pa_sub["pitch_name"] == co_pitch]

    if pa_sub.empty:
        st.info("No completed plate appearances matched those filters. Loosen one filter or widen the Data Window.")
    else:
        overall = summarize_pa_group(pa_sub)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Completed PAs", f"{overall['PA']:,}")
        k2.metric("Overall BA", fmt_avg(overall["BA"]))
        k3.metric("Overall OBP", fmt_avg(overall["OBP"]))
        k4.metric("Strikeout Rate (K%)", fmt_pct(overall["K%"]))
        bb_hbp_rate = (overall["BB"] + overall["HBP"]) / overall["PA"] if overall["PA"] > 0 else np.nan
        k5.metric("Walk + HBP Rate", fmt_pct(bb_hbp_rate))

        count_rows = []
        for cnt in ALL_COUNTS:
            c_df = pa_sub[pa_sub["count_str"] == cnt]
            stats = summarize_pa_group(c_df)
            stats["Count"] = cnt
            count_rows.append(stats)

        overall_row = overall.copy()
        overall_row["Count"] = "ALL COUNTS"
        count_df_raw = pd.DataFrame(count_rows)
        display_df = pd.DataFrame(count_rows + [overall_row])

        display_table = pd.DataFrame({
            "Count": display_df["Count"],
            "PA": display_df["PA"],
            "AB": display_df["AB"],
            "Hits": display_df["Hits"],
            "Outs": display_df["Outs"],
            "K": display_df["K"],
            "BB": display_df["BB"],
            "HBP": display_df["HBP"],
            "HR": display_df["HR"],
            "BA": display_df["BA"].apply(fmt_avg),
            "OBP": display_df["OBP"].apply(fmt_avg),
            "SLG": display_df["SLG"].apply(fmt_avg),
            "K%": display_df["K%"].apply(fmt_pct),
            "BB%": display_df["BB%"].apply(fmt_pct),
            "Top Put-Away Pitch": display_df["Top Put-Away Pitch"],
        })

        st.dataframe(display_table, width="stretch", hide_index=True, height=495)

        ch_left, ch_right = st.columns(2)
        with ch_left:
            ba_plot = count_df_raw.copy()
            ba_vals = ba_plot["BA"].fillna(0.0).values
            fig_ba, ax_ba = plt.subplots(figsize=(6.8, 4.6))
            colors = [
                "#2ca02c" if (pd.notna(v) and v <= 0.200)
                else ("#d62728" if (pd.notna(v) and v >= 0.300) else "#4c78a8")
                for v in ba_plot["BA"]
            ]
            bars = ax_ba.bar(ba_plot["Count"], ba_vals, color=colors, edgecolor="white")
            if pd.notna(overall["BA"]):
                ax_ba.axhline(
                    overall["BA"],
                    color="black",
                    linestyle="--",
                    linewidth=1.3,
                    label=f"Overall BA ({fmt_avg(overall['BA'])})",
                )
                ax_ba.legend(loc="upper right", fontsize=8)
            for bar, ab_n, raw_ba in zip(bars, ba_plot["AB"], ba_plot["BA"]):
                label_txt = f"{fmt_avg(raw_ba)}\n(n={ab_n})" if ab_n > 0 else "n=0"
                y_pos = bar.get_height() + 0.015
                ax_ba.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_pos,
                    label_txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )
            ax_ba.set_ylim(0, max(0.55, float(np.nanmax(ba_vals)) + 0.14))
            ax_ba.set_title("Batting Average on Ending Count (Green ≤ .200 | Red ≥ .300)")
            ax_ba.set_ylabel("Batting Average (BA)")
            ax_ba.set_xlabel("Count When Plate Appearance Ended")
            plt.tight_layout()
            st.pyplot(fig_ba)
            plt.close(fig_ba)

        with ch_right:
            mix_plot = count_df_raw[count_df_raw["PA"] > 0].copy()
            if not mix_plot.empty:
                pa_tot = mix_plot["PA"].values.astype(float)
                k_pct = mix_plot["K"].values / pa_tot * 100
                bip_out_pct = mix_plot["BIP_Outs"].values / pa_tot * 100
                hit_pct = mix_plot["Hits"].values / pa_tot * 100
                free_pct = (mix_plot["BB"].values + mix_plot["HBP"].values) / pa_tot * 100

                fig_mix, ax_mix = plt.subplots(figsize=(6.8, 4.6))
                x_lbls = mix_plot["Count"].values
                ax_mix.bar(x_lbls, k_pct, label="Strikeout (K)", color="#1f77b4")
                ax_mix.bar(x_lbls, bip_out_pct, bottom=k_pct, label="Out in Play", color="#7ec8e3")
                ax_mix.bar(x_lbls, hit_pct, bottom=k_pct + bip_out_pct, label="Hit", color="#d62728")
                ax_mix.bar(
                    x_lbls,
                    free_pct,
                    bottom=k_pct + bip_out_pct + hit_pct,
                    label="Walk / HBP",
                    color="#ff9800",
                )
                ax_mix.set_ylim(0, 108)
                ax_mix.set_ylabel("Share of Ended PAs (%)")
                ax_mix.set_xlabel("Count When Plate Appearance Ended")
                ax_mix.set_title("Terminal Outcome Breakdown by Ending Count")
                ax_mix.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=7.5, frameon=False)
                plt.tight_layout()
                st.pyplot(fig_mix)
                plt.close(fig_mix)

        # Pitch Type Percentage Thrown by Count
        st.divider()
        st.markdown("**Pitch Type Percentage Thrown by Count**")
        mix_scope = st.radio(
            "Calculate Pitch Type % Over:",
            ["All Pitches Thrown in Count", "PA-Ending Pitches Only"],
            horizontal=True,
            key="co_mix_scope",
        )
        mix_src = all_cnt_sub if mix_scope == "All Pitches Thrown in Count" else all_cnt_sub[all_cnt_sub["is_pa_end"]]

        if not mix_src.empty:
            vc_all = mix_src["pitch_name"].value_counts()
            # Keep pitch types representing >= 0.5% of pitches in the display chart/table to avoid ultra-rare clutter
            ordered_pitches = vc_all[vc_all >= max(3, int(len(mix_src) * 0.004))].index.tolist()
            if not ordered_pitches:
                ordered_pitches = vc_all.index.tolist()

            pct_rows_display = []
            pct_rows_numeric = []

            for cnt in ALL_COUNTS + ["ALL COUNTS"]:
                c_slice = mix_src if cnt == "ALL COUNTS" else mix_src[mix_src["count_str"] == cnt]
                tot_c = len(c_slice)
                vc_c = c_slice["pitch_name"].value_counts()

                row_disp = {"Count": cnt, "Pitches": tot_c}
                row_num = {"Count": cnt, "Pitches": tot_c}
                for p_col in ordered_pitches:
                    pct_val = (vc_c.get(p_col, 0) / tot_c * 100.0) if tot_c > 0 else 0.0
                    row_disp[p_col] = f"{pct_val:.1f}%" if tot_c > 0 else "---"
                    row_num[p_col] = pct_val
                pct_rows_display.append(row_disp)
                if cnt != "ALL COUNTS":
                    pct_rows_numeric.append(row_num)

            st.dataframe(pd.DataFrame(pct_rows_display), width="stretch", hide_index=True, height=495)

            num_df = pd.DataFrame(pct_rows_numeric)
            num_df = num_df[num_df["Pitches"] > 0]
            if not num_df.empty:
                fig_pmix, ax_pmix = plt.subplots(figsize=(11.5, 4.2))
                palette_p = sns.color_palette("tab10", n_colors=len(ordered_pitches))
                bottoms = np.zeros(len(num_df))
                x_cnts = num_df["Count"].values
                for idx_p, p_col in enumerate(ordered_pitches):
                    vals = num_df[p_col].values
                    ax_pmix.bar(x_cnts, vals, bottom=bottoms, label=p_col, color=palette_p[idx_p], edgecolor="white", linewidth=0.5)
                    for xi, (v, btm) in enumerate(zip(vals, bottoms)):
                        if v >= 11.0:
                            ax_pmix.text(xi, btm + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
                    bottoms += vals
                ax_pmix.set_ylim(0, 108)
                ax_pmix.set_ylabel("Pitch Usage (%)")
                ax_pmix.set_xlabel("Count")
                ax_pmix.set_title(f"{entity_label} — Pitch Mix (%) by Count ({mix_scope})")
                ax_pmix.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1.18),
                    ncol=min(6, len(ordered_pitches)),
                    fontsize=8,
                    frameon=False,
                )
                plt.tight_layout()
                st.pyplot(fig_pmix)
                plt.close(fig_pmix)

        # Single-count pitch-by-pitch drilldown
        st.divider()
        st.markdown("**Drill Down Into Any Single Count (Usage % & Outcomes by Pitch Type)**")
        drill_count = st.selectbox("Inspect Count:", ALL_COUNTS, index=ALL_COUNTS.index("1-2"), key="co_drill")
        drill_all = all_cnt_sub[all_cnt_sub["count_str"] == drill_count].copy()

        if drill_all.empty:
            st.info(f"No pitches found on a **{drill_count}** count with current filters.")
        else:
            total_drill_pitches = len(drill_all)
            total_drill_pas = int(drill_all["is_pa_end"].sum())
            p_rows = []
            for p_name, grp in drill_all.groupby("pitch_name"):
                p_pa = grp[grp["is_pa_end"]]
                st_p = summarize_pa_group(p_pa)
                sw = int(grp["is_swing"].sum())
                wh = int(grp["is_whiff"].sum())
                rv100 = float(grp["pitcher_rv"].mean() * 100) if grp["pitcher_rv"].notna().any() else np.nan
                p_rows.append({
                    "Pitch Type": p_name,
                    "Total Pitches": len(grp),
                    "Thrown %": f"{(len(grp) / total_drill_pitches * 100):.1f}%",
                    "Ended PAs": st_p["PA"],
                    "Ended PA %": f"{(st_p['PA'] / total_drill_pas * 100):.1f}%" if total_drill_pas > 0 else "---",
                    "Hits": st_p["Hits"],
                    "Outs": st_p["Outs"],
                    "K": st_p["K"],
                    "BB+HBP": st_p["BB"] + st_p["HBP"],
                    "BA": fmt_avg(st_p["BA"]),
                    "OBP": fmt_avg(st_p["OBP"]),
                    "Whiff%": f"{(wh / sw * 100):.1f}%" if sw > 0 else "---",
                    "Runs Saved / 100": f"{rv100:+.2f}" if pd.notna(rv100) else "---",
                })
            if p_rows:
                drill_tbl = pd.DataFrame(p_rows).sort_values("Total Pitches", ascending=False)
                st.dataframe(drill_tbl, width="stretch", hide_index=True)

# =========================================================
# TAB 3: V2 OPTIMAL PITCH CALL (REAL MLB STATCAST MATCHUPS)
# =========================================================
with tab3:
    st.subheader(f"Optimal Pitch Call (v2 Real Statcast Matchup) — {entity_label}")
    st.caption(
        "Blends the pitcher or staff's Empirical Bayes-shrunk Runs Saved / 100 pitches with live Baseball Savant "
        "batter pitch-type performance and K-Means plate-discipline archetypes."
    )

    statcast_bundle = load_statcast_batter_profiles(tuple(years_list))

    if statcast_bundle is None:
        st.warning("Could not fetch live Baseball Savant batter leaderboards right now. Falling back to pitcher-only baseline.")
        matchup_mode = "Pitcher Baseline Only"
        selected_batter_row = None
        selected_archetype = "League Average / Neutral"
    else:
        batters_df = statcast_bundle["batters"]
        cs_df = statcast_bundle["cluster_summary"]

        m_col1, m_col2 = st.columns([1.3, 2.2])
        matchup_mode = m_col1.radio(
            "Matchup Mode",
            ["Specific MLB Hitter", "Statcast Archetype (K-Means)"],
            horizontal=True,
            key="opt_mode",
        )

        selected_batter_row = None
        selected_archetype = None

        if matchup_mode == "Specific MLB Hitter":
            batter_names = batters_df["batter_name"].tolist()
            default_idx = 0
            for candidate in ("Yordan Alvarez", "Aaron Judge", "Shohei Ohtani", "Bobby Witt Jr.", "Corey Seager", "Jose Altuve"):
                if candidate in batter_names:
                    default_idx = batter_names.index(candidate)
                    break
            chosen_batter = m_col2.selectbox(
                f"Pick Any MLB Hitter ({len(batter_names)} Statcast profiles — type to search):",
                batter_names,
                index=default_idx,
                key="opt_batter_select",
            )
            selected_batter_row = batters_df[batters_df["batter_name"] == chosen_batter].iloc[0]

            b_id = int(selected_batter_row["player_id"])
            bvp_df = df[df["batter"] == b_id]
            bvp_note = ""
            if not bvp_df.empty:
                bvp_pa = summarize_pa_group(bvp_df[bvp_df["is_pa_end"]])
                bvp_note = (
                    f" • **Direct H2H in {season_label}:** {len(bvp_df)} pitches "
                    f"({bvp_pa['Hits']}-for-{bvp_pa['AB']}, {bvp_pa['K']} K, {bvp_pa['BB']} BB)"
                )

            st.info(
                f"**{chosen_batter}** — Data-Driven Archetype: **{selected_batter_row['archetype']}** "
                f"({int(selected_batter_row['pa']):,} PA){bvp_note}"
            )

            sc1, sc2, sc3, sc4, sc5, sc6, sc7 = st.columns(7)
            sc1.metric("xwOBA", fmt_avg(selected_batter_row["xwoba"]))
            sc2.metric("Chase%", fmt_pct_already100(selected_batter_row["oz_swing_percent"]))
            sc3.metric("Whiff%", fmt_pct_already100(selected_batter_row["whiff_percent"]))
            sc4.metric("BB%", fmt_pct_already100(selected_batter_row["bb_percent"]))
            sc5.metric("vs Fastball", f"{selected_batter_row['fb_rv100']:+.1f}", help="Batter Run Value / 100 pitches (+ = crushes, - = struggles)")
            sc6.metric("vs Breaking", f"{selected_batter_row['brk_rv100']:+.1f}", help="Batter Run Value / 100 pitches (+ = crushes, - = struggles)")
            sc7.metric("vs Offspeed", f"{selected_batter_row['off_rv100']:+.1f}", help="Batter Run Value / 100 pitches (+ = crushes, - = struggles)")

        else:
            arch_options = cs_df["Archetype"].tolist() + ["League Average / Neutral"]
            selected_archetype = m_col2.selectbox(
                "Choose Data-Driven MLB Hitter Archetype (K-Means Cluster):",
                arch_options,
                index=0,
                key="opt_arch_select",
            )
            if selected_archetype != "League Average / Neutral":
                arow = cs_df[cs_df["Archetype"] == selected_archetype].iloc[0]
                st.info(
                    f"**{selected_archetype}** ({int(arow['Hitters'])} MLB hitters) — "
                    f"Examples: *{arow['Example MLB Hitters']}*"
                )
                sc1, sc2, sc3, sc4, sc5, sc6, sc7 = st.columns(7)
                sc1.metric("Avg xwOBA", fmt_avg(arow["xwOBA"]))
                sc2.metric("Avg Chase%", fmt_pct_already100(arow["Chase%"]))
                sc3.metric("Avg Whiff%", fmt_pct_already100(arow["Whiff%"]))
                sc4.metric("Avg BB%", fmt_pct_already100(arow["BB%"]))
                sc5.metric("vs Fastball", f"{arow['vs FB (RV/100)']:+.1f}")
                sc6.metric("vs Breaking", f"{arow['vs Brk (RV/100)']:+.1f}")
                sc7.metric("vs Offspeed", f"{arow['vs Off (RV/100)']:+.1f}")

    default_hand_idx = 0
    if matchup_mode == "Specific MLB Hitter" and selected_batter_row is not None:
        bvp_hand = df[df["batter"] == int(selected_batter_row["player_id"])]["stand"].dropna()
        if not bvp_hand.empty:
            top_h = bvp_hand.mode().iloc[0]
            if top_h == "L":
                default_hand_idx = 1

    o1, o2, o3, o4 = st.columns(4)
    opt_hand = o1.selectbox("Batter Hand (Platoon Split)", ["R", "L", "All"], index=default_hand_idx, key="opt_hand")
    opt_balls = o2.selectbox("Balls", [0, 1, 2, 3], index=1, key="opt_balls")
    opt_strikes = o3.selectbox("Strikes", [0, 1, 2], index=2, key="opt_strikes")
    opt_bases = o4.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], key="opt_bases")

    opt_df = compute_optimal_pitch_call_v2(
        df=df,
        batter_hand=opt_hand,
        balls=opt_balls,
        strikes=opt_strikes,
        runners=opt_bases,
        matchup_mode=matchup_mode,
        selected_batter_row=selected_batter_row,
        selected_archetype=selected_archetype,
        statcast_bundle=statcast_bundle,
    )

    if opt_df.empty:
        st.warning("Not enough pitch data to generate a recommendation for this selection.")
    else:
        top = opt_df.iloc[0]
        second = opt_df.iloc[1] if len(opt_df) > 1 else None
        target_label = (
            selected_batter_row["batter_name"]
            if (matchup_mode == "Specific MLB Hitter" and selected_batter_row is not None)
            else (selected_archetype or "Neutral")
        )

        call_str = f"{top['Pitch']} ({top['Optimal Mix %']:.0f}%)"
        if second is not None:
            call_str += f"  /  Counter: {second['Pitch']} ({second['Optimal Mix %']:.0f}%)"

        st.success(
            f"**Recommended Call ({opt_balls}-{opt_strikes} vs {target_label} | {opt_hand}HB Split):**  \n"
            f"**Primary:** {call_str} — **Best Historical Target:** `{top['Best Target']}`"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Recommended Mix (#1)", f"{top['Optimal Mix %']:.1f}%", f"{top['Gap (Opt - Act)']:+.1f}% vs Actual")
        k2.metric("Staff/Pitcher Baseline (RV/100)", f"{top['Pitcher RV/100']:+.2f}")
        k3.metric("Statcast Matchup Edge", f"{top['Matchup Edge']:+.2f}", help="Positive = batter struggles vs. this pitch; negative = batter hits it well")
        k4.metric("Best Historical Target", top["Best Target"])

        oc_left, oc_right = st.columns(2)
        with oc_left:
            fig_opt, ax_opt = plt.subplots(figsize=(6.8, 4.8))
            y_pos = np.arange(len(opt_df))
            bar_h = 0.36
            ax_opt.barh(
                y_pos - bar_h / 2,
                opt_df["Optimal Mix %"],
                height=bar_h,
                label="Recommended Optimal Mix (%)",
                color="#2ca02c",
            )
            ax_opt.barh(
                y_pos + bar_h / 2,
                opt_df["Actual Usage %"],
                height=bar_h,
                label="Actual Historical Usage (%)",
                color="#7f7f7f",
                alpha=0.8,
            )
            ax_opt.set_yticks(y_pos)
            ax_opt.set_yticklabels(opt_df["Pitch"])
            ax_opt.invert_yaxis()
            ax_opt.set_xlim(0, max(65, float(max(opt_df["Optimal Mix %"].max(), opt_df["Actual Usage %"].max())) + 14))
            ax_opt.set_xlabel("Share (%)")
            ax_opt.set_title("Optimal Mix vs. Actual Usage (Green > Gray = Under-Thrown)")
            for i, (opt_v, act_v) in enumerate(zip(opt_df["Optimal Mix %"], opt_df["Actual Usage %"])):
                ax_opt.text(opt_v + 1.0, i - bar_h / 2, f"{opt_v:.1f}%", va="center", fontsize=8, fontweight="bold", color="#1b5e20")
                ax_opt.text(act_v + 1.0, i + bar_h / 2, f"{act_v:.1f}%", va="center", fontsize=8, color="#444444")
            ax_opt.legend(loc="lower right", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_opt)
            plt.close(fig_opt)

        with oc_right:
            top_pitch_name = top["Pitch"]
            map_src = df[df["pitch_name"] == top_pitch_name].copy()
            if opt_hand != "All":
                map_src = map_src[map_src["stand"] == opt_hand]
            grp_src = map_src[map_src["count_grp"] == count_group(opt_balls, opt_strikes)]
            if len(grp_src) >= 15:
                map_src = grp_src

            map_src["Outcome"] = np.select(
                [
                    map_src["is_whiff"],
                    map_src["is_called_strike"],
                    map_src["events"].isin(HIT_EVENTS),
                    map_src["events"].isin(BIP_OUT_EVENTS | SF_EVENTS | SH_EVENTS),
                ],
                ["Whiff", "Called Strike", "Hit Allowed", "Out in Play"],
                default="Ball / Foul",
            )

            fig_t, ax_t = plt.subplots(figsize=(6.5, 5.2))
            good_pts = map_src[map_src["Outcome"].isin(["Whiff", "Called Strike", "Out in Play"])]
            if len(good_pts) >= 8:
                try:
                    kde_good = good_pts.sample(3000, random_state=42) if len(good_pts) > 3000 else good_pts
                    sns.kdeplot(
                        data=kde_good, x="plate_x", y="plate_z",
                        fill=True, cmap="Greens", alpha=0.50, levels=6, thresh=0.15, ax=ax_t,
                    )
                except Exception:
                    pass

            palette_map = {
                "Whiff": "#1b5e20",
                "Called Strike": "#1f77b4",
                "Out in Play": "#2ca02c",
                "Ball / Foul": "#bbbbbb",
                "Hit Allowed": "#d62728",
            }
            plot_map = map_src.sample(1200, random_state=42) if len(map_src) > 1200 else map_src
            sns.scatterplot(
                data=plot_map,
                x="plate_x",
                y="plate_z",
                hue="Outcome",
                palette=palette_map,
                s=40 if len(plot_map) > 400 else 52,
                alpha=0.65 if len(plot_map) > 400 else 0.82,
                edgecolor="white",
                linewidth=0.4,
                ax=ax_t,
            )
            sz_bot = map_src["sz_bot"].median() if map_src["sz_bot"].notna().any() else 1.5
            sz_top = map_src["sz_top"].median() if map_src["sz_top"].notna().any() else 3.5
            ax_t.add_patch(
                patches.Rectangle((-0.83, sz_bot), 1.66, sz_top - sz_bot, fill=False, edgecolor="black", linewidth=2)
            )
            ax_t.set_xlim(-2.2, 2.2)
            ax_t.set_ylim(0.5, 4.5)
            ax_t.set_aspect("equal")
            ax_t.set_title(f"#1 Call Location Map: {top_pitch_name} (n={len(map_src):,})\nGreen Heat = Whiffs, Called Strikes & Outs")
            ax_t.set_xlabel("Horizontal Position (ft)  [← RHB Box | LHB Box →]")
            ax_t.set_ylabel("Height from Ground (ft)")
            ax_t.legend(loc="upper right", fontsize=8, framealpha=0.9)
            plt.tight_layout()
            st.pyplot(fig_t)
            plt.close(fig_t)

        st.markdown("**Full Matchup Breakdown (Pitcher/Staff Baseline + Real Statcast Hitter Vulnerability)**")
        opt_table = pd.DataFrame({
            "Pitch": opt_df["Pitch"],
            "Optimal Mix %": opt_df["Optimal Mix %"].map(lambda x: f"{x:.1f}%"),
            "Actual Usage %": opt_df["Actual Usage %"].map(lambda x: f"{x:.1f}%"),
            "Gap": opt_df["Gap (Opt - Act)"].map(lambda x: f"{x:+.1f}%"),
            "Pitcher RV/100": opt_df["Pitcher RV/100"].map(lambda x: f"{x:+.2f}"),
            "Hitter vs Pitch (RV/100)": opt_df["Hitter Raw RV/100"].map(lambda x: f"{x:+.2f}" if pd.notna(x) else "---"),
            "Hitter Pitches": opt_df["Hitter Pitches"],
            "Hitter Whiff%": opt_df["Hitter Whiff%"].apply(fmt_pct_already100),
            "Matchup Edge": opt_df["Matchup Edge"].map(lambda x: f"{x:+.2f}"),
            "CSW%": opt_df["CSW%"].apply(fmt_pct),
            "Best Target": opt_df["Best Target"],
        })
        st.dataframe(opt_table, width="stretch", hide_index=True)

        if statcast_bundle is not None:
            with st.expander("🔍 Explore All 5 Data-Driven MLB Hitter Archetypes (K-Means Clusters)", expanded=False):
                cs_disp = statcast_bundle["cluster_summary"].copy()
                for col_p in ("Chase%", "Whiff%", "Z-Whiff%", "BB%", "Barrel%"):
                    cs_disp[col_p] = cs_disp[col_p].apply(fmt_pct_already100)
                cs_disp["xwOBA"] = cs_disp["xwOBA"].apply(fmt_avg)
                for col_rv in ("vs FB (RV/100)", "vs Brk (RV/100)", "vs Off (RV/100)"):
                    cs_disp[col_rv] = cs_disp[col_rv].map(lambda x: f"{x:+.2f}" if pd.notna(x) else "---")
                st.dataframe(cs_disp, width="stretch", hide_index=True)
                st.caption(
                    "Clustered via K-Means on standardized Baseball Savant Chase%, Whiff%, Zone-Whiff%, BB%, Barrel%, "
                    "and Fastball/Breaking/Offspeed Run Values across all qualified MLB hitters in the selected Data Window."
                )

# =========================================================
# TAB 4: CALL THE PITCH (COACH VS. MODEL TENDENCY QUIZ)
# =========================================================
with tab4:
    st.subheader(f"Coach vs. Model (Tendency Quiz) — {entity_label}")
    st.write("Set up a situation, lock in what pitch you think will be thrown next, then hit **Reveal Model Prediction**.")

    model_bundle = train_pitch_model(model_cache_key, df)

    if model_bundle is None:
        st.warning("Not enough tracked pitches to train the prediction model for this selection. Try a wider Data Window in the sidebar.")
    else:
        metrics = model_bundle["metrics"]
        cats = model_bundle["categories"]
        classes = model_bundle["classes"]

        with st.form("coach_vs_model_form"):
            f1, f2, f3, f4 = st.columns(4)
            m_hand = f1.selectbox("Batter Hand", ["R", "L"], index=1)
            m_balls = f2.selectbox("Balls", [0, 1, 2, 3], index=1)
            m_strikes = f3.selectbox("Strikes", [0, 1, 2], index=2)
            m_outs = f4.selectbox("Outs", [0, 1, 2], index=1)

            f5, f6, f7, f8 = st.columns(4)
            m_runners = f5.selectbox(
                "Base State",
                ["Bases Empty", "1st Only", "RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded"],
                index=2,
            )
            m_tto = f6.selectbox("Times Thru Order", ["1st", "2nd", "3rd+"], index=1)
            m_opp = f7.selectbox("Opponent", sorted(cats["opp_team"]))
            m_pnum = f8.slider("Pitch # in At-Bat", min_value=1, max_value=10, value=4)

            f9, f10, f11 = st.columns(3)
            prev_p_cats = sorted(cats["prev_pitch"])
            def_p = prev_p_cats.index("4-Seam Fastball") if "4-Seam Fastball" in prev_p_cats else 0
            m_prev_p = f9.selectbox("Previous Pitch", prev_p_cats, index=def_p)

            prev_h_cats = sorted(cats["prev_height"])
            def_h = prev_h_cats.index("Up / Elevated") if "Up / Elevated" in prev_h_cats else 0
            m_prev_h = f10.selectbox("Previous Pitch Height", prev_h_cats, index=def_h)

            prev_r_cats = sorted(cats["prev_result"])
            def_r = prev_r_cats.index("Foul") if "Foul" in prev_r_cats else 0
            m_prev_r = f11.selectbox("Previous Pitch Result", prev_r_cats, index=def_r)

            st.divider()
            dad_pick = st.selectbox("Your Call (Optional — lock in before revealing):", ["Just show me the model"] + classes)
            submitted = st.form_submit_button("🎯 Reveal Model Prediction", type="primary", width="stretch")

        if submitted:
            r1 = 1 if m_runners in ("1st Only", "Bases Loaded") else 0
            r2 = 1 if m_runners in ("RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded") else 0
            r3 = 1 if m_runners in ("RISP (2nd & 3rd)", "Bases Loaded") else 0

            row = pd.DataFrame([{
                "stand": m_hand,
                "tto": m_tto,
                "opp_team": m_opp,
                "prev_pitch": m_prev_p,
                "prev_height": m_prev_h,
                "prev_result": m_prev_r,
                "balls": m_balls,
                "strikes": m_strikes,
                "outs_when_up": m_outs,
                "r1": r1,
                "r2": r2,
                "r3": r3,
                "pitch_number": m_pnum,
            }])
            for col in model_bundle["cat_cols"]:
                row[col] = pd.Categorical(row[col], categories=cats[col])

            probs = model_bundle["clf"].predict_proba(row)[0] * 100
            res = pd.Series(probs, index=classes).sort_values(ascending=False)

            top_pitch = res.index[0]
            top_pct = res.iloc[0]

            if dad_pick != "Just show me the model":
                dad_pct = res.get(dad_pick, 0.0)
                if dad_pick == top_pitch:
                    st.success(f"**Exact match!** Both you and the model lean **{top_pitch}** ({top_pct:.1f}%).")
                else:
                    st.info(
                        f"**Interesting split:** You called **{dad_pick}** (model gives it **{dad_pct:.1f}%**), "
                        f"while the model favors **{top_pitch}** (**{top_pct:.1f}%**). Worth noting *why* you'd go the other way!"
                    )

            fig3, ax3 = plt.subplots(figsize=(8.5, 4))
            sns.barplot(x=res.values, y=res.index, ax=ax3, palette="magma", hue=res.index, legend=False)
            ax3.set_title(
                f"Model Prediction — {entity_label} | {m_balls}-{m_strikes} vs {m_hand}HB ({m_runners})\n"
                f"After: {m_prev_p} ({m_prev_h}, {m_prev_r}) | {m_tto} TTO"
            )
            ax3.set_xlabel("Predicted Probability (%)")
            ax3.set_ylabel("")
            ax3.set_xlim(0, 108)
            for i, v in enumerate(res.values):
                ax3.text(v + 1.5, i, f"{v:.1f}%", va="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with st.expander("📈 Model Accuracy & Backtest Stats (Chronological 80/20 Split)"):
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Test Sample", f"{metrics['test_n']:,} pitches")
            b2.metric("Naive Baseline (#1 Pitch)", f"{metrics['naive_acc']:.1f}%")
            b3.metric("Model Top-1 Accuracy", f"{metrics['top1']:.1f}%", f"{metrics['top1'] - metrics['naive_acc']:+.1f}%")
            b4.metric("Model Top-2 Accuracy", f"{metrics['top2']:.1f}%")
            st.caption(f"Multi-class Log-Loss: {metrics['log_loss']:.3f} (lower means sharper probabilities).")

# =========================================================
# TAB 5: TEAM PITCHING STAFF LEADERBOARD & COMPARISON
# =========================================================
with tab5:
    if scope_mode != "Team Pitching Staff":
        st.info(
            "Switch **Analyze** in the left sidebar to **Team Pitching Staff** to load any MLB club's entire "
            "pitching roster, filter by Starters/Relievers or RHP/LHP, and sort every arm side-by-side here."
        )
    else:
        st.subheader(f"{entity_label} — Pitching Staff Leaderboard ({season_label})")
        st.caption("Compare and sort every pitcher on the staff across pitch mix, whiff rate, batting average, exit data, and Runs Saved / 100.")

        sf1, sf2, sf3, sf4 = st.columns([1.2, 1.4, 1.4, 1.2])
        lb_hand = sf1.selectbox("vs Batter Hand", ["All", "R", "L"], key="lb_hand")
        lb_count = sf2.selectbox(
            "Count Leverage",
            ["All Counts", "First Pitch (0-0)", "Pitcher Ahead", "Even", "Hitter Ahead", "Two Strikes", "Full (3-2)"],
            key="lb_count",
        )
        lb_sort = sf3.selectbox(
            "Sort Staff By",
            [
                "Pitches (High → Low)",
                "Runs Saved / 100 (Best → Worst)",
                "Whiff% (High → Low)",
                "CSW% (High → Low)",
                "BA Allowed (Low → High)",
                "K% (High → Low)",
                "Avg Exit Velo (Low → High)",
                "Hard-Hit% (Low → High)",
            ],
            key="lb_sort",
        )
        min_p_lb = sf4.slider("Min Pitches", min_value=10, max_value=500, value=100, step=10, key="lb_min_p")

        lb_df = df.copy()
        if lb_hand != "All":
            lb_df = lb_df[lb_df["stand"] == lb_hand]
        if lb_count != "All Counts":
            lb_df = lb_df[lb_df["count_grp"] == lb_count]

        staff_rows = []
        for (pid, pname), grp in lb_df.groupby(["pitcher", "pitcher_name"]):
            if len(grp) < min_p_lb:
                continue
            pa_st = summarize_pa_group(grp[grp["is_pa_end"]])
            bip_st = summarize_bip_data(grp)
            sw = int(grp["is_swing"].sum())
            wh = int(grp["is_whiff"].sum())
            whiff_r = (wh / sw) if sw > 0 else np.nan
            csw_r = float(grp["is_csw"].mean())
            rv100 = float(grp["pitcher_rv"].mean() * 100) if grp["pitcher_rv"].notna().any() else np.nan
            vc_p = grp["pitch_name"].value_counts()
            top_p = f"{vc_p.index[0]} ({vc_p.iloc[0] / len(grp) * 100:.0f}%)"
            role_mode = grp["staff_role"].mode().iloc[0] if not grp["staff_role"].mode().empty else "RP"
            hand_mode = grp["p_throws"].mode().iloc[0] if not grp["p_throws"].mode().empty else "R"

            staff_rows.append({
                "Pitcher": pname,
                "Role": "SP" if role_mode == "Starter (SP)" else "RP",
                "Throws": hand_mode,
                "Pitches": len(grp),
                "PA": pa_st["PA"],
                "BA": pa_st["BA"],
                "OBP": pa_st["OBP"],
                "K%": pa_st["K%"],
                "BB%": pa_st["BB%"],
                "Whiff%": whiff_r,
                "CSW%": csw_r,
                "Avg EV": bip_st["Avg_EV"],
                "Hard-Hit%": bip_st["HardHit%"],
                "Barrel%": bip_st["Barrel%"],
                "Runs Saved/100": rv100,
                "Primary Pitch": top_p,
            })

        if not staff_rows:
            st.info(f"No pitchers met the minimum of {min_p_lb} pitches under these filters. Lower the Min Pitches slider above.")
        else:
            lb_raw = pd.DataFrame(staff_rows)

            sort_spec = {
                "Pitches (High → Low)": ("Pitches", False),
                "Runs Saved / 100 (Best → Worst)": ("Runs Saved/100", False),
                "Whiff% (High → Low)": ("Whiff%", False),
                "CSW% (High → Low)": ("CSW%", False),
                "BA Allowed (Low → High)": ("BA", True),
                "K% (High → Low)": ("K%", False),
                "Avg Exit Velo (Low → High)": ("Avg EV", True),
                "Hard-Hit% (Low → High)": ("Hard-Hit%", True),
            }
            s_col, s_asc = sort_spec[lb_sort]
            lb_raw = lb_raw.sort_values(s_col, ascending=s_asc, na_position="last").reset_index(drop=True)

            # Display clean numeric-friendly table (clickable headers remain sortable in Streamlit!)
            lb_display = pd.DataFrame({
                "Pitcher": lb_raw["Pitcher"],
                "Role": lb_raw["Role"],
                "Throws": lb_raw["Throws"],
                "Pitches": lb_raw["Pitches"],
                "PA": lb_raw["PA"],
                "BA": lb_raw["BA"].round(3),
                "OBP": lb_raw["OBP"].round(3),
                "K%": (lb_raw["K%"] * 100).round(1),
                "BB%": (lb_raw["BB%"] * 100).round(1),
                "Whiff%": (lb_raw["Whiff%"] * 100).round(1),
                "CSW%": (lb_raw["CSW%"] * 100).round(1),
                "Avg EV (mph)": lb_raw["Avg EV"].round(1),
                "Hard-Hit%": (lb_raw["Hard-Hit%"] * 100).round(1),
                "Barrel%": (lb_raw["Barrel%"] * 100).round(1),
                "Runs Saved/100": lb_raw["Runs Saved/100"].round(2),
                "Primary Pitch": lb_raw["Primary Pitch"],
            })

            st.dataframe(lb_display, width="stretch", hide_index=True, height=520)

            # Visual bar chart of Top 12 arms by the selected sort metric
            chart_df = lb_raw.dropna(subset=[s_col]).head(12).copy()
            if not chart_df.empty:
                fig_lb, ax_lb = plt.subplots(figsize=(10.5, max(3.6, len(chart_df) * 0.42)))
                vals = chart_df[s_col].values
                is_pct = s_col in ("Whiff%", "CSW%", "K%", "BB%", "Hard-Hit%", "Barrel%")
                plot_vals = vals * 100.0 if is_pct else vals
                bar_colors = ["#1f77b4" if r == "SP" else "#2ca02c" for r in chart_df["Role"]]
                ax_lb.barh(chart_df["Pitcher"], plot_vals, color=bar_colors)
                ax_lb.invert_yaxis()
                ax_lb.set_title(f"Top {len(chart_df)} Pitchers — {lb_sort}  (Blue = SP | Green = RP)")
                ax_lb.set_xlabel(f"{s_col} (%)" if is_pct else s_col)
                for i, v in enumerate(plot_vals):
                    if s_col == "BA":
                        lbl = fmt_avg(v)
                    elif is_pct:
                        lbl = f"{v:.1f}%"
                    elif s_col == "Runs Saved/100":
                        lbl = f"{v:+.2f}"
                    elif s_col == "Pitches":
                        lbl = f"{int(v):,}"
                    else:
                        lbl = f"{v:.1f}"
                    offset = max(abs(plot_vals).max() * 0.015, 0.01)
                    ax_lb.text(v + (offset if v >= 0 else -offset), i, lbl, va="center", ha="left" if v >= 0 else "right", fontsize=8.5, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig_lb)
                plt.close(fig_lb)
