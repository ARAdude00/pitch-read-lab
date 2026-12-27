import io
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

SEASON_RANGES = {
    "2026 Season": ("2026-03-25", "2026-10-01", [2026]),
    "2025–2026 (2 Seasons)": ("2025-03-25", "2026-10-01", [2025, 2026]),
    "2024–2026 (3 Seasons)": ("2024-03-25", "2026-10-01", [2024, 2025, 2026]),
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


def fetch_savant_csv(url: str) -> pd.DataFrame:
    try:
        resp = requests.get(url, headers=SAV
