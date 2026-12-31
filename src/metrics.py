import numpy as np
import pandas as pd

from src.constants import (
    ALL_COUNTS,
    BB_EVENTS,
    BIP_OUT_EVENTS,
    CANONICAL_PITCH_COLS,
    CI_EVENTS,
    HBP_EVENTS,
    HIT_EVENTS,
    K_EVENTS,
    PITCH_COL_TO_NAME,
    PITCH_SHORT_CODES,
    SF_EVENTS,
    SH_EVENTS,
    apply_base_filter,
    count_group,
    filter_df_by_role_and_hand,
    pitch_family,
    pitch_name_to_col,
)


def _safe_sum(df: pd.DataFrame, col: str, as_float: bool = False):
    if col not in df.columns:
        return 0.0 if as_float else 0
    val = df[col].sum()
    return float(val) if as_float else int(val)


def summarize_pa_group(pa_df: pd.DataFrame) -> dict:
    if not pa_df.empty and "is_pa_end" in pa_df.columns and not bool(pa_df["is_pa_end"].all()):
        pa_df = pa_df[pa_df["is_pa_end"]]
    pa = len(pa_df)
    if pa == 0:
        return {
            "PA": 0, "AB": 0, "Hits": 0, "Outs": 0, "K": 0, "BIP_Outs": 0,
            "BB": 0, "HBP": 0, "HR": 0, "TB": 0, "SF": 0,
            "BA": np.nan, "OBP": np.nan, "SLG": np.nan, "wOBA": np.nan, "xwOBA": np.nan,
            "K%": np.nan, "BB%": np.nan, "BB_HBP%": np.nan, "Top Put-Away Pitch": "---",
        }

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
    bb_hbp_rate = (bb + hbp) / pa if pa > 0 else np.nan

    woba = np.nan
    xwoba = np.nan
    if "woba_denom" in pa_df.columns:
        wd_mask = pd.to_numeric(pa_df["woba_denom"], errors="coerce") == 1
        if "woba_value" in pa_df.columns:
            w_rows = pd.to_numeric(pa_df.loc[wd_mask, "woba_value"], errors="coerce").dropna()
            if len(w_rows) > 0:
                woba = float(w_rows.mean())
        if "xwoba_val" in pa_df.columns:
            xw_rows = pd.to_numeric(pa_df.loc[wd_mask, "xwoba_val"], errors="coerce").dropna()
            if len(xw_rows) > 0:
                xwoba = float(xw_rows.mean())
        elif "woba_value" in pa_df.columns:
            is_bip_s = pa_df["description"].astype(str) == "hit_into_play"
            w_v = pd.to_numeric(pa_df["woba_value"], errors="coerce")
            xw_con = (
                pd.to_numeric(pa_df["estimated_woba_using_speedangle"], errors="coerce")
                if "estimated_woba_using_speedangle" in pa_df.columns
                else pd.Series(np.nan, index=pa_df.index)
            )
            xw_s = pd.Series(
                np.where(is_bip_s & xw_con.notna(), xw_con, w_v),
                index=pa_df.index,
            )
            xw_rows = xw_s.loc[wd_mask].dropna()
            if len(xw_rows) > 0:
                xwoba = float(xw_rows.mean())

    top_pitch = "---"
    out_rows = pa_df[ev.isin(K_EVENTS | BIP_OUT_EVENTS | SF_EVENTS | SH_EVENTS)]
    if not out_rows.empty:
        vc = out_rows["pitch_name"].value_counts()
        top_pitch = f"{vc.index[0]} ({vc.iloc[0]:,} outs)"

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
        "TB": tb,
        "SF": sf,
        "BA": ba,
        "OBP": obp,
        "SLG": slg,
        "wOBA": woba,
        "xwOBA": xwoba,
        "K%": k_rate,
        "BB%": bb_rate,
        "BB_HBP%": bb_hbp_rate,
        "Top Put-Away Pitch": top_pitch,
    }


def summarize_bip_data(sub_df: pd.DataFrame) -> dict:
    total_p = len(sub_df)
    if total_p == 0:
        return {
            "BIP": 0, "Tracked_BIP": 0, "In-Play%": np.nan,
            "HardHit_N": 0, "Has_HardHit": True,
            "Avg_EV": np.nan, "Max_EV": np.nan,
            "Avg_LA": np.nan, "HardHit%": np.nan, "Barrel%": np.nan,
            "BIP_xBA": np.nan, "xBA": np.nan, "xwOBAcon": np.nan,
            "GB%": np.nan, "LD%": np.nan, "FB%": np.nan,
        }
    bip = sub_df[sub_df["description"] == "hit_into_play"]
    bip_n = len(bip)
    in_play_pct = bip_n / total_p if total_p > 0 else np.nan
    if bip_n == 0:
        return {
            "BIP": 0, "Tracked_BIP": 0, "In-Play%": in_play_pct,
            "HardHit_N": 0, "Has_HardHit": True,
            "Avg_EV": np.nan, "Max_EV": np.nan,
            "Avg_LA": np.nan, "HardHit%": np.nan, "Barrel%": np.nan,
            "BIP_xBA": np.nan, "xBA": np.nan, "xwOBAcon": np.nan,
            "GB%": np.nan, "LD%": np.nan, "FB%": np.nan,
        }

    ev_series = pd.to_numeric(bip["launch_speed"], errors="coerce").dropna()
    la_series = pd.to_numeric(bip["launch_angle"], errors="coerce").dropna()
    xba_series = pd.to_numeric(bip["estimated_ba_using_speedangle"], errors="coerce").dropna()
    xwobacon_series = (
        pd.to_numeric(bip["estimated_woba_using_speedangle"], errors="coerce").dropna()
        if "estimated_woba_using_speedangle" in bip.columns
        else pd.Series(dtype=float)
    )
    barrel_series = pd.to_numeric(bip["launch_speed_angle"], errors="coerce").dropna()
    bb_series = bip["bb_type"].dropna()
    xba_val = float(xba_series.mean()) if len(xba_series) > 0 else np.nan
    hard_hit_n = int((ev_series >= 95.0).sum())

    return {
        "BIP": bip_n,
        "Tracked_BIP": len(ev_series),
        "In-Play%": in_play_pct,
        "HardHit_N": hard_hit_n,
        "Has_HardHit": True,
        "Avg_EV": float(ev_series.mean()) if len(ev_series) > 0 else np.nan,
        "Max_EV": float(ev_series.max()) if len(ev_series) > 0 else np.nan,
        "Avg_LA": float(la_series.mean()) if len(la_series) > 0 else np.nan,
        "HardHit%": float((ev_series >= 95.0).mean()) if len(ev_series) > 0 else np.nan,
        "Barrel%": float((barrel_series == 6).mean()) if len(barrel_series) > 0 else np.nan,
        "BIP_xBA": xba_val,
        "xBA": xba_val,
        "xwOBAcon": float(xwobacon_series.mean()) if len(xwobacon_series) > 0 else np.nan,
        "GB%": float((bb_series == "ground_ball").mean()) if len(bb_series) > 0 else np.nan,
        "LD%": float((bb_series == "line_drive").mean()) if len(bb_series) > 0 else np.nan,
        "FB%": float((bb_series.isin(["fly_ball", "popup"])).mean()) if len(bb_series) > 0 else np.nan,
    }


def summarize_pitch_group(sub_df: pd.DataFrame) -> dict:
    """Unified pitch-slice summarizer returning traditional PA stats, full funnel, expected damage, and xRV/100."""
    pitches = len(sub_df)
    pa_st = summarize_pa_group(sub_df[sub_df["is_pa_end"]] if ("is_pa_end" in sub_df.columns and pitches > 0) else sub_df)
    bip_st = summarize_bip_data(sub_df)
    if pitches == 0:
        return {
            "Pitches": 0, "Takes": 0, "CalledStrikes": 0, "BallsThrown": 0,
            "Swings": 0, "Whiffs": 0, "Fouls": 0, "CSW": 0, "InZone": 0,
            "Strike_N": 0, "WeakContact_N": 0,
            "Take%": np.nan, "CS%": np.nan, "Called Strike%": np.nan,
            "Ball%": np.nan, "Strike%": np.nan, "Swing%": np.nan,
            "Whiff%": np.nan, "Whiff/Swing%": np.nan, "Whiff% (All)": np.nan, "Foul%": np.nan,
            "CSW%": np.nan, "Zone%": np.nan,
            "RV100": np.nan, "RV/100": np.nan, "xRV100": np.nan, "xRV/100": np.nan,
            **pa_st,
            **bip_st,
        }

    swings = int(sub_df["is_swing"].sum())
    whiffs = int(sub_df["is_whiff"].sum())
    called_strikes = int(sub_df["is_called_strike"].sum())
    takes = int(sub_df["is_take"].sum()) if "is_take" in sub_df.columns else int((~sub_df["is_swing"]).sum())
    balls_thrown = (
        int(sub_df["is_ball"].sum())
        if "is_ball" in sub_df.columns
        else int(((~sub_df["is_swing"]) & (~sub_df["is_called_strike"])).sum())
    )
    fouls = (
        int(sub_df["is_foul"].sum())
        if "is_foul" in sub_df.columns
        else int(sub_df["description"].isin({"foul", "foul_bunt"}).sum())
    )
    csw = int(sub_df["is_csw"].sum()) if "is_csw" in sub_df.columns else (whiffs + called_strikes)
    in_zone_n = int(sub_df["in_zone"].sum()) if "in_zone" in sub_df.columns else 0
    strike_n = called_strikes + whiffs + fouls + bip_st["BIP"]
    weak_contact_n = max(0, bip_st["BIP"] - bip_st["HardHit_N"])

    rv_s = pd.to_numeric(sub_df["pitcher_rv"], errors="coerce").dropna() if "pitcher_rv" in sub_df.columns else pd.Series(dtype=float)
    xrv_s = (
        pd.to_numeric(sub_df["pitcher_xrv"], errors="coerce").dropna()
        if "pitcher_xrv" in sub_df.columns
        else rv_s
    )
    rv100 = float(rv_s.mean() * 100.0) if len(rv_s) > 0 else np.nan
    xrv100 = float(xrv_s.mean() * 100.0) if len(xrv_s) > 0 else np.nan
    whiff_rate = (whiffs / swings) if swings > 0 else np.nan
    cs_pct = called_strikes / pitches

    return {
        **pa_st,
        **bip_st,
        "Pitches": pitches,
        "Takes": takes,
        "CalledStrikes": called_strikes,
        "BallsThrown": balls_thrown,
        "Swings": swings,
        "Whiffs": whiffs,
        "Fouls": fouls,
        "CSW": csw,
        "InZone": in_zone_n,
        "Strike_N": strike_n,
        "WeakContact_N": weak_contact_n,
        "Take%": takes / pitches,
        "CS%": cs_pct,
        "Called Strike%": cs_pct,
        "Ball%": balls_thrown / pitches,
        "Strike%": strike_n / pitches,
        "Swing%": swings / pitches,
        "Whiff%": whiff_rate,
        "Whiff/Swing%": whiff_rate,
        "Whiff% (All)": whiffs / pitches,
        "Foul%": fouls / pitches,
        "CSW%": csw / pitches,
        "Zone%": in_zone_n / pitches,
        "RV100": rv100,
        "RV/100": rv100,
        "xRV100": xrv100,
        "xRV/100": xrv100,
    }


def _derive_row_strike_pct(row: pd.Series | dict) -> float:
    """Resolve Strike% (CS% + Swing% == 1 - Ball%) from counts or rates cleanly."""
    def _num(key: str) -> float:
        val = row.get(key)
        if val is None or pd.isna(val):
            return float("nan")
        try:
            return float(val)
        except (TypeError, ValueError):
            return float("nan")

    pitches = _num("Pitches")
    cs = _num("CalledStrikes")
    sw = _num("Swings")
    if not np.isnan(pitches) and pitches > 0 and not np.isnan(cs) and not np.isnan(sw):
        return (cs + sw) / pitches

    cs_pct = _num("CS%")
    if np.isnan(cs_pct):
        cs_pct = _num("Called Strike%")
    sw_pct = _num("Swing%")
    if not np.isnan(cs_pct) and not np.isnan(sw_pct):
        return cs_pct + sw_pct

    st_pct = _num("Strike%")
    if not np.isnan(st_pct):
        return st_pct

    ball_pct = _num("Ball%")
    if not np.isnan(ball_pct):
        return 1.0 - ball_pct

    strike_n = _num("Strike_N")
    if not np.isnan(pitches) and pitches > 0 and not np.isnan(strike_n):
        return strike_n / pitches
    return float("nan")


def _weighted_avg(df: pd.DataFrame, val_col: str, weight_col: str) -> float:
    if val_col not in df.columns or weight_col not in df.columns:
        return float("nan")
    vals = pd.to_numeric(df[val_col], errors="coerce")
    wts = pd.to_numeric(df[weight_col], errors="coerce").fillna(0.0)
    mask = vals.notna() & (wts > 0)
    if not bool(mask.any()):
        return float("nan")
    return float((vals.loc[mask] * wts.loc[mask]).sum() / wts.loc[mask].sum())


def compute_count_strike_baseline_and_deltas(
    by_pitch_df: pd.DataFrame,
    overall_stats: dict | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Compute an internal All Pitches (Baseline) summary and attach Strike% vs. Count Avg deltas per pitch."""
    empty_base = {
        "Pitch Type": "⚾ All Pitches (Baseline)",
        "Pitches": 0,
        "Usage%": 100.0,
        "Strike%": np.nan,
        "Count_Baseline_Strike%": np.nan,
        "Strike%_vs_Count_Avg": 0.0,
        "Strike%_vs_Count_Avg_pp": 0.0,
    }
    if by_pitch_df is None or by_pitch_df.empty:
        if overall_stats and int(overall_stats.get("Pitches", 0) or 0) > 0:
            base = dict(overall_stats)
            b_strike = _derive_row_strike_pct(base)
            base["Pitch Type"] = "⚾ All Pitches (Baseline)"
            base["Usage%"] = 100.0
            base["Strike%"] = b_strike
            base["Count_Baseline_Strike%"] = b_strike
            base["Strike%_vs_Count_Avg"] = 0.0
            base["Strike%_vs_Count_Avg_pp"] = 0.0
            return base, pd.DataFrame()
        return empty_base, pd.DataFrame()

    if overall_stats and int(overall_stats.get("Pitches", 0) or 0) > 0:
        baseline = dict(overall_stats)
    else:
        count_cols = [
            "Pitches", "Takes", "CalledStrikes", "BallsThrown", "Swings", "Whiffs",
            "Fouls", "BIP", "CSW", "InZone", "Strike_N", "HardHit_N", "WeakContact_N",
            "PA", "AB", "Hits", "TB", "Outs", "K", "BIP_Outs", "BB", "HBP", "HR", "SF",
        ]
        baseline = {}
        for col in count_cols:
            if col in by_pitch_df.columns and by_pitch_df[col].notna().any():
                baseline[col] = int(round(float(pd.to_numeric(by_pitch_df[col], errors="coerce").fillna(0).sum())))

        pitches = float(baseline.get("Pitches", 0) or 0)
        ab = float(baseline.get("AB", 0) or 0)
        pa = float(baseline.get("PA", 0) or 0)
        sw = float(baseline.get("Swings", 0) or 0)
        bip = float(baseline.get("BIP", 0) or 0)

        baseline["Has_HardHit"] = (
            bool(by_pitch_df["Has_HardHit"].fillna(False).all())
            if "Has_HardHit" in by_pitch_df.columns
            else ("HardHit_N" in by_pitch_df.columns and bool(by_pitch_df["HardHit_N"].notna().all()))
        )

        # Rates from summed counts where present, else weighted average across pitch rows
        if pitches > 0:
            if "CalledStrikes" in baseline:
                cs_pct = baseline["CalledStrikes"] / pitches
            else:
                cs_pct = _weighted_avg(by_pitch_df, "CS%", "Pitches")
                if np.isnan(cs_pct):
                    cs_pct = _weighted_avg(by_pitch_df, "Called Strike%", "Pitches")
            sw_pct = (sw / pitches) if "Swings" in baseline else _weighted_avg(by_pitch_df, "Swing%", "Pitches")
            ball_pct = (
                (baseline["BallsThrown"] / pitches)
                if "BallsThrown" in baseline
                else _weighted_avg(by_pitch_df, "Ball%", "Pitches")
            )
            foul_pct = (
                (baseline["Fouls"] / pitches)
                if "Fouls" in baseline
                else _weighted_avg(by_pitch_df, "Foul%", "Pitches")
            )
            wh_all = (
                (baseline["Whiffs"] / pitches)
                if "Whiffs" in baseline
                else _weighted_avg(by_pitch_df, "Whiff% (All)", "Pitches")
            )
            ip_pct = (
                (bip / pitches)
                if "BIP" in baseline
                else _weighted_avg(by_pitch_df, "In-Play%", "Pitches")
            )
            csw_pct = (
                (baseline["CSW"] / pitches)
                if "CSW" in baseline
                else _weighted_avg(by_pitch_df, "CSW%", "Pitches")
            )
            zone_pct = (
                (baseline["InZone"] / pitches)
                if "InZone" in baseline
                else _weighted_avg(by_pitch_df, "Zone%", "Pitches")
            )
            take_pct = (
                (baseline["Takes"] / pitches)
                if "Takes" in baseline
                else _weighted_avg(by_pitch_df, "Take%", "Pitches")
            )
        else:
            cs_pct = sw_pct = ball_pct = foul_pct = wh_all = ip_pct = csw_pct = zone_pct = take_pct = np.nan

        if "Swings" in baseline and "Whiffs" in baseline and sw > 0:
            wh_rate = baseline["Whiffs"] / sw
        elif "Swings" in by_pitch_df.columns:
            wh_rate = _weighted_avg(by_pitch_df, "Whiff/Swing%", "Swings")
            if np.isnan(wh_rate):
                wh_rate = _weighted_avg(by_pitch_df, "Whiff%", "Swings")
        else:
            wh_rate = _weighted_avg(by_pitch_df, "Whiff/Swing%", "Pitches")

        baseline.update({
            "Take%": take_pct,
            "CS%": cs_pct,
            "Called Strike%": cs_pct,
            "Ball%": ball_pct,
            "Swing%": sw_pct,
            "Whiff%": wh_rate,
            "Whiff/Swing%": wh_rate,
            "Whiff% (All)": wh_all,
            "Foul%": foul_pct,
            "In-Play%": ip_pct,
            "CSW%": csw_pct,
            "Zone%": zone_pct,
            "BA": (baseline["Hits"] / ab) if ("Hits" in baseline and ab > 0) else _weighted_avg(by_pitch_df, "BA", "AB" if "AB" in by_pitch_df.columns else "Pitches"),
            "OBP": (
                (baseline["Hits"] + baseline.get("BB", 0) + baseline.get("HBP", 0))
                / (ab + baseline.get("BB", 0) + baseline.get("HBP", 0) + baseline.get("SF", 0))
                if ("Hits" in baseline and (ab + baseline.get("BB", 0) + baseline.get("HBP", 0) + baseline.get("SF", 0)) > 0)
                else _weighted_avg(by_pitch_df, "OBP", "PA" if "PA" in by_pitch_df.columns else "Pitches")
            ),
            "SLG": (
                baseline["TB"] / ab
                if ("TB" in baseline and ab > 0)
                else _weighted_avg(by_pitch_df, "SLG", "AB" if "AB" in by_pitch_df.columns else "Pitches")
            ),
            "K%": (baseline["K"] / pa) if ("K" in baseline and pa > 0) else _weighted_avg(by_pitch_df, "K%", "PA" if "PA" in by_pitch_df.columns else "Pitches"),
            "BB%": (baseline["BB"] / pa) if ("BB" in baseline and pa > 0) else _weighted_avg(by_pitch_df, "BB%", "PA" if "PA" in by_pitch_df.columns else "Pitches"),
            "xwOBA": _weighted_avg(by_pitch_df, "xwOBA", "PA" if "PA" in by_pitch_df.columns else "Pitches"),
            "wOBA": _weighted_avg(by_pitch_df, "wOBA", "PA" if "PA" in by_pitch_df.columns else "Pitches"),
            "xwOBAcon": _weighted_avg(by_pitch_df, "xwOBAcon", "BIP" if "BIP" in by_pitch_df.columns else "Pitches"),
            "BIP_xBA": _weighted_avg(by_pitch_df, "BIP_xBA", "BIP" if "BIP" in by_pitch_df.columns else "Pitches"),
            "xBA": _weighted_avg(by_pitch_df, "xBA", "BIP" if "BIP" in by_pitch_df.columns else "Pitches"),
            "Avg_EV": _weighted_avg(by_pitch_df, "Avg_EV", "Tracked_BIP" if "Tracked_BIP" in by_pitch_df.columns else ("BIP" if "BIP" in by_pitch_df.columns else "Pitches")),
            "HardHit%": _weighted_avg(by_pitch_df, "HardHit%", "Tracked_BIP" if "Tracked_BIP" in by_pitch_df.columns else ("BIP" if "BIP" in by_pitch_df.columns else "Pitches")),
            "Barrel%": _weighted_avg(by_pitch_df, "Barrel%", "BIP" if "BIP" in by_pitch_df.columns else "Pitches"),
            "GB%": _weighted_avg(by_pitch_df, "GB%", "BIP" if "BIP" in by_pitch_df.columns else "Pitches"),
            "LD%": _weighted_avg(by_pitch_df, "LD%", "BIP" if "BIP" in by_pitch_df.columns else "Pitches"),
            "FB%": _weighted_avg(by_pitch_df, "FB%", "BIP" if "BIP" in by_pitch_df.columns else "Pitches"),
            "RV/100": _weighted_avg(by_pitch_df, "RV/100", "Pitches"),
            "RV100": _weighted_avg(by_pitch_df, "RV/100", "Pitches"),
            "xRV/100": _weighted_avg(by_pitch_df, "xRV/100", "Pitches"),
            "xRV100": _weighted_avg(by_pitch_df, "xRV/100", "Pitches"),
        })

    # Ensure Strike% strictly honors CS% + Swing% (1 - Ball%)
    b_strike = _derive_row_strike_pct(baseline)
    baseline["Pitch Type"] = "⚾ All Pitches (Baseline)"
    baseline["Usage%"] = 100.0
    baseline["Strike%"] = b_strike
    baseline["Count_Baseline_Strike%"] = b_strike
    baseline["Strike%_vs_Count_Avg"] = 0.0
    baseline["Strike%_vs_Count_Avg_pp"] = 0.0

    work = by_pitch_df.copy()
    row_strikes = [_derive_row_strike_pct(r) for _, r in work.iterrows()]
    if "Strike%" not in work.columns:
        work["Strike%"] = row_strikes
    else:
        existing_s = pd.to_numeric(work["Strike%"], errors="coerce")
        work["Strike%"] = [
            float(ev) if pd.notna(ev) else rs for ev, rs in zip(existing_s, row_strikes)
        ]

    deltas = [
        (float(rs) - float(b_strike)) if (not np.isnan(rs) and not np.isnan(b_strike)) else np.nan
        for rs in row_strikes
    ]
    work["Count_Baseline_Strike%"] = b_strike
    work["Strike%_vs_Count_Avg"] = deltas
    work["Strike%_vs_Count_Avg_pp"] = [d * 100.0 if not np.isnan(d) else np.nan for d in deltas]
    return baseline, work



def filter_league_df(
    league_df: pd.DataFrame,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    batter_hand: str = "All",
    runners: str = "Any",
    balls: str | int | None = "Any",
    strikes: str | int | None = "Any",
    count_str: str | None = None,
    count_grp: str | None = None,
    pitch_name: str = "All",
    prev_pitch: str = "Any",
    prev_height: str = "Any",
    prev_result: str = "Any",
) -> pd.DataFrame:
    """Slice any pre-aggregated league Parquet table by active UI filters."""
    if league_df.empty:
        return league_df

    sub = filter_df_by_role_and_hand(league_df, staff_role_filter, staff_hand_filter)
    if batter_hand not in ("All", "Any", None) and "stand" in sub.columns:
        sub = sub[sub["stand"] == batter_hand]
    sub = apply_base_filter(sub, runners)

    if count_str and count_str != "All" and "count_str" in sub.columns:
        sub = sub[sub["count_str"] == count_str]
    elif "count_str" in sub.columns:
        b_any = balls in ("Any", "All", None, "")
        s_any = strikes in ("Any", "All", None, "")
        if not b_any and not s_any:
            sub = sub[sub["count_str"] == f"{int(balls)}-{int(strikes)}"]
        elif not b_any:
            sub = sub[sub["count_str"].str.startswith(f"{int(balls)}-")]
        elif not s_any:
            sub = sub[sub["count_str"].str.endswith(f"-{int(strikes)}")]

    if count_grp and count_grp not in ("All Counts", "All", "Any") and "count_grp" in sub.columns:
        sub = sub[sub["count_grp"] == count_grp]

    if pitch_name not in ("All", "Any", None) and "pitch_name" in sub.columns:
        sub = sub[sub["pitch_name"] == pitch_name]

    if prev_pitch not in ("Any", "All", None) and "prev_pitch" in sub.columns:
        sub = sub[sub["prev_pitch"] == prev_pitch]
    if prev_height not in ("Any", "All", None) and "prev_height" in sub.columns:
        sub = sub[sub["prev_height"] == prev_height]
    if prev_result not in ("Any", "All", None) and "prev_result" in sub.columns:
        sub = sub[sub["prev_result"] == prev_result]

    return sub


def reaggregate_count_outcomes(co_df: pd.DataFrame) -> dict:
    """Re-aggregate additive league_count_outcomes rows with exact math."""
    if co_df.empty:
        return {
            "Pitches": 0, "PA": 0, "AB": 0, "Hits": 0, "TB": 0, "Outs": 0, "K": 0,
            "BIP_Outs": 0, "BB": 0, "HBP": 0, "HR": 0, "SF": 0,
            "Takes": 0, "CalledStrikes": 0, "BallsThrown": 0, "Swings": 0, "Whiffs": 0,
            "Fouls": 0, "BIP": 0, "CSW": 0, "InZone": 0,
            "HardHit_N": 0, "Has_HardHit": False, "WeakContact_N": 0, "Strike_N": 0,
            "Take%": np.nan, "CS%": np.nan, "Called Strike%": np.nan,
            "Ball%": np.nan, "Strike%": np.nan, "Swing%": np.nan,
            "Whiff%": np.nan, "Whiff/Swing%": np.nan, "Whiff% (All)": np.nan,
            "Foul%": np.nan, "In-Play%": np.nan,
            "CSW%": np.nan, "Zone%": np.nan,
            "BA": np.nan, "OBP": np.nan, "SLG": np.nan, "K%": np.nan, "BB%": np.nan,
            "BB_HBP%": np.nan, "xBA": np.nan, "BIP_xBA": np.nan,
            "wOBA": np.nan, "xwOBA": np.nan, "xwOBAcon": np.nan,
            "RV100": np.nan, "RV/100": np.nan, "xRV100": np.nan, "xRV/100": np.nan,
            "Avg_EV": np.nan, "Max_EV": np.nan, "Avg_LA": np.nan,
            "HardHit%": np.nan, "Barrel%": np.nan, "GB%": np.nan, "LD%": np.nan, "FB%": np.nan,
            "Top Put-Away Pitch": "---",
        }

    pitches = _safe_sum(co_df, "pitches")
    pa = _safe_sum(co_df, "pa")
    ab = _safe_sum(co_df, "ab")
    hits = _safe_sum(co_df, "hits")
    tb = _safe_sum(co_df, "tb")
    outs = _safe_sum(co_df, "outs")
    ks = _safe_sum(co_df, "k")
    bb = _safe_sum(co_df, "bb")
    hbp = _safe_sum(co_df, "hbp")
    hr = _safe_sum(co_df, "hr")
    sf = _safe_sum(co_df, "sf")
    swings = _safe_sum(co_df, "swings")
    whiffs = _safe_sum(co_df, "whiffs")
    csw = _safe_sum(co_df, "csw")
    in_zone_n = _safe_sum(co_df, "in_zone_n")
    takes = _safe_sum(co_df, "takes") if "takes" in co_df.columns else max(0, pitches - swings)
    called_strikes = _safe_sum(co_df, "called_strikes") if "called_strikes" in co_df.columns else max(0, csw - whiffs)
    if "balls_thrown" in co_df.columns:
        balls_thrown = _safe_sum(co_df, "balls_thrown")
    elif "balls_n" in co_df.columns:
        balls_thrown = _safe_sum(co_df, "balls_n")
    else:
        balls_thrown = max(0, takes - called_strikes)
    has_fouls = "fouls" in co_df.columns
    bip = _safe_sum(co_df, "bip")
    fouls = _safe_sum(co_df, "fouls") if has_fouls else max(0, swings - whiffs - bip)
    has_hard_hit = "hard_hit_n" in co_df.columns
    hard_hit_n = _safe_sum(co_df, "hard_hit_n") if has_hard_hit else None
    weak_contact_n = max(0, bip - hard_hit_n) if has_hard_hit else bip
    strike_n = called_strikes + whiffs + fouls + bip
    ev_n = _safe_sum(co_df, "ev_n") if "ev_n" in co_df.columns else 0
    ev_sum = _safe_sum(co_df, "ev_sum", as_float=True) if "ev_sum" in co_df.columns else 0.0
    ev_max = float(co_df["ev_max"].max()) if ("ev_max" in co_df.columns and ev_n > 0) else np.nan
    la_n = _safe_sum(co_df, "la_n") if "la_n" in co_df.columns else 0
    la_sum = _safe_sum(co_df, "la_sum", as_float=True) if "la_sum" in co_df.columns else 0.0
    barrel_n = _safe_sum(co_df, "barrel_n") if "barrel_n" in co_df.columns else 0
    barrel_n_valid = _safe_sum(co_df, "barrel_n_valid") if "barrel_n_valid" in co_df.columns else 0
    gb_n = _safe_sum(co_df, "gb_n") if "gb_n" in co_df.columns else 0
    ld_n = _safe_sum(co_df, "ld_n") if "ld_n" in co_df.columns else 0
    bb_type_n = _safe_sum(co_df, "bb_type_n") if "bb_type_n" in co_df.columns else 0
    fb_n = _safe_sum(co_df, "fb_n") if "fb_n" in co_df.columns else max(0, bb_type_n - gb_n - ld_n)

    woba_sum = _safe_sum(co_df, "woba_sum", as_float=True)
    woba_denom = _safe_sum(co_df, "woba_denom")
    xwoba_sum = _safe_sum(co_df, "xwoba_sum", as_float=True)
    xwoba_denom = _safe_sum(co_df, "xwoba_denom")
    xwobacon_sum = _safe_sum(co_df, "xwobacon_sum", as_float=True)
    xwobacon_n = _safe_sum(co_df, "xwobacon_n")
    xba_sum = _safe_sum(co_df, "xba_sum", as_float=True)
    xba_n = _safe_sum(co_df, "xba_n")
    rv_sum = _safe_sum(co_df, "rv_sum", as_float=True)
    rv_n = _safe_sum(co_df, "rv_n")
    xrv_sum = _safe_sum(co_df, "xrv_sum", as_float=True) if "xrv_sum" in co_df.columns else rv_sum
    xrv_n = _safe_sum(co_df, "xrv_n") if "xrv_n" in co_df.columns else rv_n

    obp_denom = ab + bb + hbp + sf
    top_pitch = "---"
    if outs > 0 and "pitch_name" in co_df.columns:
        by_p = co_df.groupby("pitch_name", observed=True)["outs"].sum().sort_values(ascending=False)
        if not by_p.empty and by_p.iloc[0] > 0:
            top_pitch = f"{by_p.index[0]} ({int(by_p.iloc[0]):,} outs)"

    whiff_rate = (whiffs / swings) if swings > 0 else np.nan
    cs_pct = (called_strikes / pitches) if pitches > 0 else np.nan
    xba_val = (xba_sum / xba_n) if xba_n > 0 else np.nan
    rv100 = (rv_sum / rv_n * 100.0) if rv_n > 0 else np.nan
    xrv100 = (xrv_sum / xrv_n * 100.0) if xrv_n > 0 else np.nan

    return {
        "Pitches": pitches,
        "PA": pa,
        "AB": ab,
        "Hits": hits,
        "TB": tb,
        "Outs": outs,
        "K": ks,
        "BIP_Outs": max(0, outs - ks),
        "BB": bb,
        "HBP": hbp,
        "HR": hr,
        "SF": sf,
        "Takes": takes,
        "CalledStrikes": called_strikes,
        "BallsThrown": balls_thrown,
        "Swings": swings,
        "Whiffs": whiffs,
        "Fouls": fouls,
        "BIP": bip,
        "CSW": csw,
        "InZone": in_zone_n,
        "HardHit_N": hard_hit_n,
        "Has_HardHit": has_hard_hit,
        "WeakContact_N": weak_contact_n,
        "Strike_N": strike_n,
        "Take%": (takes / pitches) if pitches > 0 else np.nan,
        "CS%": cs_pct,
        "Called Strike%": cs_pct,
        "Ball%": (balls_thrown / pitches) if pitches > 0 else np.nan,
        "Strike%": (strike_n / pitches) if pitches > 0 else np.nan,
        "Swing%": (swings / pitches) if pitches > 0 else np.nan,
        "Whiff%": whiff_rate,
        "Whiff/Swing%": whiff_rate,
        "Whiff% (All)": (whiffs / pitches) if pitches > 0 else np.nan,
        "Foul%": (fouls / pitches) if pitches > 0 else np.nan,
        "In-Play%": (bip / pitches) if (pitches > 0 and "bip" in co_df.columns) else np.nan,
        "CSW%": (csw / pitches) if pitches > 0 else np.nan,
        "Zone%": (in_zone_n / pitches) if pitches > 0 else np.nan,
        "BA": (hits / ab) if ab > 0 else np.nan,
        "OBP": ((hits + bb + hbp) / obp_denom) if obp_denom > 0 else np.nan,
        "SLG": (tb / ab) if ab > 0 else np.nan,
        "K%": (ks / pa) if pa > 0 else np.nan,
        "BB%": (bb / pa) if pa > 0 else np.nan,
        "BB_HBP%": ((bb + hbp) / pa) if pa > 0 else np.nan,
        "xBA": xba_val,
        "BIP_xBA": xba_val,
        "wOBA": (woba_sum / woba_denom) if woba_denom > 0 else np.nan,
        "xwOBA": (xwoba_sum / xwoba_denom) if xwoba_denom > 0 else np.nan,
        "xwOBAcon": (xwobacon_sum / xwobacon_n) if xwobacon_n > 0 else np.nan,
        "RV100": rv100,
        "RV/100": rv100,
        "xRV100": xrv100,
        "xRV/100": xrv100,
        "Avg_EV": (ev_sum / ev_n) if ev_n > 0 else np.nan,
        "Max_EV": ev_max,
        "Avg_LA": (la_sum / la_n) if la_n > 0 else np.nan,
        "HardHit%": (hard_hit_n / ev_n) if (has_hard_hit and ev_n > 0) else np.nan,
        "Barrel%": (barrel_n / barrel_n_valid) if barrel_n_valid > 0 else np.nan,
        "GB%": (gb_n / bb_type_n) if bb_type_n > 0 else np.nan,
        "LD%": (ld_n / bb_type_n) if bb_type_n > 0 else np.nan,
        "FB%": (fb_n / bb_type_n) if bb_type_n > 0 else np.nan,
        "Top Put-Away Pitch": top_pitch,
    }


def _compute_seq_row_metrics(s: dict | pd.Series) -> dict:
    pitches = int(s.get("pitches", 0))
    swings = int(s.get("swings", 0))
    whiffs = int(s.get("whiffs", 0))
    has_takes = "takes" in s
    takes = int(s["takes"]) if has_takes else max(0, pitches - swings)
    csw = int(s.get("csw", 0))
    has_cs = "called_strikes" in s
    called_strikes = int(s["called_strikes"]) if has_cs else max(0, csw - whiffs)
    has_balls = ("balls_thrown" in s) or ("balls_n" in s)
    if "balls_thrown" in s:
        balls_thrown = int(s["balls_thrown"])
    elif "balls_n" in s:
        balls_thrown = int(s["balls_n"])
    else:
        balls_thrown = max(0, takes - called_strikes)
    has_fouls = "fouls" in s
    bip = int(s.get("bip", 0))
    fouls = int(s["fouls"]) if has_fouls else max(0, swings - whiffs - bip)
    pa = int(s.get("pa", 0))
    ab = int(s.get("ab", 0))
    hits = int(s.get("hits", 0))
    tb = int(s.get("tb", 0))
    outs = int(s.get("outs", 0))
    ks = int(s.get("k", 0))
    bb = int(s.get("bb", 0))
    hbp = int(s.get("hbp", 0))
    hr = int(s.get("hr", 0))
    sf = int(s.get("sf", 0))
    ev_sum = float(s.get("ev_sum", 0.0))
    ev_n = int(s.get("ev_n", 0))
    ev_max = float(s["ev_max"]) if ev_n > 0 and pd.notna(s.get("ev_max", np.nan)) else np.nan
    la_sum = float(s.get("la_sum", 0.0))
    la_n = int(s.get("la_n", 0))
    has_hard_hit = "hard_hit_n" in s
    hard_hit_n = int(s["hard_hit_n"]) if has_hard_hit else None
    weak_contact_n = max(0, bip - hard_hit_n) if has_hard_hit else bip
    strike_n = called_strikes + whiffs + fouls + bip
    barrel_n = int(s.get("barrel_n", 0))
    barrel_n_valid = int(s.get("barrel_n_valid", 0))
    xba_sum = float(s.get("xba_sum", 0.0))
    xba_n = int(s.get("xba_n", 0))
    gb_n = int(s.get("gb_n", 0))
    ld_n = int(s.get("ld_n", 0))
    bb_type_n = int(s.get("bb_type_n", 0))
    fb_n = int(s["fb_n"]) if "fb_n" in s else max(0, bb_type_n - gb_n - ld_n)
    woba_sum = float(s.get("woba_sum", 0.0))
    woba_denom = int(s.get("woba_denom", 0))
    xwoba_sum = float(s.get("xwoba_sum", 0.0))
    xwoba_denom = int(s.get("xwoba_denom", 0))
    xwobacon_sum = float(s.get("xwobacon_sum", 0.0))
    xwobacon_n = int(s.get("xwobacon_n", 0))
    rv_sum = float(s.get("rv_sum", 0.0))
    rv_n = int(s.get("rv_n", 0))
    xrv_sum = float(s["xrv_sum"]) if "xrv_sum" in s else rv_sum
    xrv_n = int(s["xrv_n"]) if "xrv_n" in s else rv_n

    obp_d = ab + bb + hbp + sf
    whiff_rate = (whiffs / swings) if swings > 0 else np.nan
    cs_pct = (called_strikes / pitches) if (pitches > 0 and (has_cs or "csw" in s)) else np.nan
    xba_val = (xba_sum / xba_n) if xba_n > 0 else np.nan
    rv100 = (rv_sum / rv_n * 100.0) if rv_n > 0 else np.nan
    xrv100 = (xrv_sum / xrv_n * 100.0) if xrv_n > 0 else np.nan

    return {
        "Pitches": pitches,
        "Takes": takes,
        "CalledStrikes": called_strikes,
        "BallsThrown": balls_thrown,
        "Swings": swings,
        "Whiffs": whiffs,
        "Fouls": fouls,
        "CSW": csw,
        "HardHit_N": hard_hit_n,
        "Has_HardHit": has_hard_hit,
        "WeakContact_N": weak_contact_n,
        "Strike_N": strike_n,
        "Take%": (takes / pitches) if pitches > 0 else np.nan,
        "CS%": cs_pct,
        "Called Strike%": cs_pct,
        "Ball%": (balls_thrown / pitches) if (pitches > 0 and (has_balls or (has_takes and (has_cs or "csw" in s)))) else np.nan,
        "Strike%": (strike_n / pitches) if pitches > 0 else np.nan,
        "Swing%": (swings / pitches) if pitches > 0 else np.nan,
        "Whiff%": whiff_rate,
        "Whiff/Swing%": whiff_rate,
        "Whiff% (All)": (whiffs / pitches) if pitches > 0 else np.nan,
        "Foul%": (fouls / pitches) if pitches > 0 else np.nan,
        "In-Play%": (bip / pitches) if pitches > 0 else np.nan,
        "CSW%": (csw / pitches) if (pitches > 0 and "csw" in s) else np.nan,
        "PA": pa,
        "AB": ab,
        "Hits": hits,
        "TB": tb,
        "Outs": outs,
        "K": ks,
        "BB": bb,
        "HBP": hbp,
        "HR": hr,
        "SF": sf,
        "BA": (hits / ab) if ab > 0 else np.nan,
        "OBP": ((hits + bb + hbp) / obp_d) if (obp_d > 0 and "sf" in s) else np.nan,
        "SLG": (tb / ab) if (ab > 0 and "tb" in s) else np.nan,
        "wOBA": (woba_sum / woba_denom) if woba_denom > 0 else np.nan,
        "xwOBA": (xwoba_sum / xwoba_denom) if xwoba_denom > 0 else np.nan,
        "xwOBAcon": (xwobacon_sum / xwobacon_n) if xwobacon_n > 0 else np.nan,
        "xBA": xba_val,
        "BIP_xBA": xba_val,
        "RV100": rv100,
        "RV/100": rv100,
        "xRV100": xrv100,
        "xRV/100": xrv100,
        "BIP": bip,
        "Tracked_BIP": ev_n,
        "Avg_EV": (ev_sum / ev_n) if ev_n > 0 else np.nan,
        "Max_EV": ev_max,
        "Avg_LA": (la_sum / la_n) if la_n > 0 else np.nan,
        "HardHit%": (hard_hit_n / ev_n) if (has_hard_hit and ev_n > 0) else np.nan,
        "Barrel%": (barrel_n / barrel_n_valid) if barrel_n_valid > 0 else np.nan,
        "GB%": (gb_n / bb_type_n) if bb_type_n > 0 else np.nan,
        "LD%": (ld_n / bb_type_n) if bb_type_n > 0 else np.nan,
        "FB%": (fb_n / bb_type_n) if bb_type_n > 0 else np.nan,
    }


def reaggregate_sequencing(seq_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Re-aggregate additive league_sequencing rows into (overall_dict, by_pitch_df)."""
    empty_overall = {
        "Pitches": 0, "Takes": 0, "CalledStrikes": 0, "BallsThrown": 0,
        "Swings": 0, "Whiffs": 0, "Fouls": 0, "CSW": 0,
        "HardHit_N": 0, "Has_HardHit": False, "WeakContact_N": 0, "Strike_N": 0,
        "Take%": np.nan, "CS%": np.nan, "Called Strike%": np.nan,
        "Ball%": np.nan, "Strike%": np.nan, "Swing%": np.nan,
        "Whiff%": np.nan, "Whiff/Swing%": np.nan, "Whiff% (All)": np.nan,
        "Foul%": np.nan, "In-Play%": np.nan,
        "CSW%": np.nan,
        "PA": 0, "AB": 0, "Hits": 0, "TB": 0, "Outs": 0, "K": 0, "BB": 0, "HBP": 0, "HR": 0, "SF": 0,
        "BA": np.nan, "OBP": np.nan, "SLG": np.nan,
        "wOBA": np.nan, "xwOBA": np.nan, "xwOBAcon": np.nan, "xBA": np.nan, "BIP_xBA": np.nan,
        "RV100": np.nan, "RV/100": np.nan, "xRV100": np.nan, "xRV/100": np.nan,
        "BIP": 0, "Tracked_BIP": 0, "Avg_EV": np.nan, "Max_EV": np.nan, "Avg_LA": np.nan,
        "HardHit%": np.nan, "Barrel%": np.nan, "GB%": np.nan, "LD%": np.nan, "FB%": np.nan,
    }
    if seq_df.empty:
        return empty_overall, pd.DataFrame()

    candidate_sum_cols = [
        "pitches", "takes", "called_strikes", "balls_thrown", "balls_n",
        "swings", "whiffs", "fouls", "csw",
        "pa", "ab", "hits", "tb", "outs", "k", "bb", "hbp", "hr", "sf", "bip",
        "ev_sum", "ev_n", "la_sum", "la_n", "hard_hit_n",
        "barrel_n", "barrel_n_valid", "xba_sum", "xba_n",
        "woba_sum", "woba_denom", "xwoba_sum", "xwoba_denom",
        "xwobacon_sum", "xwobacon_n", "rv_sum", "rv_n", "xrv_sum", "xrv_n",
        "gb_n", "ld_n", "fb_n", "bb_type_n",
    ]
    sum_cols = [c for c in candidate_sum_cols if c in seq_df.columns]

    tot_dict = {c: seq_df[c].sum() for c in sum_cols}
    tot_dict["ev_max"] = seq_df["ev_max"].max() if "ev_max" in seq_df.columns else np.nan
    overall = _compute_seq_row_metrics(tot_dict)
    total_p = overall["Pitches"]

    agg_spec = {c: (c, "sum") for c in sum_cols}
    if "ev_max" in seq_df.columns:
        agg_spec["ev_max"] = ("ev_max", "max")
    grp = seq_df.groupby("pitch_name", as_index=False, observed=True).agg(**agg_spec)

    rows = []
    for _, row in grp.iterrows():
        m = _compute_seq_row_metrics(row)
        m["Pitch Type"] = row["pitch_name"]
        m["Usage%"] = (m["Pitches"] / total_p * 100.0) if total_p > 0 else 0.0
        rows.append(m)

    by_pitch = pd.DataFrame(rows).sort_values("Pitches", ascending=False).reset_index(drop=True)
    return overall, by_pitch


def _compute_hitter_matchup_adjustments(
    p: str,
    fam: str,
    matchup_mode: str,
    selected_batter_row: pd.Series | None,
    selected_archetype: str | None,
    statcast_bundle: dict | None,
    balls: int,
    strikes: int,
    pitcher_whiff: float,
    zone_rate: float,
) -> tuple[float, int, float, float]:
    """Return (hitter_raw_rv100, hitter_pitch_n, hitter_pitch_whiff, total_matchup_adj)."""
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
        elif (
            matchup_mode == "Statcast Archetype (K-Means)"
            and selected_archetype
            and selected_archetype != "League Average / Neutral"
        ):
            cs = statcast_bundle["cluster_summary"]
            row_c = cs[cs["Archetype"] == selected_archetype]
            if not row_c.empty:
                c_chase = row_c.iloc[0]["Chase%"]
                c_whiff = row_c.iloc[0]["Whiff%"]
                if pd.notna(c_chase):
                    chase_z = float(np.clip((c_chase - ls["chase_mean"]) / ls["chase_std"], -2.5, 2.5))
                if pd.notna(c_whiff):
                    whiff_z = float(np.clip((c_whiff - ls["whiff_mean"]) / ls["whiff_std"], -2.5, 2.5))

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
                hitter_pitch_whiff = (
                    float(p_row.iloc[0]["whiff_percent"])
                    if pd.notna(p_row.iloc[0]["whiff_percent"])
                    else np.nan
                )
                shrunk_hitter_rv100 = (
                    (hitter_pitch_n * hitter_raw_rv100 + 140.0 * shrunk_fam_rv)
                    / (hitter_pitch_n + 140.0)
                )
            else:
                shrunk_hitter_rv100 = shrunk_fam_rv
                if not f_row.empty and pd.notna(f_row.iloc[0]["whiff_percent"]):
                    hitter_pitch_whiff = float(f_row.iloc[0]["whiff_percent"])

        elif (
            matchup_mode == "Statcast Archetype (K-Means)"
            and selected_archetype
            and selected_archetype != "League Average / Neutral"
        ):
            c_fam = statcast_bundle["cluster_fam"]
            f_row = c_fam[(c_fam["archetype"] == selected_archetype) & (c_fam["pitch_family"] == fam)]
            fam_rv = float(f_row.iloc[0]["batter_rv100"]) if not f_row.empty else 0.0

            c_ars = statcast_bundle["cluster_pitch"]
            p_row = c_ars[(c_ars["archetype"] == selected_archetype) & (c_ars["pitch_name"] == p)]
            if not p_row.empty:
                hitter_raw_rv100 = float(p_row.iloc[0]["batter_rv100"])
                hitter_pitch_n = int(p_row.iloc[0]["pitches"])
                hitter_pitch_whiff = (
                    float(p_row.iloc[0]["whiff_percent"])
                    if pd.notna(p_row.iloc[0]["whiff_percent"])
                    else np.nan
                )
                shrunk_hitter_rv100 = (
                    (hitter_pitch_n * hitter_raw_rv100 + 600.0 * fam_rv)
                    / (hitter_pitch_n + 600.0)
                )
            else:
                shrunk_hitter_rv100 = fam_rv

    # Negate batter RV/100 so positive matchup edge = GOOD for pitcher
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
    return hitter_raw_rv100, hitter_pitch_n, hitter_pitch_whiff, pitch_matchup_edge + disc_mod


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
    use_xrv: bool = True,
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

    has_xrv_col = "pitcher_xrv" in hand_df.columns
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

        if has_xrv_col:
            xn_all = int(p_all["pitcher_xrv"].notna().sum())
            xn_grp = int(p_grp["pitcher_xrv"].notna().sum())
            xn_ex = int(p_ex["pitcher_xrv"].notna().sum())

            xrv_all = float(p_all["pitcher_xrv"].mean() * 100) if xn_all > 0 else 0.0
            xrv_grp = float(p_grp["pitcher_xrv"].mean() * 100) if xn_grp > 0 else xrv_all
            xrv_ex = float(p_ex["pitcher_xrv"].mean() * 100) if xn_ex > 0 else xrv_grp

            x_shrunk_grp = (xn_grp * xrv_grp + 15.0 * xrv_all) / (xn_grp + 15.0) if (xn_grp + 15.0) > 0 else xrv_all
            pitcher_xrv100 = (xn_ex * xrv_ex + 18.0 * x_shrunk_grp) / (xn_ex + 18.0) if (xn_ex + 18.0) > 0 else x_shrunk_grp
        else:
            pitcher_xrv100 = pitcher_rv100

        metric_src = p_ex if len(p_ex) >= 10 else (p_grp if len(p_grp) >= 10 else p_all)
        csw = float(metric_src["is_csw"].mean()) if len(metric_src) > 0 else 0.0
        swings = int(metric_src["is_swing"].sum())
        whiffs = int(metric_src["is_whiff"].sum())
        pitcher_whiff = (whiffs / swings) if swings > 0 else 0.0
        zone_rate = float(metric_src["in_zone"].mean()) if len(metric_src) > 0 else 0.5
        bip_n = int((metric_src["description"] == "hit_into_play").sum()) if len(metric_src) > 0 else 0
        in_play_pct = (bip_n / len(metric_src)) if len(metric_src) > 0 else np.nan

        pa_src = p_ex[p_ex["is_pa_end"]]
        if len(pa_src) < 5:
            pa_src = p_grp[p_grp["is_pa_end"]]
        pa_stats = summarize_pa_group(pa_src) if len(pa_src) > 0 else {"BA": np.nan}

        fam = pitch_family(p)
        hitter_raw_rv100, hitter_pitch_n, hitter_pitch_whiff, total_matchup_adj = (
            _compute_hitter_matchup_adjustments(
                p=p,
                fam=fam,
                matchup_mode=matchup_mode,
                selected_batter_row=selected_batter_row,
                selected_archetype=selected_archetype,
                statcast_bundle=statcast_bundle,
                balls=balls,
                strikes=strikes,
                pitcher_whiff=pitcher_whiff,
                zone_rate=zone_rate,
            )
        )
        active_baseline = pitcher_xrv100 if use_xrv else pitcher_rv100
        final_score = active_baseline + total_matchup_adj
        actual_usage = (
            (len(p_ex) / exact_total * 100.0)
            if exact_total > 0
            else (len(p_all) / len(hand_df) * 100.0 if len(hand_df) > 0 else 0.0)
        )

        quad_src = p_grp if len(p_grp) >= 12 else p_all
        best_quad = "N/A"
        if not quad_src.empty and "target_quad" in quad_src.columns:
            q_val_col = "pitcher_xrv" if (use_xrv and "pitcher_xrv" in quad_src.columns) else "pitcher_rv"
            q_stats = (
                quad_src.groupby("target_quad", observed=True)
                .agg(n=(q_val_col, "size"), rv=(q_val_col, "mean"), csw=("is_csw", "mean"))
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
            "Pitcher xRV/100": pitcher_xrv100,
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
            "In-Play%": in_play_pct,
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


def compute_optimal_pitch_call_v2_from_league(
    co_df: pd.DataFrame,
    loc_sample_df: pd.DataFrame,
    batter_hand: str,
    balls: int,
    strikes: int,
    runners: str,
    matchup_mode: str,
    selected_batter_row: pd.Series | None,
    selected_archetype: str | None,
    statcast_bundle: dict | None,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    use_xrv: bool = True,
) -> pd.DataFrame:
    """Compute Optimal Pitch Call v2 directly from pre-aggregated full-league Parquet tables."""
    if co_df.empty:
        return pd.DataFrame()

    base_co = filter_df_by_role_and_hand(co_df, staff_role_filter, staff_hand_filter)
    if base_co.empty:
        return pd.DataFrame()

    p_totals = base_co.groupby("pitch_name", observed=True)["pitches"].sum().sort_values(ascending=False)
    total_all = int(p_totals.sum())
    arsenal = p_totals[p_totals >= max(50, int(total_all * 0.015))].index.tolist()
    if not arsenal:
        arsenal = p_totals.index.tolist()

    hand_co = base_co if batter_hand == "All" else base_co[base_co["stand"] == batter_hand]
    if hand_co.empty:
        hand_co = base_co

    grp_label = count_group(balls, strikes)
    cnt_grp_map = {
        c: count_group(int(c.split("-")[0]), int(c.split("-")[1]))
        for c in ALL_COUNTS
    }
    hand_co = hand_co.copy()
    hand_co["_cnt_grp"] = hand_co["count_str"].map(cnt_grp_map)
    grp_co = hand_co[hand_co["_cnt_grp"] == grp_label]
    exact_co = apply_base_filter(hand_co[hand_co["count_str"] == f"{balls}-{strikes}"], runners)
    exact_total = int(exact_co["pitches"].sum())
    hand_total = int(hand_co["pitches"].sum())

    loc_filtered = filter_df_by_role_and_hand(loc_sample_df, staff_role_filter, staff_hand_filter)
    if batter_hand != "All" and not loc_filtered.empty:
        loc_filtered = loc_filtered[loc_filtered["stand"] == batter_hand]

    has_xrv_n = "xrv_n" in hand_co.columns
    rows = []
    for p in arsenal:
        p_all = reaggregate_count_outcomes(hand_co[hand_co["pitch_name"] == p])
        p_grp = reaggregate_count_outcomes(grp_co[grp_co["pitch_name"] == p])
        p_ex = reaggregate_count_outcomes(exact_co[exact_co["pitch_name"] == p])

        rv_all = p_all["RV100"] if pd.notna(p_all["RV100"]) else 0.0
        rv_grp = p_grp["RV100"] if pd.notna(p_grp["RV100"]) else rv_all
        rv_ex = p_ex["RV100"] if pd.notna(p_ex["RV100"]) else rv_grp

        n_grp = float(grp_co[grp_co["pitch_name"] == p]["rv_n"].sum())
        n_ex = float(exact_co[exact_co["pitch_name"] == p]["rv_n"].sum())
        shrunk_grp = (n_grp * rv_grp + 15.0 * rv_all) / (n_grp + 15.0)
        pitcher_rv100 = (n_ex * rv_ex + 18.0 * shrunk_grp) / (n_ex + 18.0)

        xrv_all = p_all["xRV100"] if pd.notna(p_all["xRV100"]) else rv_all
        xrv_grp = p_grp["xRV100"] if pd.notna(p_grp["xRV100"]) else xrv_all
        xrv_ex = p_ex["xRV100"] if pd.notna(p_ex["xRV100"]) else xrv_grp
        x_n_col = "xrv_n" if has_xrv_n else "rv_n"
        xn_grp = float(grp_co[grp_co["pitch_name"] == p][x_n_col].sum())
        xn_ex = float(exact_co[exact_co["pitch_name"] == p][x_n_col].sum())
        x_shrunk_grp = (xn_grp * xrv_grp + 15.0 * xrv_all) / (xn_grp + 15.0)
        pitcher_xrv100 = (xn_ex * xrv_ex + 18.0 * x_shrunk_grp) / (xn_ex + 18.0)

        m_src = p_ex if p_ex["Pitches"] >= 10 else (p_grp if p_grp["Pitches"] >= 10 else p_all)
        csw = m_src["CSW%"] if pd.notna(m_src["CSW%"]) else 0.0
        pitcher_whiff = m_src["Whiff%"] if pd.notna(m_src["Whiff%"]) else 0.0
        zone_rate = m_src["Zone%"] if pd.notna(m_src["Zone%"]) else 0.5
        in_play_pct = m_src["In-Play%"]
        ending_ba = p_ex["BA"] if p_ex["PA"] >= 5 else p_grp["BA"]

        fam = pitch_family(p)
        hitter_raw_rv100, hitter_pitch_n, hitter_pitch_whiff, total_matchup_adj = (
            _compute_hitter_matchup_adjustments(
                p=p,
                fam=fam,
                matchup_mode=matchup_mode,
                selected_batter_row=selected_batter_row,
                selected_archetype=selected_archetype,
                statcast_bundle=statcast_bundle,
                balls=balls,
                strikes=strikes,
                pitcher_whiff=pitcher_whiff,
                zone_rate=zone_rate,
            )
        )
        active_baseline = pitcher_xrv100 if use_xrv else pitcher_rv100
        final_score = active_baseline + total_matchup_adj
        actual_usage = (
            (p_ex["Pitches"] / exact_total * 100.0)
            if exact_total > 0
            else (p_all["Pitches"] / hand_total * 100.0 if hand_total > 0 else 0.0)
        )

        best_quad = "N/A"
        if not loc_filtered.empty and "target_quad" in loc_filtered.columns:
            ql = loc_filtered[loc_filtered["pitch_name"] == p]
            qg = ql[ql["count_grp"] == grp_label]
            quad_src = qg if len(qg) >= 15 else ql
            if not quad_src.empty:
                q_val_col = "pitcher_xrv" if (use_xrv and "pitcher_xrv" in quad_src.columns) else "pitcher_rv"
                q_stats = (
                    quad_src.groupby("target_quad", observed=True)
                    .agg(n=(q_val_col, "size"), rv=(q_val_col, "mean"), csw=("is_csw", "mean"))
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
            "Pitcher xRV/100": pitcher_xrv100,
            "Pitcher RV/100": pitcher_rv100,
            "Hitter Raw RV/100": hitter_raw_rv100,
            "Hitter Pitches": hitter_pitch_n,
            "Hitter Whiff%": hitter_pitch_whiff,
            "Matchup Edge": total_matchup_adj,
            "Final Score": final_score,
            "Actual Usage %": actual_usage,
            "Spot Pitches": p_ex["Pitches"],
            "CSW%": csw,
            "Pitcher Whiff%": pitcher_whiff,
            "In-Play%": in_play_pct,
            "Ending BA": ending_ba,
            "Best Target": best_quad,
        })

    res = pd.DataFrame(rows)
    if res.empty:
        return res

    scores = res["Final Score"].values
    shifted = (scores - np.max(scores)) / 1.80
    weights = np.exp(shifted)
    res["Optimal Mix %"] = (weights / weights.sum()) * 100.0
    res["Gap (Opt - Act)"] = res["Optimal Mix %"] - res["Actual Usage %"]
    return res.sort_values("Optimal Mix %", ascending=False).reset_index(drop=True)


def compute_league_pitch_benchmarks_for_opt(
    co_df: pd.DataFrame,
    batter_hand: str,
    balls: int,
    strikes: int,
    runners: str,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> pd.DataFrame:
    """Return per-pitch MLB benchmark xRV/100, RV/100, In-Play%, CSW%, Whiff%, and Usage% aligned to Tab 3 filters."""
    empty_cols = [
        "Pitch", "MLB xRV/100", "MLB RV/100", "MLB In-Play%", "MLB CSW%", "MLB Whiff%", "MLB Usage%",
    ]
    if co_df.empty:
        return pd.DataFrame(columns=empty_cols)

    sub = filter_league_df(
        co_df,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        batter_hand=batter_hand,
        runners=runners,
        balls=balls,
        strikes=strikes,
    )
    if sub.empty or sub["pitches"].sum() < 30:
        sub = filter_league_df(
            co_df,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners="Any",
            balls=balls,
            strikes=strikes,
        )
    if sub.empty or sub["pitches"].sum() < 20:
        sub = filter_league_df(
            co_df,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners="Any",
            balls="Any",
            strikes="Any",
        )
    if sub.empty:
        return pd.DataFrame(columns=empty_cols)

    tot_p = float(sub["pitches"].sum())
    agg_spec = {
        "pitches": ("pitches", "sum"),
        "swings": ("swings", "sum"),
        "whiffs": ("whiffs", "sum"),
        "csw": ("csw", "sum"),
        "rv_sum": ("rv_sum", "sum"),
        "rv_n": ("rv_n", "sum"),
    }
    if "bip" in sub.columns:
        agg_spec["bip"] = ("bip", "sum")
    if "xrv_sum" in sub.columns and "xrv_n" in sub.columns:
        agg_spec["xrv_sum"] = ("xrv_sum", "sum")
        agg_spec["xrv_n"] = ("xrv_n", "sum")
    grp = sub.groupby("pitch_name", as_index=False, observed=True).agg(**agg_spec)
    rv100_arr = np.where(grp["rv_n"] > 0, grp["rv_sum"] / grp["rv_n"] * 100.0, np.nan)
    xrv100_arr = (
        np.where(grp["xrv_n"] > 0, grp["xrv_sum"] / grp["xrv_n"] * 100.0, np.nan)
        if "xrv_sum" in grp.columns
        else rv100_arr
    )
    bip_arr = (
        np.where(grp["pitches"] > 0, grp["bip"] / grp["pitches"], np.nan)
        if "bip" in grp.columns
        else np.full(len(grp), np.nan)
    )
    return pd.DataFrame({
        "Pitch": grp["pitch_name"],
        "MLB xRV/100": xrv100_arr,
        "MLB RV/100": rv100_arr,
        "MLB In-Play%": bip_arr,
        "MLB CSW%": np.where(grp["pitches"] > 0, grp["csw"] / grp["pitches"], np.nan),
        "MLB Whiff%": np.where(grp["swings"] > 0, grp["whiffs"] / grp["swings"], np.nan),
        "MLB Usage%": np.where(tot_p > 0, grp["pitches"] / tot_p * 100.0, np.nan),
    })


def compute_league_tendency_probs(
    seq_df: pd.DataFrame,
    batter_hand: str,
    balls: int,
    strikes: int,
    runners: str,
    prev_pitch: str,
    prev_height: str,
    prev_result: str,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
    min_n: int = 25,
) -> tuple[pd.Series, int, str]:
    """Empirical benchmark pitch probability distribution with hierarchical fallback."""
    if seq_df.empty:
        return pd.Series(dtype=float), 0, "unavailable"

    candidates = [
        ("exact situation", dict(batter_hand=batter_hand, runners=runners, balls=balls, strikes=strikes, prev_pitch=prev_pitch, prev_height=prev_height, prev_result=prev_result)),
        ("count + prev pitch + height", dict(batter_hand=batter_hand, runners="Any", balls=balls, strikes=strikes, prev_pitch=prev_pitch, prev_height=prev_height, prev_result="Any")),
        ("count + prev pitch", dict(batter_hand=batter_hand, runners="Any", balls=balls, strikes=strikes, prev_pitch=prev_pitch, prev_height="Any", prev_result="Any")),
        ("count + batter hand", dict(batter_hand=batter_hand, runners="Any", balls=balls, strikes=strikes, prev_pitch="Any", prev_height="Any", prev_result="Any")),
    ]
    for label, kw in candidates:
        sub = filter_league_df(
            seq_df,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            **kw,
        )
        n_tot = int(sub["pitches"].sum()) if not sub.empty else 0
        if n_tot >= min_n:
            vc = sub.groupby("pitch_name", observed=True)["pitches"].sum().sort_values(ascending=False)
            probs = (vc / n_tot) * 100.0
            return probs, n_tot, label

    return pd.Series(dtype=float), 0, "insufficient"


def _compute_primary_pitch_meta(row_sums: pd.Series, total_pitches: int) -> tuple[str, str, float]:
    if total_pitches <= 0:
        return "---", "---", 0.0
    best_name = "---"
    best_n = -1
    for col, pname in PITCH_COL_TO_NAME.items():
        if col in row_sums.index:
            val = int(row_sums[col])
            if val > best_n:
                best_n = val
                best_name = pname
    if best_n <= 0:
        return "---", "---", 0.0
    pct = best_n / total_pitches * 100.0
    short = PITCH_SHORT_CODES.get(best_name, best_name[:2].upper())
    return f"{best_name} ({pct:.0f}%)", f"{short} {pct:.0f}%", pct


def _compute_primary_pitch_str(row_sums: pd.Series, total_pitches: int) -> str:
    label, _, _ = _compute_primary_pitch_meta(row_sums, total_pitches)
    return label


def compute_pitch_filter_usage_from_pc(row: pd.Series | dict, pitch_filter: str) -> tuple[float, int]:
    """Compute (usage_pct_100, filtered_pitch_count) from additive pc_* columns for any pitch filter."""
    total_p = int(row.get("Pitches", row.get("pitches", 0)) or 0)
    if total_p <= 0:
        return np.nan, 0
    if not pitch_filter or pitch_filter == "All Pitches":
        return 100.0, total_p
    matched = 0
    for col, pname in PITCH_COL_TO_NAME.items():
        if col not in row:
            continue
        val = int(row.get(col, 0) or 0)
        if pitch_filter == "Fastballs" and pitch_family(pname) == "Fastball":
            matched += val
        elif pitch_filter == "Breaking" and pitch_family(pname) == "Breaking":
            matched += val
        elif pitch_filter == "Offspeed" and pitch_family(pname) == "Offspeed":
            matched += val
        elif pname == pitch_filter:
            matched += val
    return (matched / total_p * 100.0), matched


def _compute_leaderboard_row_metrics(r: pd.Series) -> dict:
    pitches = int(r.get("pitches", 0))
    pa = int(r.get("pa", 0))
    ab = int(r.get("ab", 0))
    hits = int(r.get("hits", 0))
    tb = int(r.get("tb", 0))
    outs = int(r.get("outs", 0))
    bb = int(r.get("bb", 0))
    hbp = int(r.get("hbp", 0))
    hr = int(r.get("hr", 0))
    sf = int(r.get("sf", 0))
    ks = int(r.get("k", 0))
    swings = int(r.get("swings", 0))
    whiffs = int(r.get("whiffs", 0))
    csw = int(r.get("csw", 0))
    takes = int(r["takes"]) if "takes" in r else max(0, pitches - swings)
    called_strikes = int(r["called_strikes"]) if "called_strikes" in r else max(0, csw - whiffs)
    balls_thrown = int(r["balls_thrown"]) if "balls_thrown" in r else max(0, takes - called_strikes)
    bip = int(r.get("bip", 0))
    fouls_eff = int(r["fouls"]) if "fouls" in r else max(0, swings - whiffs - bip)
    strike_n = called_strikes + whiffs + fouls_eff + bip
    ev_n = int(r.get("ev_n", 0))
    b_valid = int(r.get("barrel_n_valid", 0))
    xba_n = int(r.get("xba_n", 0))
    woba_denom = int(r.get("woba_denom", 0))
    xwoba_denom = int(r.get("xwoba_denom", 0))
    xwobacon_n = int(r.get("xwobacon_n", 0))
    rv_n = int(r.get("rv_n", 0))
    xrv_sum = float(r["xrv_sum"]) if "xrv_sum" in r else float(r.get("rv_sum", 0.0))
    xrv_n = int(r["xrv_n"]) if "xrv_n" in r else rv_n
    has_hard_hit = "hard_hit_n" in r
    hard_hit_n = int(r["hard_hit_n"]) if has_hard_hit else None

    obp_d = ab + bb + hbp + sf
    whiff_rate = (whiffs / swings) if swings > 0 else np.nan
    avg_ev = (float(r.get("ev_sum", 0.0)) / ev_n) if ev_n > 0 else np.nan
    rv100 = (float(r.get("rv_sum", 0.0)) / rv_n * 100.0) if rv_n > 0 else np.nan
    xrv100 = (xrv_sum / xrv_n * 100.0) if xrv_n > 0 else np.nan
    primary_str, primary_tag, primary_pct = _compute_primary_pitch_meta(r, pitches)

    out = {
        "Pitches": pitches,
        "PA": pa,
        "AB": ab,
        "Hits": hits,
        "Outs": outs,
        "K": ks,
        "BB": bb,
        "HBP": hbp,
        "HR": hr,
        "Takes": takes,
        "CalledStrikes": called_strikes,
        "BallsThrown": balls_thrown,
        "Swings": swings,
        "Whiffs": whiffs,
        "Fouls": fouls_eff,
        "BIP": bip,
        "CSW": csw,
        "HardHit_N": hard_hit_n,
        "Has_HardHit": has_hard_hit,
        "BA": (hits / ab) if ab > 0 else np.nan,
        "OBP": ((hits + bb + hbp) / obp_d) if obp_d > 0 else np.nan,
        "SLG": (tb / ab) if ab > 0 else np.nan,
        "K%": (ks / pa) if pa > 0 else np.nan,
        "BB%": (bb / pa) if pa > 0 else np.nan,
        "Take%": (takes / pitches) if pitches > 0 else np.nan,
        "CS%": (called_strikes / pitches) if pitches > 0 else np.nan,
        "Called Strike%": (called_strikes / pitches) if pitches > 0 else np.nan,
        "Ball%": (balls_thrown / pitches) if pitches > 0 else np.nan,
        "Strike%": (strike_n / pitches) if pitches > 0 else np.nan,
        "Swing%": (swings / pitches) if pitches > 0 else np.nan,
        "Whiff%": whiff_rate,
        "Whiff/Swing%": whiff_rate,
        "Whiff% (All)": (whiffs / pitches) if pitches > 0 else np.nan,
        "Foul%": (fouls_eff / pitches) if (pitches > 0 and ("fouls" in r or swings > 0)) else np.nan,
        "In-Play%": (bip / pitches) if (pitches > 0 and "bip" in r) else np.nan,
        "CSW%": (csw / pitches) if pitches > 0 else np.nan,
        "xBA": (float(r.get("xba_sum", 0.0)) / xba_n) if xba_n > 0 else np.nan,
        "wOBA": (float(r.get("woba_sum", 0.0)) / woba_denom) if woba_denom > 0 else np.nan,
        "xwOBA": (float(r.get("xwoba_sum", 0.0)) / xwoba_denom) if xwoba_denom > 0 else np.nan,
        "xwOBAcon": (float(r.get("xwobacon_sum", 0.0)) / xwobacon_n) if xwobacon_n > 0 else np.nan,
        "Avg EV": avg_ev,
        "Avg_EV": avg_ev,
        "Hard-Hit%": (hard_hit_n / ev_n) if (has_hard_hit and ev_n > 0) else np.nan,
        "Barrel%": (int(r.get("barrel_n", 0)) / b_valid) if b_valid > 0 else np.nan,
        "Runs Saved/100": rv100,
        "RV/100": rv100,
        "xRV/100": xrv100,
        "Primary Pitch": primary_str,
        "Primary Pitch Tag": primary_tag,
        "Primary Pitch %": primary_pct,
    }
    for pc_col in PITCH_COL_TO_NAME:
        if pc_col in r:
            out[pc_col] = int(r[pc_col])
    return out


def reaggregate_leaderboard_table(
    summary_df: pd.DataFrame,
    entity_col: str,
    min_pitches: int = 0,
) -> pd.DataFrame:
    """Re-aggregate additive team or pitcher summary table into sortable leaderboard metrics."""
    if summary_df.empty:
        return pd.DataFrame()

    pitch_cols = [c for c in PITCH_COL_TO_NAME if c in summary_df.columns]
    sum_cols = [
        "pitches", "pa", "ab", "hits", "tb", "outs", "k", "bb", "hbp", "hr", "sf",
        "takes", "called_strikes", "balls_thrown", "swings", "whiffs", "fouls", "bip", "csw",
        "ev_sum", "ev_n", "hard_hit_n", "barrel_n", "barrel_n_valid",
        "xba_sum", "xba_n", "woba_sum", "woba_denom", "xwoba_sum", "xwoba_denom",
        "xwobacon_sum", "xwobacon_n", "rv_sum", "rv_n", "xrv_sum", "xrv_n",
        *pitch_cols,
    ]
    agg_spec = {c: (c, "sum") for c in sum_cols if c in summary_df.columns}

    grouped = summary_df.groupby(entity_col, as_index=False, observed=True).agg(**agg_spec)
    grouped = grouped[grouped["pitches"] >= min_pitches].copy()
    if grouped.empty:
        return pd.DataFrame()

    # Optional metadata for pitcher leaderboard
    role_meta = {}
    hand_meta = {}
    team_meta = {}
    if entity_col == "pitcher":
        name_map = summary_df.groupby("pitcher", observed=True)["pitcher_name"].last().to_dict()
        # Mode by total pitches for role, throws, team
        r_grp = summary_df.groupby(["pitcher", "staff_role"], as_index=False, observed=True)["pitches"].sum()
        role_meta = r_grp.sort_values("pitches", ascending=False).drop_duplicates("pitcher").set_index("pitcher")["staff_role"].to_dict()
        h_grp = summary_df.groupby(["pitcher", "p_throws"], as_index=False, observed=True)["pitches"].sum()
        hand_meta = h_grp.sort_values("pitches", ascending=False).drop_duplicates("pitcher").set_index("pitcher")["p_throws"].to_dict()
        t_grp = summary_df.groupby(["pitcher", "pitching_team"], as_index=False, observed=True)["pitches"].sum()
        team_meta = t_grp.sort_values("pitches", ascending=False).drop_duplicates("pitcher").set_index("pitcher")["pitching_team"].to_dict()

    rows = []
    for _, r in grouped.iterrows():
        base_row = _compute_leaderboard_row_metrics(r)

        if entity_col == "pitcher":
            pid = r["pitcher"]
            row_out = {
                "Pitcher": name_map.get(pid, f"Pitcher {pid}"),
                "Team": team_meta.get(pid, "---"),
                "Role": role_meta.get(pid, "RP"),
                "Throws": hand_meta.get(pid, "R"),
                **base_row,
            }
        else:
            row_out = {
                "Team": str(r[entity_col]),
                **base_row,
            }
        rows.append(row_out)

    return pd.DataFrame(rows)


def compute_leaderboard_league_avg_row(
    team_summary_df: pd.DataFrame,
    is_team_mode: bool = False,
    pinned_label: str = "⚾ MLB LEAGUE AVG",
    pinned_team_code: str = "MLB",
) -> dict | None:
    """Compute a pinned benchmark row aligned to the filtered team summary table."""
    if team_summary_df.empty or team_summary_df["pitches"].sum() == 0:
        return None

    pitch_cols = [c for c in PITCH_COL_TO_NAME if c in team_summary_df.columns]
    candidate_cols = [
        "pitches", "pa", "ab", "hits", "tb", "bb", "hbp", "sf", "k",
        "takes", "called_strikes", "balls_thrown", "swings", "whiffs", "fouls", "bip", "csw",
        "ev_sum", "ev_n", "hard_hit_n", "barrel_n", "barrel_n_valid",
        "xba_sum", "xba_n", "woba_sum", "woba_denom", "xwoba_sum", "xwoba_denom",
        "xwobacon_sum", "xwobacon_n", "rv_sum", "rv_n", "xrv_sum", "xrv_n",
        *pitch_cols,
    ]
    present_cols = [c for c in candidate_cols if c in team_summary_df.columns]
    sums = team_summary_df[present_cols].sum()
    metrics = _compute_leaderboard_row_metrics(sums)

    if is_team_mode:
        return {"Team": pinned_label, **metrics}
    return {"Pitcher": pinned_label, "Team": pinned_team_code, "Role": "ALL", "Throws": "ALL", **metrics}


def prepare_additive_pitch_flags(
    df: pd.DataFrame,
    include_pitcher_cols: bool = False,
) -> pd.DataFrame:
    """Shared vectorized helper producing additive numerators/denominators for Parquet ETL and team benchmarks."""
    ev = df["events"].astype(object).fillna("")
    is_1b = (ev == "single").astype(np.int32)
    is_2b = (ev == "double").astype(np.int32)
    is_3b = (ev == "triple").astype(np.int32)
    is_hr = (ev == "home_run").astype(np.int32)
    is_hit = is_1b + is_2b + is_3b + is_hr
    tb = is_1b + 2 * is_2b + 3 * is_3b + 4 * is_hr

    is_bb = ev.isin(BB_EVENTS).astype(np.int32)
    is_hbp = ev.isin(HBP_EVENTS).astype(np.int32)
    is_k = ev.isin(K_EVENTS).astype(np.int32)
    is_sf = ev.isin(SF_EVENTS).astype(np.int32)
    is_sh = ev.isin(SH_EVENTS).astype(np.int32)
    is_ci = ev.isin(CI_EVENTS).astype(np.int32)
    is_bip_out = ev.isin(BIP_OUT_EVENTS).astype(np.int32)
    is_pa = df["is_pa_end"].astype(np.int32)
    is_outs = is_k + is_bip_out + is_sf + is_sh
    is_ab = (is_pa - is_bb - is_hbp - is_sf - is_sh - is_ci).clip(lower=0).astype(np.int32)

    is_swing = df["is_swing"].astype(bool)
    is_cs = df["is_called_strike"].astype(bool)
    is_take = df["is_take"].astype(bool) if "is_take" in df.columns else (~is_swing)
    is_ball = df["is_ball"].astype(bool) if "is_ball" in df.columns else (is_take & (~is_cs))
    is_foul = (
        df["is_foul"].astype(bool)
        if "is_foul" in df.columns
        else df["description"].isin({"foul", "foul_bunt"})
    )
    is_bip = (df["description"].astype(str) == "hit_into_play").astype(np.int32)

    ls = pd.to_numeric(df["launch_speed"], errors="coerce").astype(np.float64)
    ev_valid = (is_bip == 1) & ls.notna()
    la = pd.to_numeric(df["launch_angle"], errors="coerce").astype(np.float64)
    la_valid = (is_bip == 1) & la.notna()
    lsa = pd.to_numeric(df["launch_speed_angle"], errors="coerce")
    lsa_valid = (is_bip == 1) & lsa.notna()
    xba = pd.to_numeric(df["estimated_ba_using_speedangle"], errors="coerce").astype(np.float64)
    xba_valid = (is_bip == 1) & xba.notna()

    woba_v = (
        pd.to_numeric(df["woba_value"], errors="coerce").astype(np.float64)
        if "woba_value" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=np.float64)
    )
    woba_d = (
        pd.to_numeric(df["woba_denom"], errors="coerce").fillna(0).astype(np.int32)
        if "woba_denom" in df.columns
        else pd.Series(0, index=df.index, dtype=np.int32)
    )
    woba_valid = (woba_d == 1) & woba_v.notna()

    xwcon = (
        pd.to_numeric(df["estimated_woba_using_speedangle"], errors="coerce").astype(np.float64)
        if "estimated_woba_using_speedangle" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=np.float64)
    )
    xwobacon_valid = (is_bip == 1) & xwcon.notna()

    if "xwoba_val" in df.columns:
        xwoba_v = pd.to_numeric(df["xwoba_val"], errors="coerce").astype(np.float64)
    else:
        xwoba_v = pd.Series(
            np.where((is_bip == 1) & xwcon.notna(), xwcon, woba_v),
            index=df.index,
            dtype=np.float64,
        )
    xwoba_valid = (woba_d == 1) & xwoba_v.notna()

    bbt = df["bb_type"].astype(object).fillna("")
    bbt_valid = (is_bip == 1) & (bbt != "")
    rv = pd.to_numeric(df["pitcher_rv"], errors="coerce").astype(np.float64)
    rv_valid = rv.notna()
    xrv = (
        pd.to_numeric(df["pitcher_xrv"], errors="coerce").astype(np.float64)
        if "pitcher_xrv" in df.columns
        else rv
    )
    xrv_valid = xrv.notna()

    role_s = (
        df["role_code"].astype(str)
        if "role_code" in df.columns
        else df["staff_role"].astype(str)
    )
    pitch_name_s = df["pitch_name"].astype(str)

    data: dict = {
        "season": df["season"].astype(np.int16) if "season" in df.columns else np.int16(0),
    }
    if include_pitcher_cols:
        data["pitcher"] = df["pitcher"].fillna(-1).astype(np.int32)
        data["pitcher_name"] = df["pitcher_name"].astype(str)

    data.update({
        "pitching_team": df["pitching_team"].astype(str) if "pitching_team" in df.columns else "TEAM",
        "staff_role": role_s,
        "p_throws": df["p_throws"].astype(str),
        "stand": df["stand"].astype(str),
        "base_bucket": df["base_bucket"].astype(str),
        "count_str": df["count_str"].astype(str),
        "count_grp": df["count_grp"].astype(str),
        "prev_pitch": df["prev_pitch"].astype(str),
        "prev_height": df["prev_height"].astype(str),
        "prev_result": df["prev_result"].astype(str),
        "pitch_name": pitch_name_s,
        "pitches": np.int32(1),
        "pa": is_pa,
        "ab": is_ab,
        "hits": is_hit,
        "tb": tb,
        "outs": is_outs,
        "k": is_k,
        "bb": is_bb,
        "hbp": is_hbp,
        "hr": is_hr,
        "sf": is_sf,
        "takes": is_take.astype(np.int32),
        "called_strikes": is_cs.astype(np.int32),
        "balls_thrown": is_ball.astype(np.int32),
        "swings": is_swing.astype(np.int32),
        "whiffs": df["is_whiff"].astype(np.int32),
        "fouls": is_foul.astype(np.int32),
        "csw": df["is_csw"].astype(np.int32),
        "in_zone_n": df["in_zone"].astype(np.int32),
        "rv_sum": np.where(rv_valid, rv, 0.0),
        "rv_n": rv_valid.astype(np.int32),
        "xrv_sum": np.where(xrv_valid, xrv, 0.0),
        "xrv_n": xrv_valid.astype(np.int32),
        "bip": is_bip,
        "ev_sum": np.where(ev_valid, ls, 0.0),
        "ev_n": ev_valid.astype(np.int32),
        "ev_val_for_max": np.where(ev_valid, ls, np.nan),
        "la_sum": np.where(la_valid, la, 0.0),
        "la_n": la_valid.astype(np.int32),
        "hard_hit_n": (ev_valid & (ls >= 95.0)).astype(np.int32),
        "barrel_n": (lsa_valid & (lsa == 6)).astype(np.int32),
        "barrel_n_valid": lsa_valid.astype(np.int32),
        "xba_sum": np.where(xba_valid, xba, 0.0),
        "xba_n": xba_valid.astype(np.int32),
        "woba_sum": np.where(woba_valid, woba_v, 0.0),
        "woba_denom": woba_valid.astype(np.int32),
        "xwoba_sum": np.where(xwoba_valid, xwoba_v, 0.0),
        "xwoba_denom": xwoba_valid.astype(np.int32),
        "xwobacon_sum": np.where(xwobacon_valid, xwcon, 0.0),
        "xwobacon_n": xwobacon_valid.astype(np.int32),
        "gb_n": (bbt_valid & (bbt == "ground_ball")).astype(np.int32),
        "ld_n": (bbt_valid & (bbt == "line_drive")).astype(np.int32),
        "fb_n": (bbt_valid & bbt.isin(["fly_ball", "popup"])).astype(np.int32),
        "bb_type_n": bbt_valid.astype(np.int32),
    })

    flags = pd.DataFrame(data, index=df.index)
    p_col_series = pitch_name_s.map(pitch_name_to_col)
    for col_name in CANONICAL_PITCH_COLS.values():
        flags[col_name] = (p_col_series == col_name).astype(np.int32)
    return flags


def get_additive_agg_specs() -> tuple[dict, dict, dict]:
    """Return canonical (co_agg_spec, seq_agg_spec, lb_agg_spec) dicts for schema parity."""
    co_spec = {
        "pitches": ("pitches", "sum"),
        "pa": ("pa", "sum"),
        "ab": ("ab", "sum"),
        "hits": ("hits", "sum"),
        "tb": ("tb", "sum"),
        "outs": ("outs", "sum"),
        "k": ("k", "sum"),
        "bb": ("bb", "sum"),
        "hbp": ("hbp", "sum"),
        "hr": ("hr", "sum"),
        "sf": ("sf", "sum"),
        "takes": ("takes", "sum"),
        "called_strikes": ("called_strikes", "sum"),
        "balls_thrown": ("balls_thrown", "sum"),
        "swings": ("swings", "sum"),
        "whiffs": ("whiffs", "sum"),
        "fouls": ("fouls", "sum"),
        "bip": ("bip", "sum"),
        "csw": ("csw", "sum"),
        "in_zone_n": ("in_zone_n", "sum"),
        "woba_sum": ("woba_sum", "sum"),
        "woba_denom": ("woba_denom", "sum"),
        "xwoba_sum": ("xwoba_sum", "sum"),
        "xwoba_denom": ("xwoba_denom", "sum"),
        "xwobacon_sum": ("xwobacon_sum", "sum"),
        "xwobacon_n": ("xwobacon_n", "sum"),
        "xba_sum": ("xba_sum", "sum"),
        "xba_n": ("xba_n", "sum"),
        "rv_sum": ("rv_sum", "sum"),
        "rv_n": ("rv_n", "sum"),
        "xrv_sum": ("xrv_sum", "sum"),
        "xrv_n": ("xrv_n", "sum"),
    }

    seq_spec = {
        "pitches": ("pitches", "sum"),
        "takes": ("takes", "sum"),
        "called_strikes": ("called_strikes", "sum"),
        "balls_thrown": ("balls_thrown", "sum"),
        "swings": ("swings", "sum"),
        "whiffs": ("whiffs", "sum"),
        "fouls": ("fouls", "sum"),
        "csw": ("csw", "sum"),
        "pa": ("pa", "sum"),
        "ab": ("ab", "sum"),
        "hits": ("hits", "sum"),
        "tb": ("tb", "sum"),
        "outs": ("outs", "sum"),
        "k": ("k", "sum"),
        "bb": ("bb", "sum"),
        "hbp": ("hbp", "sum"),
        "hr": ("hr", "sum"),
        "sf": ("sf", "sum"),
        "bip": ("bip", "sum"),
        "ev_sum": ("ev_sum", "sum"),
        "ev_n": ("ev_n", "sum"),
        "ev_max": ("ev_val_for_max", "max"),
        "la_sum": ("la_sum", "sum"),
        "la_n": ("la_n", "sum"),
        "hard_hit_n": ("hard_hit_n", "sum"),
        "barrel_n": ("barrel_n", "sum"),
        "barrel_n_valid": ("barrel_n_valid", "sum"),
        "xba_sum": ("xba_sum", "sum"),
        "xba_n": ("xba_n", "sum"),
        "woba_sum": ("woba_sum", "sum"),
        "woba_denom": ("woba_denom", "sum"),
        "xwoba_sum": ("xwoba_sum", "sum"),
        "xwoba_denom": ("xwoba_denom", "sum"),
        "xwobacon_sum": ("xwobacon_sum", "sum"),
        "xwobacon_n": ("xwobacon_n", "sum"),
        "rv_sum": ("rv_sum", "sum"),
        "rv_n": ("rv_n", "sum"),
        "xrv_sum": ("xrv_sum", "sum"),
        "xrv_n": ("xrv_n", "sum"),
        "gb_n": ("gb_n", "sum"),
        "ld_n": ("ld_n", "sum"),
        "fb_n": ("fb_n", "sum"),
        "bb_type_n": ("bb_type_n", "sum"),
    }

    lb_spec = {
        "pitches": ("pitches", "sum"),
        "pa": ("pa", "sum"),
        "ab": ("ab", "sum"),
        "hits": ("hits", "sum"),
        "tb": ("tb", "sum"),
        "outs": ("outs", "sum"),
        "k": ("k", "sum"),
        "bb": ("bb", "sum"),
        "hbp": ("hbp", "sum"),
        "hr": ("hr", "sum"),
        "sf": ("sf", "sum"),
        "takes": ("takes", "sum"),
        "called_strikes": ("called_strikes", "sum"),
        "balls_thrown": ("balls_thrown", "sum"),
        "swings": ("swings", "sum"),
        "whiffs": ("whiffs", "sum"),
        "fouls": ("fouls", "sum"),
        "bip": ("bip", "sum"),
        "csw": ("csw", "sum"),
        "ev_sum": ("ev_sum", "sum"),
        "ev_n": ("ev_n", "sum"),
        "hard_hit_n": ("hard_hit_n", "sum"),
        "barrel_n": ("barrel_n", "sum"),
        "barrel_n_valid": ("barrel_n_valid", "sum"),
        "xba_sum": ("xba_sum", "sum"),
        "xba_n": ("xba_n", "sum"),
        "woba_sum": ("woba_sum", "sum"),
        "woba_denom": ("woba_denom", "sum"),
        "xwoba_sum": ("xwoba_sum", "sum"),
        "xwoba_denom": ("xwoba_denom", "sum"),
        "xwobacon_sum": ("xwobacon_sum", "sum"),
        "xwobacon_n": ("xwobacon_n", "sum"),
        "rv_sum": ("rv_sum", "sum"),
        "rv_n": ("rv_n", "sum"),
        "xrv_sum": ("xrv_sum", "sum"),
        "xrv_n": ("xrv_n", "sum"),
    }
    for col_name in CANONICAL_PITCH_COLS.values():
        lb_spec[col_name] = (col_name, "sum")
    return co_spec, seq_spec, lb_spec


ADDITIVE_FLOAT_COLS = (
    "ev_sum", "ev_max", "la_sum", "xba_sum",
    "woba_sum", "xwoba_sum", "xwobacon_sum", "rv_sum", "xrv_sum",
)


def downcast_additive_table(tbl: pd.DataFrame) -> pd.DataFrame:
    """Cast float sum columns to float32 and compact count columns safely to int16/int32."""
    for fc in ADDITIVE_FLOAT_COLS:
        if fc in tbl.columns:
            tbl[fc] = tbl[fc].astype(np.float32)
    for ic in tbl.select_dtypes(include=["int64", "int32"]).columns:
        if (
            ic != "pitcher"
            and not tbl.empty
            and int(tbl[ic].min()) >= 0
            and int(tbl[ic].max()) <= 30000
        ):
            tbl[ic] = tbl[ic].astype(np.int16)
        else:
            tbl[ic] = tbl[ic].astype(np.int32)
    return tbl


def build_team_count_pitch_from_flags(flags: pd.DataFrame) -> pd.DataFrame:
    """Aggregate additive flags into compact team x count x pitch rows (< 5 MB for 3 MLB seasons)."""
    if flags.empty:
        return pd.DataFrame()
    co_spec, _, _ = get_additive_agg_specs()
    tcp_spec = {
        **co_spec,
        "ev_sum": ("ev_sum", "sum"),
        "ev_n": ("ev_n", "sum"),
        "hard_hit_n": ("hard_hit_n", "sum"),
        "barrel_n": ("barrel_n", "sum"),
        "barrel_n_valid": ("barrel_n_valid", "sum"),
    }
    tcp_keys = [
        "season", "pitching_team", "staff_role", "p_throws", "stand",
        "base_bucket", "count_str", "pitch_name",
    ]
    present_keys = [k for k in tcp_keys if k in flags.columns]
    return downcast_additive_table(flags.groupby(present_keys, as_index=False, observed=True).agg(**tcp_spec))


def build_benchmark_tables_from_pitch_df(df: pd.DataFrame) -> dict:
    """Aggregate an enriched pitch-level DataFrame into the same schema as league_bundle."""
    empty_out = {
        "has_data": False,
        "is_team_benchmark": True,
        "count_outcomes": pd.DataFrame(),
        "sequencing": pd.DataFrame(),
        "team_staff_summary": pd.DataFrame(),
        "team_count_pitch": pd.DataFrame(),
    }
    if df.empty:
        return empty_out

    mask = df["count_str"].astype(str).isin(ALL_COUNTS)
    work = df if bool(mask.all()) else df.loc[mask]
    if work.empty:
        return empty_out

    flags = prepare_additive_pitch_flags(work, include_pitcher_cols=False)
    co_spec, seq_spec, lb_spec = get_additive_agg_specs()

    co_keys = ["season", "count_str", "stand", "p_throws", "staff_role", "base_bucket", "pitch_name"]
    co = downcast_additive_table(flags.groupby(co_keys, as_index=False, observed=True).agg(**co_spec))

    seq_keys = [
        "season", "count_str", "stand", "p_throws", "staff_role", "base_bucket",
        "prev_pitch", "prev_height", "prev_result", "pitch_name",
    ]
    seq = downcast_additive_table(flags.groupby(seq_keys, as_index=False, observed=True).agg(**seq_spec))

    team_keys = ["season", "pitching_team", "staff_role", "p_throws", "stand", "count_grp"]
    team_sum = downcast_additive_table(flags.groupby(team_keys, as_index=False, observed=True).agg(**lb_spec))
    tcp = build_team_count_pitch_from_flags(flags)

    return {
        "has_data": True,
        "is_team_benchmark": True,
        "count_outcomes": co,
        "sequencing": seq,
        "team_staff_summary": team_sum,
        "team_count_pitch": tcp,
    }
