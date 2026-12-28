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
    SF_EVENTS,
    SH_EVENTS,
    apply_base_filter,
    count_group,
    filter_df_by_role_and_hand,
    pitch_family,
    pitch_name_to_col,
)


def summarize_pa_group(pa_df: pd.DataFrame) -> dict:
    pa = len(pa_df)
    if pa == 0:
        return {
            "PA": 0, "AB": 0, "Hits": 0, "Outs": 0, "K": 0, "BIP_Outs": 0,
            "BB": 0, "HBP": 0, "HR": 0, "TB": 0, "SF": 0,
            "BA": np.nan, "OBP": np.nan, "SLG": np.nan, "K%": np.nan, "BB%": np.nan,
            "BB_HBP%": np.nan, "Top Put-Away Pitch": "---",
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
        "K%": k_rate,
        "BB%": bb_rate,
        "BB_HBP%": bb_hbp_rate,
        "Top Put-Away Pitch": top_pitch,
    }


def summarize_bip_data(sub_df: pd.DataFrame) -> dict:
    bip = sub_df[sub_df["description"] == "hit_into_play"]
    bip_n = len(bip)
    if bip_n == 0:
        return {
            "BIP": 0, "Tracked_BIP": 0, "Avg_EV": np.nan, "Max_EV": np.nan,
            "Avg_LA": np.nan, "HardHit%": np.nan, "Barrel%": np.nan,
            "BIP_xBA": np.nan, "GB%": np.nan, "LD%": np.nan, "FB%": np.nan,
        }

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
            "Swings": 0, "Whiffs": 0, "CSW": 0, "InZone": 0,
            "BA": np.nan, "OBP": np.nan, "SLG": np.nan, "K%": np.nan, "BB%": np.nan,
            "BB_HBP%": np.nan, "Whiff%": np.nan, "CSW%": np.nan, "Zone%": np.nan,
            "RV100": np.nan, "Top Put-Away Pitch": "---",
        }

    pitches = int(co_df["pitches"].sum())
    pa = int(co_df["pa"].sum())
    ab = int(co_df["ab"].sum())
    hits = int(co_df["hits"].sum())
    tb = int(co_df["tb"].sum())
    outs = int(co_df["outs"].sum())
    ks = int(co_df["k"].sum())
    bb = int(co_df["bb"].sum())
    hbp = int(co_df["hbp"].sum())
    hr = int(co_df["hr"].sum())
    sf = int(co_df["sf"].sum())
    swings = int(co_df["swings"].sum())
    whiffs = int(co_df["whiffs"].sum())
    csw = int(co_df["csw"].sum())
    in_zone_n = int(co_df["in_zone_n"].sum()) if "in_zone_n" in co_df.columns else 0
    rv_sum = float(co_df["rv_sum"].sum())
    rv_n = int(co_df["rv_n"].sum())

    obp_denom = ab + bb + hbp + sf
    top_pitch = "---"
    if outs > 0 and "pitch_name" in co_df.columns:
        by_p = co_df.groupby("pitch_name", observed=True)["outs"].sum().sort_values(ascending=False)
        if not by_p.empty and by_p.iloc[0] > 0:
            top_pitch = f"{by_p.index[0]} ({int(by_p.iloc[0]):,} outs)"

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
        "Swings": swings,
        "Whiffs": whiffs,
        "CSW": csw,
        "InZone": in_zone_n,
        "BA": (hits / ab) if ab > 0 else np.nan,
        "OBP": ((hits + bb + hbp) / obp_denom) if obp_denom > 0 else np.nan,
        "SLG": (tb / ab) if ab > 0 else np.nan,
        "K%": (ks / pa) if pa > 0 else np.nan,
        "BB%": (bb / pa) if pa > 0 else np.nan,
        "BB_HBP%": ((bb + hbp) / pa) if pa > 0 else np.nan,
        "Whiff%": (whiffs / swings) if swings > 0 else np.nan,
        "CSW%": (csw / pitches) if pitches > 0 else np.nan,
        "Zone%": (in_zone_n / pitches) if pitches > 0 else np.nan,
        "RV100": (rv_sum / rv_n * 100.0) if rv_n > 0 else np.nan,
        "Top Put-Away Pitch": top_pitch,
    }


def _compute_seq_row_metrics(s: dict | pd.Series) -> dict:
    pitches = int(s["pitches"])
    swings = int(s["swings"])
    whiffs = int(s["whiffs"])
    pa = int(s["pa"])
    ab = int(s["ab"])
    hits = int(s["hits"])
    bip = int(s["bip"])
    ev_sum = float(s["ev_sum"])
    ev_n = int(s["ev_n"])
    ev_max = float(s["ev_max"]) if ev_n > 0 and pd.notna(s["ev_max"]) else np.nan
    la_sum = float(s["la_sum"])
    la_n = int(s["la_n"])
    hard_hit_n = int(s["hard_hit_n"])
    barrel_n = int(s["barrel_n"])
    barrel_n_valid = int(s["barrel_n_valid"])
    xba_sum = float(s["xba_sum"])
    xba_n = int(s["xba_n"])
    gb_n = int(s["gb_n"])
    ld_n = int(s["ld_n"])
    fb_n = int(s["fb_n"]) if "fb_n" in s else max(0, int(s["bb_type_n"]) - gb_n - ld_n)
    bb_type_n = int(s["bb_type_n"])

    return {
        "Pitches": pitches,
        "Swings": swings,
        "Whiffs": whiffs,
        "Whiff%": (whiffs / swings) if swings > 0 else np.nan,
        "PA": pa,
        "AB": ab,
        "Hits": hits,
        "BA": (hits / ab) if ab > 0 else np.nan,
        "BIP": bip,
        "Tracked_BIP": ev_n,
        "Avg_EV": (ev_sum / ev_n) if ev_n > 0 else np.nan,
        "Max_EV": ev_max,
        "Avg_LA": (la_sum / la_n) if la_n > 0 else np.nan,
        "HardHit%": (hard_hit_n / ev_n) if ev_n > 0 else np.nan,
        "Barrel%": (barrel_n / barrel_n_valid) if barrel_n_valid > 0 else np.nan,
        "BIP_xBA": (xba_sum / xba_n) if xba_n > 0 else np.nan,
        "GB%": (gb_n / bb_type_n) if bb_type_n > 0 else np.nan,
        "LD%": (ld_n / bb_type_n) if bb_type_n > 0 else np.nan,
        "FB%": (fb_n / bb_type_n) if bb_type_n > 0 else np.nan,
    }


def reaggregate_sequencing(seq_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Re-aggregate additive league_sequencing rows into (overall_dict, by_pitch_df)."""
    empty_overall = {
        "Pitches": 0, "Swings": 0, "Whiffs": 0, "Whiff%": np.nan,
        "PA": 0, "AB": 0, "Hits": 0, "BA": np.nan, "BIP": 0, "Tracked_BIP": 0,
        "Avg_EV": np.nan, "Max_EV": np.nan, "Avg_LA": np.nan,
        "HardHit%": np.nan, "Barrel%": np.nan, "BIP_xBA": np.nan,
        "GB%": np.nan, "LD%": np.nan, "FB%": np.nan,
    }
    if seq_df.empty:
        return empty_overall, pd.DataFrame()

    sum_cols = [
        "pitches", "swings", "whiffs", "pa", "ab", "hits", "bip",
        "ev_sum", "ev_n", "la_sum", "la_n", "hard_hit_n",
        "barrel_n", "barrel_n_valid", "xba_sum", "xba_n", "gb_n", "ld_n", "bb_type_n",
    ]
    if "fb_n" in seq_df.columns:
        sum_cols.append("fb_n")

    tot_dict = {c: seq_df[c].sum() for c in sum_cols}
    tot_dict["ev_max"] = seq_df["ev_max"].max() if "ev_max" in seq_df.columns else np.nan
    overall = _compute_seq_row_metrics(tot_dict)
    total_p = overall["Pitches"]

    agg_spec = {c: (c, "sum") for c in sum_cols}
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
        final_score = pitcher_rv100 + total_matchup_adj
        actual_usage = (
            (len(p_ex) / exact_total * 100.0)
            if exact_total > 0
            else (len(p_all) / len(hand_df) * 100.0 if len(hand_df) > 0 else 0.0)
        )

        quad_src = p_grp if len(p_grp) >= 12 else p_all
        best_quad = "N/A"
        if not quad_src.empty and "target_quad" in quad_src.columns:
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

        m_src = p_ex if p_ex["Pitches"] >= 10 else (p_grp if p_grp["Pitches"] >= 10 else p_all)
        csw = m_src["CSW%"] if pd.notna(m_src["CSW%"]) else 0.0
        pitcher_whiff = m_src["Whiff%"] if pd.notna(m_src["Whiff%"]) else 0.0
        zone_rate = m_src["Zone%"] if pd.notna(m_src["Zone%"]) else 0.5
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
        final_score = pitcher_rv100 + total_matchup_adj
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
            "Spot Pitches": p_ex["Pitches"],
            "CSW%": csw,
            "Pitcher Whiff%": pitcher_whiff,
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
    """Return per-pitch MLB benchmark RV/100, CSW%, Whiff%, and Usage% aligned to Tab 3 filters."""
    if co_df.empty:
        return pd.DataFrame(columns=["Pitch", "MLB RV/100", "MLB CSW%", "MLB Whiff%", "MLB Usage%"])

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
        return pd.DataFrame(columns=["Pitch", "MLB RV/100", "MLB CSW%", "MLB Whiff%", "MLB Usage%"])

    tot_p = float(sub["pitches"].sum())
    grp = sub.groupby("pitch_name", as_index=False, observed=True).agg(
        pitches=("pitches", "sum"),
        swings=("swings", "sum"),
        whiffs=("whiffs", "sum"),
        csw=("csw", "sum"),
        rv_sum=("rv_sum", "sum"),
        rv_n=("rv_n", "sum"),
    )
    return pd.DataFrame({
        "Pitch": grp["pitch_name"],
        "MLB RV/100": np.where(grp["rv_n"] > 0, grp["rv_sum"] / grp["rv_n"] * 100.0, np.nan),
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


def _compute_primary_pitch_str(row_sums: pd.Series, total_pitches: int) -> str:
    if total_pitches <= 0:
        return "---"
    best_name = "---"
    best_n = -1
    for col, pname in PITCH_COL_TO_NAME.items():
        if col in row_sums.index:
            val = int(row_sums[col])
            if val > best_n:
                best_n = val
                best_name = pname
    if best_n <= 0:
        return "---"
    return f"{best_name} ({best_n / total_pitches * 100.0:.0f}%)"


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
        "swings", "whiffs", "csw", "ev_sum", "ev_n", "hard_hit_n",
        "barrel_n", "barrel_n_valid", "rv_sum", "rv_n",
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
        pitches = int(r["pitches"])
        pa = int(r["pa"])
        ab = int(r["ab"])
        hits = int(r["hits"])
        bb = int(r["bb"])
        hbp = int(r["hbp"])
        sf = int(r["sf"])
        ks = int(r["k"])
        swings = int(r["swings"])
        whiffs = int(r["whiffs"])
        csw = int(r["csw"])
        ev_n = int(r["ev_n"])
        b_valid = int(r["barrel_n_valid"])
        rv_n = int(r["rv_n"])
        obp_d = ab + bb + hbp + sf

        base_row = {
            "Pitches": pitches,
            "PA": pa,
            "BA": (hits / ab) if ab > 0 else np.nan,
            "OBP": ((hits + bb + hbp) / obp_d) if obp_d > 0 else np.nan,
            "K%": (ks / pa) if pa > 0 else np.nan,
            "BB%": (bb / pa) if pa > 0 else np.nan,
            "Whiff%": (whiffs / swings) if swings > 0 else np.nan,
            "CSW%": (csw / pitches) if pitches > 0 else np.nan,
            "Avg EV": (float(r["ev_sum"]) / ev_n) if ev_n > 0 else np.nan,
            "Hard-Hit%": (int(r["hard_hit_n"]) / ev_n) if ev_n > 0 else np.nan,
            "Barrel%": (int(r["barrel_n"]) / b_valid) if b_valid > 0 else np.nan,
            "Runs Saved/100": (float(r["rv_sum"]) / rv_n * 100.0) if rv_n > 0 else np.nan,
            "Primary Pitch": _compute_primary_pitch_str(r, pitches),
        }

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
    sums = team_summary_df[
        [
            "pitches", "pa", "ab", "hits", "bb", "hbp", "sf", "k",
            "swings", "whiffs", "csw", "ev_sum", "ev_n",
            "hard_hit_n", "barrel_n", "barrel_n_valid", "rv_sum", "rv_n",
            *pitch_cols,
        ]
    ].sum()

    pitches = int(sums["pitches"])
    pa = int(sums["pa"])
    ab = int(sums["ab"])
    hits = int(sums["hits"])
    bb = int(sums["bb"])
    hbp = int(sums["hbp"])
    sf = int(sums["sf"])
    ks = int(sums["k"])
    swings = int(sums["swings"])
    whiffs = int(sums["whiffs"])
    csw = int(sums["csw"])
    ev_n = int(sums["ev_n"])
    b_valid = int(sums["barrel_n_valid"])
    rv_n = int(sums["rv_n"])
    obp_d = ab + bb + hbp + sf

    metrics = {
        "Pitches": pitches,
        "PA": pa,
        "BA": (hits / ab) if ab > 0 else np.nan,
        "OBP": ((hits + bb + hbp) / obp_d) if obp_d > 0 else np.nan,
        "K%": (ks / pa) if pa > 0 else np.nan,
        "BB%": (bb / pa) if pa > 0 else np.nan,
        "Whiff%": (whiffs / swings) if swings > 0 else np.nan,
        "CSW%": (csw / pitches) if pitches > 0 else np.nan,
        "Avg EV": (float(sums["ev_sum"]) / ev_n) if ev_n > 0 else np.nan,
        "Hard-Hit%": (int(sums["hard_hit_n"]) / ev_n) if ev_n > 0 else np.nan,
        "Barrel%": (int(sums["barrel_n"]) / b_valid) if b_valid > 0 else np.nan,
        "Runs Saved/100": (float(sums["rv_sum"]) / rv_n * 100.0) if rv_n > 0 else np.nan,
        "Primary Pitch": _compute_primary_pitch_str(sums, pitches),
    }

    if is_team_mode:
        return {"Team": pinned_label, **metrics}
    return {"Pitcher": pinned_label, "Team": pinned_team_code, "Role": "ALL", "Throws": "ALL", **metrics}


def build_benchmark_tables_from_pitch_df(df: pd.DataFrame) -> dict:
    """Aggregate an enriched pitch-level DataFrame into the same schema as league_bundle."""
    empty_out = {
        "has_data": False,
        "is_team_benchmark": True,
        "count_outcomes": pd.DataFrame(),
        "sequencing": pd.DataFrame(),
        "team_staff_summary": pd.DataFrame(),
    }
    if df.empty:
        return empty_out

    work = df[df["count_str"].astype(str).isin(ALL_COUNTS)].copy()
    if work.empty:
        return empty_out

    ev = work["events"].astype(object).fillna("")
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
    is_pa = work["is_pa_end"].astype(np.int32)
    is_outs = is_k + is_bip_out + is_sf + is_sh
    is_ab = (is_pa - is_bb - is_hbp - is_sf - is_sh - is_ci).clip(lower=0).astype(np.int32)

    is_bip = (work["description"].astype(str) == "hit_into_play").astype(np.int32)
    ls = pd.to_numeric(work["launch_speed"], errors="coerce").astype(np.float64)
    ev_valid = (is_bip == 1) & ls.notna()
    la = pd.to_numeric(work["launch_angle"], errors="coerce").astype(np.float64)
    la_valid = (is_bip == 1) & la.notna()
    lsa = pd.to_numeric(work["launch_speed_angle"], errors="coerce")
    lsa_valid = (is_bip == 1) & lsa.notna()
    xba = pd.to_numeric(work["estimated_ba_using_speedangle"], errors="coerce").astype(np.float64)
    xba_valid = (is_bip == 1) & xba.notna()
    bbt = work["bb_type"].astype(object).fillna("")
    bbt_valid = (is_bip == 1) & (bbt != "")
    rv = pd.to_numeric(work["pitcher_rv"], errors="coerce").astype(np.float64)
    rv_valid = rv.notna()

    role_s = (
        work["role_code"].astype(str)
        if "role_code" in work.columns
        else work["staff_role"].astype(str)
    )
    pitch_name_s = work["pitch_name"].astype(str)
    flags = pd.DataFrame(
        {
            "season": work["season"].astype(np.int16) if "season" in work.columns else np.int16(0),
            "pitching_team": work["pitching_team"].astype(str) if "pitching_team" in work.columns else "TEAM",
            "staff_role": role_s,
            "p_throws": work["p_throws"].astype(str),
            "stand": work["stand"].astype(str),
            "base_bucket": work["base_bucket"].astype(str),
            "count_str": work["count_str"].astype(str),
            "count_grp": work["count_grp"].astype(str),
            "prev_pitch": work["prev_pitch"].astype(str),
            "prev_height": work["prev_height"].astype(str),
            "prev_result": work["prev_result"].astype(str),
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
            "swings": work["is_swing"].astype(np.int32),
            "whiffs": work["is_whiff"].astype(np.int32),
            "csw": work["is_csw"].astype(np.int32),
            "in_zone_n": work["in_zone"].astype(np.int32),
            "rv_sum": np.where(rv_valid, rv, 0.0),
            "rv_n": rv_valid.astype(np.int32),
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
            "gb_n": (bbt_valid & (bbt == "ground_ball")).astype(np.int32),
            "ld_n": (bbt_valid & (bbt == "line_drive")).astype(np.int32),
            "fb_n": (bbt_valid & bbt.isin(["fly_ball", "popup"])).astype(np.int32),
            "bb_type_n": bbt_valid.astype(np.int32),
        },
        index=work.index,
    )

    p_col_series = pitch_name_s.map(pitch_name_to_col)
    for col_name in CANONICAL_PITCH_COLS.values():
        flags[col_name] = (p_col_series == col_name).astype(np.int32)

    co_keys = ["season", "count_str", "stand", "p_throws", "staff_role", "base_bucket", "pitch_name"]
    co = flags.groupby(co_keys, as_index=False, observed=True).agg(
        pitches=("pitches", "sum"),
        pa=("pa", "sum"),
        ab=("ab", "sum"),
        hits=("hits", "sum"),
        tb=("tb", "sum"),
        outs=("outs", "sum"),
        k=("k", "sum"),
        bb=("bb", "sum"),
        hbp=("hbp", "sum"),
        hr=("hr", "sum"),
        sf=("sf", "sum"),
        swings=("swings", "sum"),
        whiffs=("whiffs", "sum"),
        csw=("csw", "sum"),
        in_zone_n=("in_zone_n", "sum"),
        rv_sum=("rv_sum", "sum"),
        rv_n=("rv_n", "sum"),
    )
    co["rv_sum"] = co["rv_sum"].astype(np.float32)

    seq_keys = [
        "season", "count_str", "stand", "p_throws", "staff_role", "base_bucket",
        "prev_pitch", "prev_height", "prev_result", "pitch_name",
    ]
    seq = flags.groupby(seq_keys, as_index=False, observed=True).agg(
        pitches=("pitches", "sum"),
        swings=("swings", "sum"),
        whiffs=("whiffs", "sum"),
        pa=("pa", "sum"),
        ab=("ab", "sum"),
        hits=("hits", "sum"),
        bip=("bip", "sum"),
        ev_sum=("ev_sum", "sum"),
        ev_n=("ev_n", "sum"),
        ev_max=("ev_val_for_max", "max"),
        la_sum=("la_sum", "sum"),
        la_n=("la_n", "sum"),
        hard_hit_n=("hard_hit_n", "sum"),
        barrel_n=("barrel_n", "sum"),
        barrel_n_valid=("barrel_n_valid", "sum"),
        xba_sum=("xba_sum", "sum"),
        xba_n=("xba_n", "sum"),
        gb_n=("gb_n", "sum"),
        ld_n=("ld_n", "sum"),
        fb_n=("fb_n", "sum"),
        bb_type_n=("bb_type_n", "sum"),
    )
    for fc in ("ev_sum", "ev_max", "la_sum", "xba_sum"):
        seq[fc] = seq[fc].astype(np.float32)

    lb_agg_spec = {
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
        "swings": ("swings", "sum"),
        "whiffs": ("whiffs", "sum"),
        "csw": ("csw", "sum"),
        "ev_sum": ("ev_sum", "sum"),
        "ev_n": ("ev_n", "sum"),
        "hard_hit_n": ("hard_hit_n", "sum"),
        "barrel_n": ("barrel_n", "sum"),
        "barrel_n_valid": ("barrel_n_valid", "sum"),
        "rv_sum": ("rv_sum", "sum"),
        "rv_n": ("rv_n", "sum"),
    }
    for col_name in CANONICAL_PITCH_COLS.values():
        lb_agg_spec[col_name] = (col_name, "sum")

    team_keys = ["season", "pitching_team", "staff_role", "p_throws", "stand", "count_grp"]
    team_sum = flags.groupby(team_keys, as_index=False, observed=True).agg(**lb_agg_spec)
    team_sum["ev_sum"] = team_sum["ev_sum"].astype(np.float32)
    team_sum["rv_sum"] = team_sum["rv_sum"].astype(np.float32)

    return {
        "has_data": True,
        "is_team_benchmark": True,
        "count_outcomes": co,
        "sequencing": seq,
        "team_staff_summary": team_sum,
    }
