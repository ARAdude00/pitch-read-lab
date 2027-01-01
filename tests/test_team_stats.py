"""Unit tests for Tab 7 (Team Stats & Matchups): aggregation, directionality, style twins, clash & fallbacks."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.glossary import col_tip
from src.team_stats import (
    ALL_TEAM_CODES,
    METRIC_SPECS_HITTING,
    METRIC_SPECS_PITCHING,
    aggregate_hitting_counting_stats,
    aggregate_pitching_counting_stats,
    build_parquet_pitching_split_fallback,
    compute_luck_gap_df,
    compute_mlb_percentiles,
    compute_pitch_type_clash,
    compute_style_distance_matrix,
    compute_team_styles,
    format_outs_as_ip,
    generate_dugout_series_brief,
    normalize_arsenal_rv_sign,
    normalize_mlb_team_abbrev,
    parse_ip_to_outs,
    rank_teams_for_metric,
)
from views.team_stats import (
    _build_clash_bar_fig,
    _build_luck_dumbbell_fig,
    _build_mirrored_percentile_fig,
    _build_quadrant_scatter_fig,
    _build_ranked_bar_fig,
    _tab7_css,
)


def test_ip_parsing_and_oak_to_ath_normalization():
    assert parse_ip_to_outs("1441.1") == 4324
    assert parse_ip_to_outs("867.2") == 2603
    assert parse_ip_to_outs("9") == 27
    assert format_outs_as_ip(4324) == "1441.1"
    assert format_outs_as_ip(2603) == "867.2"
    assert normalize_mlb_team_abbrev("OAK") == "ATH"
    assert normalize_mlb_team_abbrev(133) == "ATH"
    assert normalize_mlb_team_abbrev("ARI") == "AZ"
    assert normalize_mlb_team_abbrev("CHW") == "CWS"
    assert normalize_mlb_team_abbrev("TBR") == "TB"
    assert normalize_mlb_team_abbrev("WAS") == "WSH"


def test_multiseason_counting_aggregation_beats_naive_rate_averaging():
    # Unequal-volume seasons for OAK (2024) + ATH (2025) + ATH (2026) -> must merge into single ATH club
    p_raw = pd.DataFrame([
        {
            "season": 2024, "team_code": "OAK", "split_code": "all",
            "g": 162, "gs": 162, "outs": 4300, "er": 700, "r": 760, "has_runs": True,
            "h": 1400, "doubles": 260, "triples": 20, "hr": 200, "bb": 550, "hbp": 60,
            "so": 1200, "ab": 5400, "pa": 6100, "sf": 40, "tb": 2300, "pitches": 24000, "strikes": 15200,
        },
        {
            "season": 2025, "team_code": "ATH", "split_code": "all",
            "g": 50, "gs": 50, "outs": 1350, "er": 150, "r": 170, "has_runs": True,
            "h": 400, "doubles": 70, "triples": 5, "hr": 40, "bb": 120, "hbp": 15,
            "so": 450, "ab": 1650, "pa": 1820, "sf": 10, "tb": 600, "pitches": 7000, "strikes": 4550,
        },
        {
            "season": 2026, "team_code": "SEA", "split_code": "all",
            "g": 162, "gs": 162, "outs": 4350, "er": 540, "r": 600, "has_runs": True,
            "h": 1200, "doubles": 220, "triples": 20, "hr": 160, "bb": 430, "hbp": 50,
            "so": 1480, "ab": 5400, "pa": 5950, "sf": 35, "tb": 1940, "pitches": 23200, "strikes": 15100,
        },
    ])
    p_splits, p_avg = aggregate_pitching_counting_stats(p_raw)
    df_p = p_splits["all"]
    assert set(df_p["team_code"]) == {"ATH", "SEA"}

    ath = df_p[df_p["team_code"] == "ATH"].iloc[0]
    expected_era = 27.0 * (700 + 150) / (4300 + 1350)
    naive_avg_era = 0.5 * ((27.0 * 700 / 4300) + (27.0 * 150 / 1350))
    assert ath["ERA"] == pytest.approx(expected_era, abs=1e-6)
    assert abs(ath["ERA"] - naive_avg_era) > 0.10
    assert ath["WHIP"] == pytest.approx(3.0 * (550 + 120 + 1400 + 400) / (4300 + 1350), abs=1e-6)
    assert ath["K/9"] == pytest.approx(27.0 * (1200 + 450) / (4300 + 1350), abs=1e-6)
    assert ath["BB/9"] == pytest.approx(27.0 * (550 + 120) / (4300 + 1350), abs=1e-6)
    assert ath["HR/9"] == pytest.approx(27.0 * (200 + 40) / (4300 + 1350), abs=1e-6)
    assert ath["K%"] == pytest.approx(100.0 * (1200 + 450) / (6100 + 1820), abs=1e-6)
    assert ath["BB%"] == pytest.approx(100.0 * (550 + 120) / (6100 + 1820), abs=1e-6)
    assert p_avg["all"]["ERA"] == pytest.approx(27.0 * (700 + 150 + 540) / (4300 + 1350 + 4350), abs=1e-6)

    # Hitting aggregation + platoon runs=None handling
    h_raw = pd.DataFrame([
        {
            "season": 2024, "team_code": "OAK", "split_code": "all",
            "g": 162, "pa": 6000, "ab": 5400, "r": 648, "has_runs": True,
            "h": 1296, "doubles": 250, "triples": 20, "hr": 180, "rbi": 620,
            "bb": 480, "hbp": 60, "so": 1500, "sf": 40, "tb": 2126, "sb": 100,
        },
        {
            "season": 2025, "team_code": "ATH", "split_code": "all",
            "g": 50, "pa": 1900, "ab": 1700, "r": 300, "has_runs": True,
            "h": 510, "doubles": 100, "triples": 10, "hr": 70, "rbi": 290,
            "bb": 160, "hbp": 20, "so": 340, "sf": 15, "tb": 840, "sb": 40,
        },
        {
            "season": 2026, "team_code": "ATH", "split_code": "vl",
            "g": 120, "pa": 1600, "ab": 1450, "r": 0, "has_runs": False,
            "h": 390, "doubles": 70, "triples": 5, "hr": 50, "rbi": 180,
            "bb": 120, "hbp": 15, "so": 320, "sf": 10, "tb": 620, "sb": 18,
        },
    ])
    h_splits, _ = aggregate_hitting_counting_stats(h_raw)
    ath_h = h_splits["all"].iloc[0]
    expected_ba = (1296 + 510) / (5400 + 1700)
    expected_obp = (1296 + 510 + 480 + 160 + 60 + 20) / (5400 + 1700 + 480 + 160 + 60 + 20 + 40 + 15)
    expected_slg = (2126 + 840) / (5400 + 1700)
    assert ath_h["BA"] == pytest.approx(expected_ba, abs=1e-6)
    assert ath_h["OBP"] == pytest.approx(expected_obp, abs=1e-6)
    assert ath_h["SLG"] == pytest.approx(expected_slg, abs=1e-6)
    assert ath_h["OPS"] == pytest.approx(expected_obp + expected_slg, abs=1e-6)
    assert ath_h["ISO"] == pytest.approx(expected_slg - expected_ba, abs=1e-6)
    assert ath_h["R/G"] == pytest.approx((648 + 300) / (162 + 50), abs=1e-6)

    # Platoon split with has_runs=False must keep R and R/G as NaN (not 0.0)
    ath_vl = h_splits["vl"].iloc[0]
    assert pd.isna(ath_vl["R"])
    assert pd.isna(ath_vl["R/G"])


def test_parquet_sp_rp_fallback():
    pq = pd.DataFrame([
        {
            "team_code": "SEA", "pq_Outs": 2700, "pq_Hits": 720, "pq_BB": 240, "pq_HBP": 30,
            "pq_K": 900, "pq_HR": 90, "pq_AB": 3300, "pq_PA": 3600, "pq_SF": 20, "pq_TB": 1180,
        },
        {
            "team_code": "ATH", "pq_Outs": 2600, "pq_Hits": 820, "pq_BB": 310, "pq_HBP": 40,
            "pq_K": 760, "pq_HR": 120, "pq_AB": 3350, "pq_PA": 3740, "pq_SF": 25, "pq_TB": 1410,
        },
    ])
    fb_df, fb_avg = build_parquet_pitching_split_fallback(pq)
    assert len(fb_df) == 2
    assert pd.isna(fb_df["ERA"]).all()
    sea = fb_df[fb_df["team_code"] == "SEA"].iloc[0]
    assert sea["WHIP"] == pytest.approx(3.0 * (240 + 720) / 2700, abs=1e-6)
    assert sea["K%"] == pytest.approx(100.0 * 900 / 3600, abs=1e-6)
    assert fb_avg["team_code"] == "MLB_AVG"


def test_directionality_rankings_percentiles_and_luck_gaps():
    df_p = pd.DataFrame([
        {"team_code": "SEA", "team_name": "Seattle Mariners", "ERA": 3.50, "xERA": 3.10, "WHIP": 1.12, "K%": 26.0, "BB%": 6.5, "Hard-Hit%": 35.0, "Barrel%": 6.5, "Opp OPS": 0.650},
        {"team_code": "LAD", "team_name": "Los Angeles Dodgers", "ERA": 3.20, "xERA": 3.60, "WHIP": 1.18, "K%": 24.5, "BB%": 8.0, "Hard-Hit%": 39.0, "Barrel%": 8.0, "Opp OPS": 0.690},
        {"team_code": "COL", "team_name": "Colorado Rockies", "ERA": 5.30, "xERA": 5.28, "WHIP": 1.48, "K%": 17.5, "BB%": 9.8, "Hard-Hit%": 44.0, "Barrel%": 10.5, "Opp OPS": 0.810},
    ])
    # Lower ERA is better -> LAD (#1) < SEA (#2) < COL (#3)
    era_r = rank_teams_for_metric(df_p, "ERA", higher_is_better=False)
    assert era_r.tolist() == [2.0, 1.0, 3.0]
    # Higher K% is better -> SEA (#1) > LAD (#2) > COL (#3)
    k_r = rank_teams_for_metric(df_p, "K%", higher_is_better=True)
    assert k_r.tolist() == [1.0, 2.0, 3.0]

    pcts = compute_mlb_percentiles(df_p, METRIC_SPECS_PITCHING)
    assert pcts.loc[pcts["team_code"] == "LAD", "ERA"].iloc[0] == pytest.approx(100.0)
    assert pcts.loc[pcts["team_code"] == "COL", "ERA"].iloc[0] == pytest.approx(1.0)
    assert pcts.loc[pcts["team_code"] == "SEA", "K%"].iloc[0] == pytest.approx(100.0)

    luck_p = compute_luck_gap_df(df_p, side="pitching")
    assert luck_p.iloc[0]["team_code"] == "SEA"
    assert luck_p.iloc[0]["bucket"] == "Unlucky / Defense Tax"
    assert luck_p.iloc[0]["gap"] == pytest.approx(0.40, abs=1e-6)
    assert luck_p[luck_p["team_code"] == "LAD"].iloc[0]["bucket"] == "Overperforming / Lucky"
    assert luck_p[luck_p["team_code"] == "COL"].iloc[0]["bucket"] == "Aligned"

    df_h = pd.DataFrame([
        {"team_code": "ATH", "team_name": "Athletics", "wOBA": 0.295, "xwOBA": 0.320},
        {"team_code": "HOU", "team_name": "Houston Astros", "wOBA": 0.338, "xwOBA": 0.318},
    ])
    luck_h = compute_luck_gap_df(df_h, side="hitting")
    assert luck_h.iloc[0]["team_code"] == "ATH"
    assert luck_h.iloc[0]["bucket"] == "Unlucky / BABIP Tax"
    assert luck_h.iloc[1]["bucket"] == "Overperforming / Lucky"


def test_style_badges_and_nearest_neighbor_twins_symmetry():
    pitching_df = pd.DataFrame([
        {"team_code": "SEA", "K%": 26.5, "BB%": 6.2, "CSW%": 30.8, "Whiff%": 27.5, "Hard-Hit%": 35.0, "Barrel%": 6.2},
        {"team_code": "HOU", "K%": 26.1, "BB%": 6.5, "CSW%": 30.4, "Whiff%": 27.2, "Hard-Hit%": 35.5, "Barrel%": 6.5},
        {"team_code": "TEX", "K%": 25.4, "BB%": 10.2, "CSW%": 28.0, "Whiff%": 28.2, "Hard-Hit%": 40.5, "Barrel%": 9.0},
        {"team_code": "COL", "K%": 17.5, "BB%": 9.0, "CSW%": 25.0, "Whiff%": 20.0, "Hard-Hit%": 44.0, "Barrel%": 10.5},
        {"team_code": "CLE", "K%": 21.0, "BB%": 7.4, "CSW%": 28.0, "Whiff%": 22.0, "Hard-Hit%": 34.0, "Barrel%": 5.8},
    ])
    styled_p = compute_team_styles(pitching_df, side="pitching")
    assert len(styled_p) == 5
    for _, r in styled_p.iterrows():
        assert r["twin_1"] != r["team_code"]
        assert r["twin_2"] != r["team_code"]
        assert r["twin_1"] != r["twin_2"]
        assert r["twin_1"] and r["twin_2"]
    assert styled_p[styled_p["team_code"] == "SEA"].iloc[0]["twin_1"] == "HOU"
    assert styled_p[styled_p["team_code"] == "TEX"].iloc[0]["style_badge"] == "Walk-Heavy Power Arms"

    dmat = compute_style_distance_matrix(pitching_df, side="pitching")
    np.testing.assert_allclose(dmat.values, dmat.values.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(dmat.values), 0.0, atol=1e-12)

    hitting_df = pd.DataFrame([
        {"team_code": "NYY", "K%": 21.0, "BB%": 10.8, "Chase%": 24.5, "Barrel%": 11.2, "Hard-Hit%": 45.0, "xwOBA": 0.345},
        {"team_code": "LAD", "K%": 21.2, "BB%": 10.2, "Chase%": 25.0, "Barrel%": 10.8, "Hard-Hit%": 44.2, "xwOBA": 0.342},
        {"team_code": "CLE", "K%": 17.5, "BB%": 7.8, "Chase%": 29.0, "Barrel%": 5.5, "Hard-Hit%": 34.0, "xwOBA": 0.305},
        {"team_code": "ATH", "K%": 26.8, "BB%": 7.2, "Chase%": 32.5, "Barrel%": 10.2, "Hard-Hit%": 42.8, "xwOBA": 0.320},
    ])
    styled_h = compute_team_styles(hitting_df, side="hitting")
    assert styled_h[styled_h["team_code"] == "NYY"].iloc[0]["style_badge"] == "Patient Power"
    assert styled_h[styled_h["team_code"] == "CLE"].iloc[0]["style_badge"] == "Contact Pests"
    assert styled_h[styled_h["team_code"] == "ATH"].iloc[0]["style_badge"] == "Free-Swinging Sluggers"


def test_arsenal_rv_sign_clash_small_sample_and_brief_fallbacks():
    # Wrong-sign pitcher data (positive correlated with higher wOBA) must be flipped
    n = 25
    df_wrong_p = pd.DataFrame({
        "pitches": [200] * n,
        "woba": np.linspace(0.240, 0.420, n),
        "run_value_per_100": np.linspace(-2.0, 2.0, n),
    })
    fixed_p = normalize_arsenal_rv_sign(df_wrong_p, side="pitcher")
    assert fixed_p.iloc[0] > 0 and fixed_p.iloc[-1] < 0

    # Wrong-sign batter data (negative correlated with higher wOBA) must be flipped
    df_wrong_b = pd.DataFrame({
        "pitches": [200] * n,
        "woba": np.linspace(0.240, 0.420, n),
        "run_value_per_100": np.linspace(2.0, -2.0, n),
    })
    fixed_b = normalize_arsenal_rv_sign(df_wrong_b, side="batter")
    assert fixed_b.iloc[0] < 0 and fixed_b.iloc[-1] > 0

    p_ars = pd.DataFrame([
        {"team_code": "SEA", "pitch_name": "Slider", "Pitches": 450, "Usage%": 30.0, "RV/100": 1.4, "Whiff%": 36.0, "wOBA": 0.250},
        {"team_code": "SEA", "pitch_name": "4-Seam Fastball", "Pitches": 600, "Usage%": 40.0, "RV/100": -0.6, "Whiff%": 20.0, "wOBA": 0.340},
        {"team_code": "SEA", "pitch_name": "Split-Finger", "Pitches": 25, "Usage%": 2.0, "RV/100": 4.5, "Whiff%": 50.0, "wOBA": 0.120},
    ])
    h_ars = pd.DataFrame([
        {"team_code": "ATH", "pitch_name": "Slider", "Pitches": 500, "RV/100": -1.1, "Whiff%": 33.0, "wOBA": 0.265},
        {"team_code": "ATH", "pitch_name": "4-Seam Fastball", "Pitches": 900, "RV/100": 1.3, "Whiff%": 19.0, "wOBA": 0.370},
        {"team_code": "ATH", "pitch_name": "Split-Finger", "Pitches": 120, "RV/100": -2.0, "Whiff%": 40.0, "wOBA": 0.210},
    ])
    clash = compute_pitch_type_clash("SEA", "ATH", p_ars, h_ars)
    spl = clash[clash["pitch_name"] == "Split-Finger"].iloc[0]
    assert bool(spl["is_small_sample"]) is True
    assert spl["Pitch Label"].endswith("*")
    assert spl["Call / Verdict"] == "Small Sample (*)"

    sld = clash[clash["pitch_name"] == "Slider"].iloc[0]
    ff = clash[clash["pitch_name"] == "4-Seam Fastball"].iloc[0]
    assert sld["Call / Verdict"] == "🎯 Best Attack"
    assert ff["Call / Verdict"] == "⚠️ Danger Pitch"

    brief = generate_dugout_series_brief(
        pitching_team="SEA", hitting_team="ATH",
        p_row={"style_badge": "Strike-Zone Dominators", "style_twins_label": "HOU & LAD", "ERA": 3.80, "xERA": 3.44, "K%": 25.0, "BB%": 6.8, "Strike%": 65.5},
        h_row={"style_badge": "Free-Swinging Sluggers", "style_twins_label": "TEX & LAA", "wOBA": 0.310, "xwOBA": 0.326, "K%": 25.5, "BB%": 7.5, "Chase%": 32.0},
        p_ranks={}, h_ranks={}, p_mlb_avg={}, h_mlb_avg={}, clash_df=clash,
        p_splits_ctx={"sp": {"ERA": 3.25}, "rp": {"ERA": 4.10}},
        h_splits_ctx={"vr": {"OPS": 0.700}, "vl": {"OPS": 0.775}},
    )
    assert len(brief["bullets"]) == 4
    # Qualified Slider must be #1 Attack Pitch instead of small-sample Split-Finger
    assert "Slider" in brief["bullets"][0]["text"]
    assert "4-Seam Fastball" in brief["bullets"][1]["text"]
    assert "ERA sits `+0.36`" in brief["bullets"][3]["text"]

    # Graceful empty-Savant fallback still generates 4 concise bullets
    brief_empty = generate_dugout_series_brief(
        pitching_team="SEA", hitting_team="ATH",
        p_row={"style_badge": "Balanced Staff", "style_twins_label": "---"},
        h_row={"style_badge": "Balanced Offense", "style_twins_label": "---", "Barrel%": 9.1, "Hard-Hit%": 41.2},
        p_ranks={}, h_ranks={}, p_mlb_avg={}, h_mlb_avg={}, clash_df=pd.DataFrame(),
    )
    assert len(brief_empty["bullets"]) == 4
    assert "unavailable" in brief_empty["bullets"][0]["text"].lower()


def test_no_plotly_express_flush_left_html_and_tooltips():
    for rel in ("src/team_stats.py", "views/team_stats.py"):
        src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "plotly.express", f"Forbidden plotly.express import in {rel}"
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("plotly.express"), f"Forbidden plotly.express import in {rel}"

    css = _tab7_css()
    assert not any(line.startswith("    ") for line in css.splitlines())

    # Smoke-test all Plotly graph_objects chart builders
    df_smoke = pd.DataFrame({
        "team_code": ALL_TEAM_CODES[:5],
        "team_name": [f"Team {c}" for c in ALL_TEAM_CODES[:5]],
        "ERA": [3.4, 3.8, 4.0, 4.3, 4.8],
        "xERA": [3.5, 3.6, 4.2, 4.1, 4.7],
        "K%": [25.0, 23.0, 22.0, 20.5, 19.0],
        "BB%": [6.8, 7.5, 8.2, 8.9, 9.5],
        "style_badge": ["Balanced Staff"] * 5,
    })
    assert _build_ranked_bar_fig(df_smoke, "ERA", METRIC_SPECS_PITCHING, 4.05, ["ATH"], "Pitching").data
    assert _build_quadrant_scatter_fig(df_smoke, "xERA", "ERA", METRIC_SPECS_PITCHING, {"xERA": 4.0, "ERA": 4.0}, ["ATH"], "Pitching").data
    assert _build_luck_dumbbell_fig(compute_luck_gap_df(df_smoke, "pitching"), "pitching", ["ATH"]).data
    assert _build_mirrored_percentile_fig(
        "SEA", "ATH", {"ERA": 3.5, "Opp BA": 0.220}, {"BA": 0.255}, {"Opp BA": 85.0}, {"BA": 70.0}, {"Opp BA": 5.0}, {"BA": 10.0}
    ).data
    assert _build_clash_bar_fig(
        pd.DataFrame([{
            "Pitch Label": "Slider", "Call / Verdict": "🎯 Best Attack", "Matchup Edge": 1.2,
            "Pitcher Usage%": 30.0, "Pitcher RV/100": 1.1, "Pitcher Whiff%": 35.0,
            "Hitter RV/100": -0.9, "Hitter Whiff%": 32.0, "Pitcher Pitches": 400, "Hitter Pitches": 450,
            "is_small_sample": False,
        }]), "SEA", "ATH"
    ).data

    # Every Tab 7 column tooltip resolves cleanly
    for col in [
        "ERA", "WHIP", "IP", "K/9", "BB/9", "HR/9", "K-BB%", "R/G", "RA/G",
        "OPS", "ISO", "Opp BA", "Opp OBP", "Opp SLG", "Opp OPS", "xERA",
        "ERA - xERA", "wOBA - xwOBA", "xSLG", "Sweet-Spot%", "Rank", "Style Badge",
        "Pitcher Usage%", "Pitcher Whiff%", "Hitter RV/100", "Hitter Whiff%",
        "Hitter wOBA", "Call / Verdict", "Matchup Edge",
    ]:
        tip = col_tip(col)
        assert tip and len(tip.strip()) >= 15, f"Missing/short Tab 7 tooltip for {col!r}: {tip!r}"
