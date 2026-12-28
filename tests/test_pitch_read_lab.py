"""Unit tests for additive league re-aggregation, sign conventions, filters, and fallback logic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_league_baselines import build_season_tables
from src.constants import (
    apply_base_filter,
    filter_df_by_role_and_hand,
    fmt_delta_vs_mlb,
    normalize_team_code,
    ui_runners_to_buckets,
)
from src.data_loaders import _load_league_parquet_bundle_impl, enrich_statcast_df
from src.glossary import (
    GLOSSARY_CATEGORIES,
    GLOSSARY_ENTRIES,
    TAKE_TRAP_CALLOUT_MD,
    col_tip,
)
from src.metrics import (
    build_benchmark_tables_from_pitch_df,
    compute_leaderboard_league_avg_row,
    compute_league_pitch_benchmarks_for_opt,
    compute_optimal_pitch_call_v2,
    filter_league_df,
    reaggregate_count_outcomes,
    reaggregate_leaderboard_table,
    reaggregate_sequencing,
    summarize_bip_data,
    summarize_pa_group,
    summarize_pitch_group,
)


def _make_synthetic_raw_statcast(season: int, n_games: int = 2) -> pd.DataFrame:
    rows = []
    p_types = [
        ("4-Seam Fastball", "FF"),
        ("Slider", "SL"),
        ("Changeup", "CH"),
    ]
    woba_map = {
        "strikeout": 0.0,
        "walk": 0.69,
        "hit_by_pitch": 0.72,
        "single": 0.88,
        "double": 1.24,
        "triple": 1.56,
        "home_run": 2.00,
        "field_out": 0.0,
        "grounded_into_double_play": 0.0,
        "sac_fly": 0.0,
    }
    for g in range(n_games):
        game_pk = season * 1000 + g
        gdate = f"{season}-04-0{g + 1}"
        # Two pitchers per home team (SP in inn 1-2, RP in inn 3)
        for ab in range(1, 13):
            inn = 1 if ab <= 4 else (2 if ab <= 8 else 3)
            pitcher_id = 1001 if inn <= 2 else 1002
            pitcher_name = "Gilbert, Logan" if inn <= 2 else "Munoz, Andres"
            p_throws = "R" if inn <= 2 else ("L" if g % 2 == 1 else "R")
            stand = "R" if ab % 2 == 0 else "L"
            on_1b = 50001.0 if ab % 4 == 1 else np.nan
            on_2b = 50002.0 if ab % 4 == 2 else np.nan
            on_3b = 50003.0 if ab % 4 == 3 else np.nan

            # 2 pitches per AB ending in a realistic mix of events
            events_cycle = [
                "strikeout", "single", "field_out", "walk", "double", "home_run",
                "hit_by_pitch", "sac_fly", "grounded_into_double_play", "triple", "field_out", "strikeout",
            ]
            end_ev = events_cycle[(ab - 1) % len(events_cycle)]
            for pn in (1, 2):
                p_name, p_code = p_types[(ab + pn) % len(p_types)]
                is_end = pn == 2
                woba_val = np.nan
                woba_den = 0.0
                xwoba = np.nan
                xslg = np.nan
                if not is_end:
                    if ab % 3 == 0:
                        desc = "foul"
                        dre = -0.02
                    elif ab % 2 == 0:
                        desc = "swinging_strike"
                        dre = -0.05
                    else:
                        desc = "called_strike" if ab % 5 != 1 else "ball"
                        dre = -0.03 if desc == "called_strike" else 0.04
                    ev = np.nan
                    ls = np.nan
                    la = np.nan
                    lsa = np.nan
                    xba = np.nan
                    bb_type = np.nan
                else:
                    woba_val = woba_map.get(end_ev, 0.0)
                    woba_den = 1.0
                    if end_ev == "strikeout":
                        desc = "swinging_strike"
                        ls = la = lsa = xba = np.nan
                        bb_type = np.nan
                        dre = -0.25
                    elif end_ev == "walk":
                        desc = "ball"
                        ls = la = lsa = xba = np.nan
                        bb_type = np.nan
                        dre = 0.30
                    elif end_ev == "hit_by_pitch":
                        desc = "hit_by_pitch"
                        ls = la = lsa = xba = np.nan
                        bb_type = np.nan
                        dre = 0.32
                    else:
                        desc = "hit_into_play"
                        ls = 98.5 if end_ev in ("double", "home_run", "triple") else (84.0 if end_ev == "field_out" else 92.0)
                        la = 26.0 if end_ev == "home_run" else (12.0 if end_ev == "single" else 4.0)
                        lsa = 6.0 if end_ev == "home_run" else 3.0
                        xba = 0.85 if end_ev == "home_run" else (0.21 if end_ev == "field_out" else 0.55)
                        xwoba = 1.65 if end_ev == "home_run" else (0.19 if end_ev in ("field_out", "grounded_into_double_play") else 0.62)
                        xslg = 2.60 if end_ev == "home_run" else (0.25 if end_ev == "field_out" else 0.90)
                        bb_type = "fly_ball" if end_ev in ("home_run", "sac_fly") else ("line_drive" if end_ev == "double" else "ground_ball")
                        dre = 1.40 if end_ev == "home_run" else (-0.22 if end_ev in ("field_out", "grounded_into_double_play") else 0.45)

                rows.append({
                    "game_date": gdate,
                    "game_year": season,
                    "game_type": "R",
                    "game_pk": game_pk,
                    "at_bat_number": ab,
                    "pitch_number": pn,
                    "pitch_name": p_name,
                    "pitch_type": p_code,
                    "player_name": pitcher_name,
                    "pitcher": pitcher_id,
                    "batter": 2000 + ab,
                    "stand": stand,
                    "p_throws": p_throws,
                    "balls": 0 if pn == 1 else (1 if ab % 3 == 0 else 0),
                    "strikes": 0 if pn == 1 else (1 if ab % 2 == 0 else 2),
                    "outs_when_up": (ab - 1) % 3,
                    "on_1b": on_1b,
                    "on_2b": on_2b,
                    "on_3b": on_3b,
                    "inning": inn,
                    "inning_topbot": "Top",
                    "home_team": "OAK" if season == 2024 else "ATH",
                    "away_team": "SEA",
                    "description": desc,
                    "events": ev if not is_end else end_ev,
                    "delta_run_exp": dre,
                    "plate_x": -0.2 if pn == 1 else 0.35,
                    "plate_z": 3.1 if pn == 1 else 1.9,
                    "sz_top": 3.5,
                    "sz_bot": 1.5,
                    "launch_speed": ls,
                    "launch_angle": la,
                    "estimated_ba_using_speedangle": xba,
                    "estimated_woba_using_speedangle": xwoba,
                    "estimated_slg_using_speedangle": xslg,
                    "woba_value": woba_val,
                    "woba_denom": woba_den,
                    "launch_speed_angle": lsa,
                    "bb_type": bb_type,
                })
    return pd.DataFrame(rows)


def test_oak_ath_normalization_and_role_filter_bugfix():
    assert normalize_team_code("OAK") == "ATH"
    assert normalize_team_code("SEA") == "SEA"

    raw = _make_synthetic_raw_statcast(2024, n_games=1)
    enriched = enrich_statcast_df(raw)
    assert (enriched["pitching_team"] == "ATH").all()

    # Verify plural sidebar dropdown labels match enriched rows (fixes old bug!)
    sp_only = filter_df_by_role_and_hand(enriched, staff_role_filter="Starters (SP)", staff_hand_filter="All")
    rp_only = filter_df_by_role_and_hand(enriched, staff_role_filter="Relievers (RP)", staff_hand_filter="All")
    assert len(sp_only) > 0
    assert len(rp_only) > 0
    assert len(sp_only) + len(rp_only) == len(enriched)
    assert (sp_only["role_code"] == "SP").all()
    assert (rp_only["role_code"] == "RP").all()


@pytest.mark.parametrize("runners", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"])
def test_exact_additive_reaggregation_matches_pitch_level(runners: str):
    raw_2025 = _make_synthetic_raw_statcast(2025, n_games=2)
    raw_2026 = _make_synthetic_raw_statcast(2026, n_games=2)
    en_2025 = enrich_statcast_df(raw_2025)
    en_2026 = enrich_statcast_df(raw_2026)
    combined = pd.concat([en_2025, en_2026], ignore_index=True)

    t_2025 = build_season_tables(en_2025, season=2025, sample_per_season=100)
    t_2026 = build_season_tables(en_2026, season=2026, sample_per_season=100)
    co_all = pd.concat([t_2025["count_outcomes"], t_2026["count_outcomes"]], ignore_index=True)
    seq_all = pd.concat([t_2025["sequencing"], t_2026["sequencing"]], ignore_index=True)
    team_all = pd.concat([t_2025["team_staff_summary"], t_2026["team_staff_summary"]], ignore_index=True)

    # Filter both pitch-level and pre-aggregated tables identically
    p_filt = apply_base_filter(combined, runners)
    p_filt = filter_df_by_role_and_hand(p_filt, staff_role_filter="Starters (SP)", staff_hand_filter="RHP (R)")
    pa_expected = summarize_pa_group(p_filt[p_filt["is_pa_end"]])
    bip_expected = summarize_bip_data(p_filt)

    co_filt = filter_league_df(
        co_all,
        staff_role_filter="Starters (SP)",
        staff_hand_filter="RHP (R)",
        runners=runners,
    )
    co_actual = reaggregate_count_outcomes(co_filt)

    assert co_actual["PA"] == pa_expected["PA"]
    assert co_actual["AB"] == pa_expected["AB"]
    assert co_actual["Hits"] == pa_expected["Hits"]
    assert co_actual["K"] == pa_expected["K"]
    assert co_actual["BB"] == pa_expected["BB"]
    assert co_actual["HBP"] == pa_expected["HBP"]
    assert co_actual["Outs"] == pa_expected["Outs"]
    if pd.notna(pa_expected["BA"]):
        assert co_actual["BA"] == pytest.approx(pa_expected["BA"], rel=1e-6)
        assert co_actual["OBP"] == pytest.approx(pa_expected["OBP"], rel=1e-6)
        assert co_actual["SLG"] == pytest.approx(pa_expected["SLG"], rel=1e-6)

    # Whiff%, CSW%, and RV100 check
    if len(p_filt) > 0:
        sw = int(p_filt["is_swing"].sum())
        wh = int(p_filt["is_whiff"].sum())
        if sw > 0:
            assert co_actual["Whiff%"] == pytest.approx(wh / sw, rel=1e-6)
        assert co_actual["CSW%"] == pytest.approx(float(p_filt["is_csw"].mean()), rel=1e-6)
        assert co_actual["RV100"] == pytest.approx(float(p_filt["pitcher_rv"].mean() * 100.0), rel=1e-5)

    # Sequencing BIP exit-data check
    seq_filt = filter_league_df(
        seq_all,
        staff_role_filter="Starters (SP)",
        staff_hand_filter="RHP (R)",
        runners=runners,
    )
    seq_overall, _ = reaggregate_sequencing(seq_filt)
    assert seq_overall["BIP"] == bip_expected["BIP"]
    if pd.notna(bip_expected["Avg_EV"]):
        assert seq_overall["Avg_EV"] == pytest.approx(bip_expected["Avg_EV"], rel=1e-5)
        assert seq_overall["Max_EV"] == pytest.approx(bip_expected["Max_EV"], rel=1e-5)
        assert seq_overall["Avg_LA"] == pytest.approx(bip_expected["Avg_LA"], rel=1e-5)
        assert seq_overall["HardHit%"] == pytest.approx(bip_expected["HardHit%"], rel=1e-6)
        assert seq_overall["Barrel%"] == pytest.approx(bip_expected["Barrel%"], rel=1e-6)
        assert seq_overall["BIP_xBA"] == pytest.approx(bip_expected["BIP_xBA"], rel=1e-5)
        assert seq_overall["GB%"] == pytest.approx(bip_expected["GB%"], rel=1e-6)
        assert seq_overall["LD%"] == pytest.approx(bip_expected["LD%"], rel=1e-6)

    # Leaderboard primary pitch & team row check
    lb_tbl = reaggregate_leaderboard_table(team_all, entity_col="pitching_team", min_pitches=1)
    assert not lb_tbl.empty
    assert lb_tbl["Pitches"].sum() == len(combined)
    avg_row = compute_leaderboard_league_avg_row(team_all, is_team_mode=True)
    assert avg_row is not None
    assert avg_row["Team"] == "⚾ MLB LEAGUE AVG"
    assert avg_row["Pitches"] == len(combined)
    # Disjoint base buckets cover entire space with zero overlap
    assert set(ui_runners_to_buckets("Bases Empty")).isdisjoint(ui_runners_to_buckets("Runners On"))


def test_sign_conventions_and_delta_colors():
    # Positive pitcher_rv = runs saved (negative delta_run_exp)
    raw = _make_synthetic_raw_statcast(2026, n_games=1)
    raw["delta_run_exp"] = -0.35
    enriched = enrich_statcast_df(raw)
    assert np.allclose(enriched["pitcher_rv"], 0.35)

    # Negative batter RV/100 => positive matchup edge for pitcher
    mock_bundle = {
        "league_stats": {"chase_mean": 28.0, "chase_std": 5.0, "whiff_mean": 24.0, "whiff_std": 5.0},
        "fam_agg": pd.DataFrame([
            {"player_id": 999, "pitch_family": "Fastball", "pitches": 300, "batter_rv100": 4.0, "whiff_percent": 15.0},
            {"player_id": 999, "pitch_family": "Breaking", "pitches": 300, "batter_rv100": -4.0, "whiff_percent": 38.0},
            {"player_id": 999, "pitch_family": "Offspeed", "pitches": 300, "batter_rv100": 0.0, "whiff_percent": 25.0},
        ]),
        "ars_agg": pd.DataFrame([
            {"player_id": 999, "pitch_name": "4-Seam Fastball", "pitches": 250, "batter_rv100": 4.0, "whiff_percent": 15.0},
            {"player_id": 999, "pitch_name": "Slider", "pitches": 250, "batter_rv100": -4.0, "whiff_percent": 38.0},
        ]),
    }
    b_row = pd.Series({"player_id": 999, "oz_swing_percent": 28.0, "whiff_percent": 24.0})
    opt_res = compute_optimal_pitch_call_v2(
        df=enriched,
        batter_hand="All",
        balls=1,
        strikes=2,
        runners="Any",
        matchup_mode="Specific MLB Hitter",
        selected_batter_row=b_row,
        selected_archetype=None,
        statcast_bundle=mock_bundle,
    )
    ff_edge = float(opt_res.loc[opt_res["Pitch"] == "4-Seam Fastball", "Matchup Edge"].iloc[0])
    sl_edge = float(opt_res.loc[opt_res["Pitch"] == "Slider", "Matchup Edge"].iloc[0])
    assert ff_edge < 0  # batter crushes FF => bad for pitcher
    assert sl_edge > 0  # batter struggles vs SL => good for pitcher

    # Delta color semantics + dynamic bench_label
    wh_d, wh_c = fmt_delta_vs_mlb(0.30, 0.25, kind="pct", higher_is_better=True)
    assert wh_d == "+5.0% vs. MLB Avg (25.0%)" and wh_c == "normal"

    ba_d, ba_c = fmt_delta_vs_mlb(0.215, 0.243, kind="avg", higher_is_better=False, bench_label="LAD Staff")
    assert ba_d == "-0.028 vs. LAD Staff (.243)" and ba_c == "inverse"


def test_full_league_fallback_behavior(tmp_path: Path):
    # Missing directory => graceful fallback (has_data=False)
    missing = _load_league_parquet_bundle_impl((2026,), data_dir=tmp_path / "does_not_exist")
    assert missing["has_data"] is False
    assert missing["all_built_seasons"] == []
    assert missing["missing_seasons"] == [2026]
    assert len(missing["missing_files"]) == 5

    # Partial seasons => only 2026 built, requesting (2025, 2026)
    en_2026 = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=1))
    tables = build_season_tables(en_2026, season=2026, sample_per_season=50)
    from scripts.build_league_baselines import merge_and_write_parquet

    merge_and_write_parquet({k: [v] for k, v in tables.items()}, [2026], tmp_path, overwrite_all=True)

    partial = _load_league_parquet_bundle_impl((2025, 2026), data_dir=tmp_path)
    assert partial["has_data"] is True
    assert partial["available_seasons"] == [2026]
    assert partial["missing_seasons"] == [2025]
    assert partial["all_built_seasons"] == [2026]

    # Requesting only unbuilt season => has_data=False, still lists 2026 as built
    unbuilt = _load_league_parquet_bundle_impl((2024,), data_dir=tmp_path)
    assert unbuilt["has_data"] is False
    assert unbuilt["all_built_seasons"] == [2026]
    assert unbuilt["missing_seasons"] == [2024]


def test_specific_team_benchmark_bundle():
    en_2026 = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=2))
    bench = build_benchmark_tables_from_pitch_df(en_2026)
    assert bench["has_data"] is True
    assert bench["is_team_benchmark"] is True
    assert int(bench["count_outcomes"]["pitches"].sum()) == len(en_2026)
    assert int(bench["sequencing"]["pitches"].sum()) == len(en_2026)
    assert int(bench["team_staff_summary"]["pitches"].sum()) == len(en_2026)

    # Exact pinned team benchmark row label
    pinned_team = compute_leaderboard_league_avg_row(
        bench["team_staff_summary"],
        is_team_mode=True,
        pinned_label="⚾ LAD STAFF AVG",
        pinned_team_code="LAD",
    )
    assert pinned_team is not None
    assert pinned_team["Team"] == "⚾ LAD STAFF AVG"
    assert pinned_team["Pitches"] == len(en_2026)

    pinned_pit = compute_leaderboard_league_avg_row(
        bench["team_staff_summary"],
        is_team_mode=False,
        pinned_label="⚾ LAD STAFF AVG",
        pinned_team_code="LAD",
    )
    assert pinned_pit["Pitcher"] == "⚾ LAD STAFF AVG"
    assert pinned_pit["Team"] == "LAD"

    # Sparse single-team count fallback returns populated pitch benchmarks
    opt_b = compute_league_pitch_benchmarks_for_opt(
        bench["count_outcomes"],
        batter_hand="R",
        balls=3,
        strikes=0,
        runners="RISP (2nd/3rd)",
    )
    assert not opt_b.empty
    assert {"Pitch", "MLB xRV/100", "MLB RV/100", "MLB In-Play%", "MLB CSW%", "MLB Whiff%", "MLB Usage%"}.issubset(opt_b.columns)


def test_ninety_percent_take_500_ba_trap_scenario():
    """90% takes (65 CS, 25 balls), 10 swings (4 whiffs, 4 fouls, 1 bloop 1B, 1 weak out) => BA=.500, xRV/100 > +1.5."""
    specs = (
        [("called_strike", np.nan, -0.04, np.nan, 0.0, np.nan)] * 65
        + [("ball", np.nan, 0.03, np.nan, 0.0, np.nan)] * 25
        + [("swinging_strike", np.nan, -0.05, np.nan, 0.0, np.nan)] * 4
        + [("foul", np.nan, -0.03, np.nan, 0.0, np.nan)] * 4
        + [("hit_into_play", "single", 0.45, 0.88, 1.0, 0.14)] * 1  # lucky bloop single
        + [("hit_into_play", "field_out", -0.25, 0.00, 1.0, 0.10)] * 1  # weak groundout
    )
    assert len(specs) == 100
    rows = []
    for idx, (desc, ev, dre, wval, wden, xwcon) in enumerate(specs, start=1):
        rows.append({
            "game_date": "2026-05-01",
            "game_year": 2026,
            "game_type": "R",
            "game_pk": 999999,
            "at_bat_number": idx,
            "pitch_number": 1,
            "pitch_name": "Cutter",
            "pitch_type": "FC",
            "player_name": "Test, Ace",
            "pitcher": 777777,
            "batter": 888000 + idx,
            "stand": "R",
            "p_throws": "R",
            "balls": 0,
            "strikes": 0,
            "outs_when_up": 0,
            "on_1b": np.nan,
            "on_2b": np.nan,
            "on_3b": np.nan,
            "inning": 1,
            "inning_topbot": "Top",
            "home_team": "SEA",
            "away_team": "HOU",
            "description": desc,
            "events": ev,
            "delta_run_exp": dre,
            "plate_x": 0.72,
            "plate_z": 2.4,
            "sz_top": 3.5,
            "sz_bot": 1.5,
            "launch_speed": 69.0 if desc == "hit_into_play" else np.nan,
            "launch_angle": 24.0 if ev == "single" else (2.0 if ev == "field_out" else np.nan),
            "estimated_ba_using_speedangle": 0.15 if desc == "hit_into_play" else np.nan,
            "estimated_woba_using_speedangle": xwcon,
            "estimated_slg_using_speedangle": 0.16 if desc == "hit_into_play" else np.nan,
            "woba_value": wval,
            "woba_denom": wden,
            "launch_speed_angle": 2.0 if desc == "hit_into_play" else np.nan,
            "bb_type": "fly_ball" if ev == "single" else ("ground_ball" if ev == "field_out" else np.nan),
        })

    en = enrich_statcast_df(pd.DataFrame(rows))
    live = summarize_pitch_group(en)
    tables = build_season_tables(en, season=2026, sample_per_season=50)
    co_agg = reaggregate_count_outcomes(tables["count_outcomes"])

    for label, stats in (("live", live), ("parquet", co_agg)):
        assert stats["BA"] == pytest.approx(0.500, abs=1e-6), label
        assert stats["Take%"] == pytest.approx(0.90, abs=1e-6), label
        assert stats["CS%"] == pytest.approx(0.65, abs=1e-6), label
        assert stats["Ball%"] == pytest.approx(0.25, abs=1e-6), label
        assert stats["Swing%"] == pytest.approx(0.10, abs=1e-6), label
        assert stats["In-Play%"] == pytest.approx(0.02, abs=1e-6), label
        assert stats["xRV/100"] > 1.5, f"{label}: expected xRV/100 > +1.5, got {stats['xRV/100']}"
        assert stats["xRV/100"] > stats["RV/100"], f"{label}: xRV/100 should exceed raw bloop-dragged RV/100"


def test_funnel_invariants_and_multi_season_reaggregation():
    en_2024 = enrich_statcast_df(_make_synthetic_raw_statcast(2024, n_games=7))
    en_2025 = enrich_statcast_df(_make_synthetic_raw_statcast(2025, n_games=7))
    en_2026 = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=7))
    combined = pd.concat([en_2024, en_2025, en_2026], ignore_index=True)

    # Pitch-level invariants
    live = summarize_pitch_group(combined)
    assert live["Take%"] + live["Swing%"] == pytest.approx(1.0, abs=1e-6)
    assert live["CS%"] + live["Ball%"] == pytest.approx(live["Take%"], abs=1e-6)
    assert live["In-Play%"] == pytest.approx(live["BIP"] / live["Pitches"], abs=1e-6)

    # Multi-season Parquet tables + exact parity across all 4 additive tables & benchmark builder
    per_season = [build_season_tables(df_s, season=yr, sample_per_season=50) for yr, df_s in ((2024, en_2024), (2025, en_2025), (2026, en_2026))]
    co_all = pd.concat([t["count_outcomes"] for t in per_season], ignore_index=True)
    seq_all = pd.concat([t["sequencing"] for t in per_season], ignore_index=True)
    team_all = pd.concat([t["team_staff_summary"] for t in per_season], ignore_index=True)
    pit_all = pd.concat([t["pitcher_leaderboard"] for t in per_season], ignore_index=True)
    bench = build_benchmark_tables_from_pitch_df(combined)

    co_stats = reaggregate_count_outcomes(co_all)
    seq_stats, _ = reaggregate_sequencing(seq_all)
    lb_avg = compute_leaderboard_league_avg_row(team_all, is_team_mode=True)
    pit_tbl = reaggregate_leaderboard_table(pit_all, entity_col="pitcher", min_pitches=1)
    bench_co = reaggregate_count_outcomes(bench["count_outcomes"])

    assert not pit_tbl.empty
    assert pit_tbl["Pitches"].sum() == len(combined)
    assert {"xwOBA", "xRV/100", "In-Play%", "BA", "OBP", "wOBA", "xwOBAcon"}.issubset(pit_tbl.columns)

    for metric in ("BA", "OBP", "SLG", "Take%", "CS%", "Ball%", "Swing%", "In-Play%", "xBA", "wOBA", "xwOBA", "xwOBAcon", "RV/100", "xRV/100"):
        assert co_stats[metric] == pytest.approx(live[metric], rel=1e-5, abs=1e-5), f"co {metric}"
        assert seq_stats[metric] == pytest.approx(live[metric], rel=1e-5, abs=1e-5), f"seq {metric}"
        assert lb_avg[metric] == pytest.approx(live[metric], rel=1e-5, abs=1e-5), f"team_lb {metric}"
        assert bench_co[metric] == pytest.approx(live[metric], rel=1e-5, abs=1e-5), f"bench_co {metric}"


def test_glossary_coverage_and_tooltips():
    assert len(GLOSSARY_CATEGORIES) == 5
    cats_present = {e["category"] for e in GLOSSARY_ENTRIES}
    assert cats_present == set(GLOSSARY_CATEGORIES)
    assert ".500" in TAKE_TRAP_CALLOUT_MD and "90%" in TAKE_TRAP_CALLOUT_MD and "xRV/100" in TAKE_TRAP_CALLOUT_MD

    required_headers = [
        "Take%", "CS%", "Ball%", "Swing%", "Whiff%", "Foul%", "CSW%", "In-Play%",
        "Chase%", "Z-Whiff%", "K%", "BB%", "BIP", "Avg EV", "Max EV", "Avg LA",
        "Hard-Hit%", "Barrel%", "GB%", "LD%", "BA", "OBP", "SLG", "wOBA", "xwOBA",
        "xwOBAcon", "xBA", "BIP xBA", "RV/100", "xRV/100", "Runs Saved/100",
        "TTO", "Optimal Mix %", "Matchup Edge", "Best Target", "Log-Loss",
        "Pitches", "PA", "AB", "Hits", "Outs", "K", "BB", "HBP", "HR",
        "LAD Staff xRV/100", "LAD Staff In-Play%", "xRV/100 vs. MLB Avg", "BA vs. MLB Avg",
        "Usage vs. MLB Avg", "Whiff vs. MLB Avg",
    ]
    for h in required_headers:
        tip = col_tip(h)
        assert tip and len(tip.strip()) >= 15, f"Missing or too-short tooltip for {h!r}: {tip!r}"
