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
    STAT_HELP,
    TAKE_TRAP_CALLOUT_MD,
    build_column_config,
    col_tip,
)
from src.outcome_story import (
    TAB1_VIEWS,
    TAB2_DRILL_VIEWS,
    build_outcome_story_figure,
    build_pitch_story_table,
    build_pitch_table_column_config,
    compute_outcome_story_buckets,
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


def test_outcome_story_six_buckets_sum_to_100_and_graceful_degradation():
    """6 mutually exclusive outcome buckets sum to exactly 100.0% per pitch type and degrade cleanly without hard_hit_n."""
    # Mix includes <95 mph BIP, 95+ mph BIP, untracked NaN-EV BIP, foul_tip, foul_bunt, blocked_ball, HBP, called_strike
    specs = [
        ("called_strike", np.nan, np.nan),
        ("called_strike", np.nan, np.nan),
        ("swinging_strike", np.nan, np.nan),
        ("foul_tip", np.nan, np.nan),
        ("missed_bunt", np.nan, np.nan),
        ("foul", np.nan, np.nan),
        ("foul_bunt", np.nan, np.nan),
        ("hit_into_play", "single", 82.0),    # Weak Contact (<95 mph)
        ("hit_into_play", "field_out", np.nan),  # Untracked BIP -> Weak Contact bucket
        ("hit_into_play", "double", 101.4),   # Hard Contact (95+ mph)
        ("ball", np.nan, np.nan),
        ("blocked_ball", np.nan, np.nan),
        ("hit_by_pitch", "hit_by_pitch", np.nan),
    ]
    rows = []
    for p_name, p_code in (("4-Seam Fastball", "FF"), ("Slider", "SL")):
        for idx, (desc, ev, ls) in enumerate(specs, start=1):
            rows.append({
                "game_date": "2026-05-10",
                "game_year": 2026,
                "game_type": "R",
                "game_pk": 555001,
                "at_bat_number": idx + (0 if p_code == "FF" else 100),
                "pitch_number": 1,
                "pitch_name": p_name,
                "pitch_type": p_code,
                "player_name": "Ace, Test",
                "pitcher": 123456,
                "batter": 654321,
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
                "away_team": "LAD",
                "description": desc,
                "events": ev,
                "delta_run_exp": 0.0,
                "plate_x": 0.1,
                "plate_z": 2.5,
                "sz_top": 3.5,
                "sz_bot": 1.5,
                "launch_speed": ls,
                "launch_angle": 15.0 if desc == "hit_into_play" and pd.notna(ls) else np.nan,
                "estimated_ba_using_speedangle": 0.30 if desc == "hit_into_play" else np.nan,
                "estimated_woba_using_speedangle": 0.35 if desc == "hit_into_play" else np.nan,
                "woba_value": 0.0,
                "woba_denom": 1.0 if pd.notna(ev) else 0.0,
                "launch_speed_angle": 3.0 if desc == "hit_into_play" else np.nan,
                "bb_type": "ground_ball" if desc == "hit_into_play" else np.nan,
            })

    en = enrich_statcast_df(pd.DataFrame(rows))
    by_pitch = []
    for p_name, grp in en.groupby("pitch_name", observed=True):
        pg = summarize_pitch_group(grp)
        pg["Pitch Type"] = p_name
        pg["Usage%"] = len(grp) / len(en) * 100.0
        by_pitch.append(pg)
    bp_df = pd.DataFrame(by_pitch)

    story_df, degraded = compute_outcome_story_buckets(bp_df)
    assert degraded is False
    for _, row in story_df.iterrows():
        pct_sum = (
            row["called_strike_pct"]
            + row["whiff_pct"]
            + row["foul_pct"]
            + row["weak_contact_pct"]
            + row["hard_contact_pct"]
            + row["ball_hbp_pct"]
        )
        assert pct_sum == pytest.approx(100.0, abs=1e-4)
        assert row["called_strike_n"] == 2
        assert row["whiff_n"] == 3  # swinging_strike + foul_tip + missed_bunt
        assert row["foul_n"] == 2   # foul + foul_bunt
        assert row["weak_contact_n"] == 2  # 82.0 mph + NaN EV untracked
        assert row["hard_contact_n"] == 1  # 101.4 mph
        assert row["ball_hbp_n"] == 3      # ball + blocked_ball + hit_by_pitch

    fig, fig_deg = build_outcome_story_figure(bp_df)
    assert fig_deg is False
    assert len(fig.data) == 6

    # Real league_sequencing.parquet check
    real_bundle = _load_league_parquet_bundle_impl((2026,))
    if real_bundle["has_data"]:
        _, real_bp = reaggregate_sequencing(filter_league_df(real_bundle["sequencing"], balls=1, strikes=2))
        real_story, real_deg = compute_outcome_story_buckets(real_bp)
        assert real_deg is False
        for _, r in real_story.iterrows():
            s = (
                r["called_strike_pct"]
                + r["whiff_pct"]
                + r["foul_pct"]
                + r["weak_contact_pct"]
                + r["hard_contact_pct"]
                + r["ball_hbp_pct"]
            )
            assert s == pytest.approx(100.0, abs=1e-4)

        # Graceful degradation on real league_count_outcomes.parquet (missing hard_hit_n)
        co_sub = filter_league_df(real_bundle["count_outcomes"], count_str="1-2")
        co_rows = []
        co_tot = int(co_sub["pitches"].sum())
        for p_name, grp in co_sub.groupby("pitch_name", observed=True):
            agg_p = reaggregate_count_outcomes(grp)
            agg_p["Pitch Type"] = p_name
            agg_p["Usage%"] = agg_p["Pitches"] / co_tot * 100.0
            co_rows.append(agg_p)
        co_bp = pd.DataFrame(co_rows)
        co_story, co_deg = compute_outcome_story_buckets(co_bp)
        assert co_deg is True
        for _, r in co_story.iterrows():
            s = (
                r["called_strike_pct"]
                + r["whiff_pct"]
                + r["foul_pct"]
                + r["weak_contact_pct"]
                + r["hard_contact_pct"]
                + r["ball_hbp_pct"]
            )
            assert s == pytest.approx(100.0, abs=1e-4)
        co_fig, co_fig_deg = build_outcome_story_figure(co_bp)
        assert co_fig_deg is True
        assert len(co_fig.data) == 5

    # Graceful degradation when called_strikes, fouls, balls_thrown, and hard_hit_n are all stripped
    stripped_seq = pd.DataFrame([{
        "pitch_name": "4-Seam Fastball",
        "pitches": 100,
        "swings": 48,
        "whiffs": 14,
        "csw": 31,
        "bip": 18,
    }])
    _, stripped_bp = reaggregate_sequencing(stripped_seq)
    st_story, st_deg = compute_outcome_story_buckets(stripped_bp)
    assert st_deg is True
    r0 = st_story.iloc[0]
    assert (
        r0["called_strike_pct"]
        + r0["whiff_pct"]
        + r0["foul_pct"]
        + r0["weak_contact_pct"]
        + r0["hard_contact_pct"]
        + r0["ball_hbp_pct"]
    ) == pytest.approx(100.0, abs=1e-4)


def test_strike_swing_whiff_inplay_math_definitions():
    """Strike%, Swing%, Whiff/Swing%, Whiff% (All), and In-Play% match raw Statcast descriptions."""
    en = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=4))
    pg = summarize_pitch_group(en)
    n = len(en)

    cs = int((en["description"] == "called_strike").sum())
    wh = int(en["is_whiff"].sum())
    fl = int(en["is_foul"].sum())
    bip = int((en["description"] == "hit_into_play").sum())
    sw = int(en["is_swing"].sum())
    balls = int(en["is_ball"].sum())

    assert pg["Strike%"] == pytest.approx((cs + wh + fl + bip) / n, abs=1e-6)
    assert pg["Strike%"] == pytest.approx(1.0 - (balls / n), abs=1e-6)
    assert pg["Swing%"] == pytest.approx(sw / n, abs=1e-6)
    assert pg["Whiff/Swing%"] == pytest.approx(wh / sw, abs=1e-6)
    assert pg["Whiff% (All)"] == pytest.approx(wh / n, abs=1e-6)
    assert pg["In-Play%"] == pytest.approx(bip / n, abs=1e-6)
    assert (
        pg["Ball%"] + pg["Called Strike%"] + pg["Whiff% (All)"] + pg["Foul%"] + pg["In-Play%"]
    ) == pytest.approx(1.0, abs=1e-6)


def test_every_column_across_all_views_has_tooltip_in_build_column_config():
    """Every column in every Tab 1, Tab 2, Tab 3, and Tab 5 table resolves to a non-empty help tooltip."""
    en = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=3))
    rows = []
    for p_name, grp in en.groupby("pitch_name", observed=True):
        pg = summarize_pitch_group(grp)
        pg["Pitch Type"] = p_name
        pg["Usage%"] = len(grp) / len(en) * 100.0
        rows.append(pg)
    bp_df = pd.DataFrame(rows)

    all_column_sets = []
    for view in TAB1_VIEWS:
        for show_diff in (False, True):
            df_v, _, _ = build_pitch_story_table(bp_df, view, bench_by_pitch_df=bp_df if show_diff else None, show_diff=show_diff)
            all_column_sets.append((f"Tab1:{view}:diff={show_diff}", list(df_v.columns)))
    for view in TAB2_DRILL_VIEWS:
        for cnt in ("0-0", "1-2"):
            for show_diff in (False, True):
                df_v, _, _ = build_pitch_story_table(bp_df, view, bench_by_pitch_df=bp_df if show_diff else None, show_diff=show_diff, count_str=cnt)
                all_column_sets.append((f"Tab2:{view}:{cnt}:diff={show_diff}", list(df_v.columns)))

    all_column_sets.extend([
        ("Tab2:Main", ["Count", "PA", "AB", "Hits", "Outs", "K", "BB", "HBP", "HR", "BA", "OBP", "SLG", "K%", "BB%", "Top Put-Away Pitch"]),
        ("Tab2:Funnel:Pitches", ["Count", "Pitches", "4-Seam Fastball", "Slider", "Changeup"]),
        ("Tab2:Funnel:PAs", ["Count", "PAs", "4-Seam Fastball", "Slider", "Changeup"]),
        ("Tab3:Opt", ["Pitch", "Optimal Mix %", "Actual Usage %", "Gap", "Pitcher xRV/100", "Pitcher RV/100", "LAD Staff xRV/100", "xRV/100 Edge vs. LAD Staff", "CSW%", "LAD Staff CSW%", "Whiff%", "LAD Staff Whiff%", "In-Play%", "Ending BA", "Hitter vs Pitch (RV/100)", "Matchup Edge", "Best Target", "Hitter Pitches", "Hitter Whiff%"]),
        ("Tab3:Archetypes", ["Archetype", "Hitters", "Chase%", "Whiff%", "Z-Whiff%", "BB%", "Barrel%", "xwOBA", "vs FB (RV/100)", "vs Brk (RV/100)", "vs Off (RV/100)", "Example MLB Hitters"]),
        ("Tab5:Team", ["Team", "Pitches", "PA", "BA", "OBP", "xwOBA", "K%", "BB%", "Whiff%", "CSW%", "Avg EV (mph)", "Hard-Hit%", "Barrel%", "Runs Saved/100", "xRV/100", "Primary Pitch"]),
        ("Tab5:Pitcher", ["Pitcher", "Team", "Role", "Throws", "Pitches", "PA", "BA", "OBP", "xwOBA", "K%", "BB%", "Whiff%", "CSW%", "Avg EV (mph)", "Hard-Hit%", "Barrel%", "Runs Saved/100", "xRV/100", "Primary Pitch"]),
    ])

    for ctx, cols in all_column_sets:
        cfg = build_column_config(cols)
        for col in cols:
            assert col in cfg, f"{ctx}: missing column_config entry for {col!r}"
            help_txt = cfg[col].get("help") if isinstance(cfg[col], dict) else None
            assert help_txt and len(str(help_txt).strip()) >= 15, f"{ctx}: empty/short tooltip for {col!r}: {help_txt!r}"
        if ctx.startswith(("Tab1:", "Tab2:Pitch Story", "Tab2:100%", "Tab2:Contact", "Tab2:PA-Ending")):
            show_d = "diff=True" in ctx
            pcfg = build_pitch_table_column_config(cols, show_diff=show_d)
            for col in cols:
                assert col in pcfg, f"{ctx}: missing pitch_table column_config entry for {col!r}"
                p_help = pcfg[col].get("help") if isinstance(pcfg[col], dict) else None
                assert p_help and len(str(p_help).strip()) >= 15, f"{ctx}: empty/short pitch_table tooltip for {col!r}: {p_help!r}"

    # Ensure Thrown % / Usage % no longer carry the wrong Optimal Mix recommendation tooltip
    assert "optimal" not in STAT_HELP["Thrown %"].lower()
    assert "optimal" not in STAT_HELP["Usage %"].lower()


def test_inline_diff_zero_extra_columns_and_small_sample_guardrails():
    """Inline benchmark diffs keep exact column counts, format cleanly, and suppress noisy small-sample highlights."""
    pitcher_bp = pd.DataFrame([
        {
            "Pitch Type": "4-Seam Fastball", "Pitches": 100, "Usage%": 41.0,
            "Strike%": 0.65, "Swing%": 0.45, "Whiff/Swing%": 0.25, "Whiff%": 0.25, "Whiff% (All)": 0.1125,
            "Ball%": 0.35, "Called Strike%": 0.17, "CS%": 0.17, "Foul%": 0.1675, "In-Play%": 0.20, "CSW%": 0.2825,
            "BIP": 20, "AB": 20, "Hits": 6, "PA": 20, "Outs": 14, "K": 0, "BB": 0, "HBP": 0, "HR": 1,
            "BA": 0.300, "xwOBA": 0.320, "Avg_EV": 91.5, "HardHit%": 0.45, "Barrel%": 0.10, "BIP_xBA": 0.290, "GB%": 0.40,
            "RV/100": 0.80, "xRV/100": 1.42,
        },
        {
            "Pitch Type": "Curveball", "Pitches": 12, "Usage%": 5.0,  # < 15 pitches -> low sample everywhere
            "Strike%": 0.50, "Swing%": 0.50, "Whiff/Swing%": 0.50, "Whiff%": 0.50, "Whiff% (All)": 0.25,
            "Ball%": 0.50, "Called Strike%": 0.0, "CS%": 0.0, "Foul%": 0.0, "In-Play%": 0.25, "CSW%": 0.25,
            "BIP": 3, "AB": 3, "Hits": 2, "PA": 3, "Outs": 1, "K": 0, "BB": 0, "HBP": 0, "HR": 0,
            "BA": 0.667, "xwOBA": 0.500, "Avg_EV": 99.0, "HardHit%": 1.0, "Barrel%": 0.33, "BIP_xBA": 0.550, "GB%": 0.33,
            "RV/100": -5.00, "xRV/100": -4.00,
        },
        {
            "Pitch Type": "Slider", "Pitches": 40, "Usage%": 20.0,  # >= 15 pitches, < 10 BIP
            "Strike%": 0.70, "Swing%": 0.55, "Whiff/Swing%": 0.40, "Whiff%": 0.40, "Whiff% (All)": 0.22,
            "Ball%": 0.30, "Called Strike%": 0.15, "CS%": 0.15, "Foul%": 0.18, "In-Play%": 0.15, "CSW%": 0.37,
            "BIP": 6, "AB": 6, "Hits": 3, "PA": 6, "Outs": 3, "K": 0, "BB": 0, "HBP": 0, "HR": 0,
            "BA": 0.500, "xwOBA": 0.410, "Avg_EV": 96.0, "HardHit%": 0.67, "Barrel%": 0.17, "BIP_xBA": 0.420, "GB%": 0.33,
            "RV/100": 2.10, "xRV/100": 2.40,
        },
    ])
    bench_bp = pd.DataFrame([
        {
            "Pitch Type": "4-Seam Fastball", "Pitches": 5000, "Usage%": 41.2,
            "Strike%": 0.64, "Swing%": 0.46, "Whiff/Swing%": 0.22, "Whiff%": 0.22, "Whiff% (All)": 0.1012,
            "Ball%": 0.36, "Called Strike%": 0.16, "CS%": 0.16, "Foul%": 0.18, "In-Play%": 0.19, "CSW%": 0.26,
            "BIP": 950, "AB": 950, "Hits": 309, "PA": 950, "Outs": 641, "K": 0, "BB": 0, "HBP": 0, "HR": 30,
            "BA": 0.325, "xwOBA": 0.330, "Avg_EV": 87.2, "HardHit%": 0.40, "Barrel%": 0.08, "BIP_xBA": 0.310, "GB%": 0.42,
            "RV/100": 0.10, "xRV/100": 0.47,
        },
        {
            "Pitch Type": "Curveball", "Pitches": 1000, "Usage%": 8.0,
            "Strike%": 0.60, "Swing%": 0.40, "Whiff/Swing%": 0.30, "Whiff%": 0.30, "Whiff% (All)": 0.12,
            "Ball%": 0.40, "Called Strike%": 0.18, "CS%": 0.18, "Foul%": 0.15, "In-Play%": 0.15, "CSW%": 0.30,
            "BIP": 150, "AB": 150, "Hits": 30, "PA": 150, "Outs": 120, "K": 0, "BB": 0, "HBP": 0, "HR": 2,
            "BA": 0.200, "xwOBA": 0.260, "Avg_EV": 85.0, "HardHit%": 0.30, "Barrel%": 0.04, "BIP_xBA": 0.220, "GB%": 0.50,
            "RV/100": 0.50, "xRV/100": 0.60,
        },
        {
            "Pitch Type": "Slider", "Pitches": 2000, "Usage%": 18.0,
            "Strike%": 0.65, "Swing%": 0.48, "Whiff/Swing%": 0.32, "Whiff%": 0.32, "Whiff% (All)": 0.15,
            "Ball%": 0.35, "Called Strike%": 0.16, "CS%": 0.16, "Foul%": 0.17, "In-Play%": 0.17, "CSW%": 0.31,
            "BIP": 340, "AB": 340, "Hits": 75, "PA": 340, "Outs": 265, "K": 0, "BB": 0, "HBP": 0, "HR": 5,
            "BA": 0.221, "xwOBA": 0.280, "Avg_EV": 86.0, "HardHit%": 0.32, "Barrel%": 0.05, "BIP_xBA": 0.240, "GB%": 0.46,
            "RV/100": 0.40, "xRV/100": 0.50,
        },
    ])

    for view in TAB2_DRILL_VIEWS:
        df_off, _, _ = build_pitch_story_table(pitcher_bp, view, bench_by_pitch_df=None, show_diff=False, count_str="0-0")
        df_on, st_on, meta = build_pitch_story_table(pitcher_bp, view, bench_by_pitch_df=bench_bp, show_diff=True, count_str="0-0")
        assert list(df_on.columns) == list(df_off.columns), f"Diff inflated columns in {view}"
        if view == "PA-Ending Totals":
            assert "K" not in df_on.columns
            assert meta["omitted_k_note"] is True

        # Check exact inline formatting on Pitch Story & Contact Quality
        ff_row = df_on[df_on["Pitch Type"].str.startswith("4-Seam Fastball")].iloc[0]
        if view == "Pitch Story":
            assert ff_row["Thrown %"] == "41.0% (-0.2 pp)"
            assert ff_row["BA"] == ".300 (-.025)"
            assert ff_row["xRV / 100"] == "+1.42 (+0.95)"
        elif view == "Contact Quality (When Hit)":
            assert ff_row["Avg EV"] == "91.5 mph (+4.3)"

        # Verify Curveball (< 15 pitches) gets * marker and zero highlight CSS
        cb_idx = df_on.index[df_on["Pitch Type"].str.startswith("Curveball")][0]
        assert df_on.at[cb_idx, "Pitch Type"].endswith("*")
        st_on._compute()
        for col_i in range(len(df_on.columns)):
            css_val = st_on.ctx.get((cb_idx, col_i), [])
            assert not any("background-color" in str(pair) for pair in css_val), f"Noisy Curveball row highlighted in {view}"

        # Verify Slider (>= 15 pitches, < 10 BIP) has zero BA/EV highlight CSS
        sl_idx = df_on.index[df_on["Pitch Type"].str.startswith("Slider")][0]
        if view == "Contact Quality (When Hit)":
            assert df_on.at[sl_idx, "Pitch Type"].endswith("*")
            for cname in ("BA", "Avg EV", "Hard-Hit%", "Barrel%", "BIP xBA"):
                c_idx = df_on.columns.get_loc(cname)
                css_val = st_on.ctx.get((sl_idx, c_idx), [])
                assert not any("background-color" in str(pair) for pair in css_val), f"Noisy Slider {cname} highlighted"
        elif view == "Pitch Story":
            assert df_on.at[sl_idx, "BA"].endswith("*")
            ba_c_idx = df_on.columns.get_loc("BA")
            assert not any("background-color" in str(pair) for pair in st_on.ctx.get((sl_idx, ba_c_idx), []))

    # Verify K column IS included on 2-strike count ("1-2")
    df_12, _, meta_12 = build_pitch_story_table(pitcher_bp, "PA-Ending Totals", count_str="1-2")
    assert "K" in df_12.columns
    assert meta_12["omitted_k_note"] is False


def test_tabs_1_3_4_zero_zero_defaults_and_safeguards():
    """Tabs 1, 3, and 4 default to 0-0 first pitch of AB with auto-sync & inline mismatch safeguards."""
    from views.coach_vs_model import TAB4_DEFAULTS, check_tab4_first_pitch_mismatch
    from views.optimal_call import TAB3_DEFAULTS
    from views.sequencing import TAB1_DEFAULTS, sync_tab1_first_pitch_filters

    # Tab 1 defaults
    assert TAB1_DEFAULTS["batter_hand"] == "All"
    assert TAB1_DEFAULTS["balls"] == "0"
    assert TAB1_DEFAULTS["strikes"] == "0"
    assert TAB1_DEFAULTS["outs"] == "Any"
    assert TAB1_DEFAULTS["bases"] == "Any"
    assert TAB1_DEFAULTS["tto"] == "Any"
    assert TAB1_DEFAULTS["prev_pitch"] == "First Pitch of AB"
    assert TAB1_DEFAULTS["prev_height"] == "Any"
    assert TAB1_DEFAULTS["prev_result"] == "Any"
    assert TAB1_DEFAULTS["opp_team"] == "All"

    # Tab 1 auto-reset when balls/strikes move off 0-0
    state = {
        "t1_balls": "0",
        "t1_strikes": "0",
        "t1_prev_p": "First Pitch of AB",
        "t1_prev_h": "First Pitch of AB",
        "t1_prev_r": "First Pitch of AB",
        "_t1_last_count": ("0", "0"),
    }
    assert sync_tab1_first_pitch_filters(state) is False
    assert state["t1_prev_p"] == "First Pitch of AB"

    state["t1_balls"] = "1"
    state["t1_strikes"] = "2"
    assert sync_tab1_first_pitch_filters(state) is True
    assert state["t1_prev_p"] == "Any"
    assert state["t1_prev_h"] == "Any"
    assert state["t1_prev_r"] == "Any"
    assert state["_t1_prev_auto_reset"] is True
    assert state["_t1_last_count"] == ("1", "2")

    # Switching while already non-0-0 without changing count does NOT clobber intentional user pick
    state["t1_prev_p"] = "First Pitch of AB"
    assert sync_tab1_first_pitch_filters(state) is False
    assert state["t1_prev_p"] == "First Pitch of AB"

    # Tab 3 defaults
    assert TAB3_DEFAULTS["balls"] == 0
    assert TAB3_DEFAULTS["strikes"] == 0
    assert TAB3_DEFAULTS["bases"] == "Any"
    assert TAB3_DEFAULTS["score_basis_index"] == 0

    # Tab 4 defaults & inline mismatch safeguard
    assert TAB4_DEFAULTS == {
        "balls": 0,
        "strikes": 0,
        "outs": 0,
        "base_state": "Bases Empty",
        "tto": "1st",
        "pitch_number": 1,
        "prev_pitch": "First Pitch of AB",
        "prev_height": "First Pitch of AB",
        "prev_result": "First Pitch of AB",
    }
    assert check_tab4_first_pitch_mismatch(0, 0, 1, "First Pitch of AB", "First Pitch of AB", "First Pitch of AB") is None
    assert check_tab4_first_pitch_mismatch(1, 2, 4, "4-Seam Fastball", "Up / Elevated", "Foul") is None
    warn_cnt = check_tab4_first_pitch_mismatch(1, 2, 1, "First Pitch of AB", "Middle", "Ball")
    assert warn_cnt is not None and "First Pitch of AB" in warn_cnt
    warn_pnum = check_tab4_first_pitch_mismatch(0, 0, 3, "4-Seam Fastball", "First Pitch of AB", "Foul")
    assert warn_pnum is not None and "Pitch #3" in warn_pnum


def test_command_board_polarity_damping_sorting_and_fallbacks(tmp_path: Path):
    """Test Tab 6 color polarity, small-sample slate damping, sorting across 3 lenses, ranked bar fig, and Parquet fallbacks."""
    from scripts.build_league_baselines import build_team_count_pitch_table, merge_and_write_parquet
    from views.command_board import (
        COMMAND_HERO_METRICS,
        build_count_pitch_tiles,
        build_players_tiles,
        build_ranked_bar_figure,
        build_teams_tiles,
        compute_finviz_tile_color,
        is_low_sample_tile,
        render_command_board_html,
        sort_command_tiles,
    )

    def _rgb(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    # Higher-is-better polarity: xRV/100, RV/100, Whiff/Swing%, CSW%, Strike%
    for m, good_v, bad_v in (
        ("xRV / 100", 2.0, -2.0),
        ("RV / 100", 1.8, -1.8),
        ("Whiff/Swing%", 0.38, 0.12),
        ("CSW%", 0.36, 0.20),
        ("Strike%", 0.72, 0.56),
    ):
        g = compute_finviz_tile_color(good_v, m, pitches=50, bip=20)
        r = compute_finviz_tile_color(bad_v, m, pitches=50, bip=20)
        gr, gg, _ = _rgb(g["bg_hex"])
        rr, rg, _ = _rgb(r["bg_hex"])
        assert gg > gr and g["norm_score"] > 0, f"{m} good should be green: {g}"
        assert rr > rg and r["norm_score"] < 0, f"{m} bad should be red: {r}"

    # Lower-is-better polarity: BA, xwOBAcon, In-Play%, Avg EV
    for m, good_v, bad_v in (
        ("BA", 0.165, 0.320),
        ("xwOBAcon", 0.280, 0.450),
        ("In-Play%", 0.095, 0.260),
        ("Avg EV", 84.5, 92.5),
    ):
        g = compute_finviz_tile_color(good_v, m, pitches=50, bip=20)
        r = compute_finviz_tile_color(bad_v, m, pitches=50, bip=20)
        gr, gg, _ = _rgb(g["bg_hex"])
        rr, rg, _ = _rgb(r["bg_hex"])
        assert gg > gr and g["norm_score"] > 0, f"{m} lower should be green: {g}"
        assert rr > rg and r["norm_score"] < 0, f"{m} higher should be red: {r}"

    # Benchmark-diff polarity flips cleanly around bench_val
    bd_good = compute_finviz_tile_color(0.200, "BA", bench_val=0.250, use_bench_diff=True, pitches=40, bip=15)
    bd_bad = compute_finviz_tile_color(0.300, "BA", bench_val=0.250, use_bench_diff=True, pitches=40, bip=15)
    assert bd_good["norm_score"] > 0 and bd_bad["norm_score"] < 0

    # Small-sample neutral slate damping (< 15 pitches everywhere, < 10 BIP on BA/xwOBAcon/Avg EV)
    assert is_low_sample_tile(14, 14, "xRV / 100") is True
    assert is_low_sample_tile(15, 0, "xRV / 100") is False
    for bm in ("BA", "xwOBAcon", "Avg EV"):
        low_bip = compute_finviz_tile_color(0.500 if bm != "Avg EV" else 98.0, bm, pitches=40, bip=9)
        assert low_bip["bg_hex"] == "#2d3342" and low_bip["is_low_sample"] is True
    low_p = compute_finviz_tile_color(5.0, "xRV / 100", pitches=12, bip=12)
    assert low_p["bg_hex"] == "#2d3342" and low_p["is_low_sample"] is True

    # Build synthetic league bundle WITHOUT team_count_pitch -> verify fallback notes
    en_2026 = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=6))
    tables = build_season_tables(en_2026, season=2026, sample_per_season=100)
    bundle_no_tcp = {
        "has_data": True,
        "count_outcomes": tables["count_outcomes"],
        "sequencing": tables["sequencing"],
        "team_staff_summary": tables["team_staff_summary"],
        "pitcher_leaderboard": tables["pitcher_leaderboard"],
        "team_count_pitch": pd.DataFrame(),
    }

    # Lens 1: Count x Pitch (live pitcher + full league)
    cp_live, _ = build_count_pitch_tiles(
        df=en_2026, league_bundle=bundle_no_tcp, bench_bundle=bundle_no_tcp,
        is_full_league=False, row_mode="Rows = Pitch Type", compare_enabled=True,
    )
    assert not cp_live.empty
    cp_sorted_best = sort_command_tiles(cp_live, "Best → Worst", "BA", "Count × Pitch")
    cp_sorted_usage = sort_command_tiles(cp_live, "Usage %", "xRV / 100", "Count × Pitch")
    cp_sorted_vol = sort_command_tiles(cp_live, "Volume (n)", "xRV / 100", "Count × Pitch")
    cp_sorted_cnt = sort_command_tiles(cp_live, "Count Order", "xRV / 100", "Count × Pitch")
    assert cp_sorted_usage["Usage%"].iloc[0] >= cp_sorted_usage["Usage%"].iloc[-1]
    assert cp_sorted_vol["Pitches"].iloc[0] >= cp_sorted_vol["Pitches"].iloc[-1]
    assert cp_sorted_cnt["CountOrder"].is_monotonic_increasing
    assert len(cp_sorted_best) == len(cp_live)

    # Flush-left HTML check (no 4-space-indented lines triggering Markdown <pre>)
    html_out = render_command_board_html(
        cp_sorted_best, "Count × Pitch", "Rows = Pitch Type", "xRV / 100", "Best → Worst", True, "MLB Avg"
    )
    assert "cb-wall" in html_out and "cb-badge" in html_out
    assert not any(line.startswith("    ") for line in html_out.splitlines())

    # Ranked diverging bar figure: reversed x-axis for lower-is-better BA so green is ALWAYS right
    fig_ba = build_ranked_bar_figure(cp_live, "BA", use_bench_diff=False, bench_label="MLB Avg")
    assert fig_ba.layout.xaxis.range[0] > fig_ba.layout.xaxis.range[1]
    fig_xrv = build_ranked_bar_figure(cp_live, "xRV / 100", use_bench_diff=False, bench_label="MLB Avg")
    assert fig_xrv.layout.xaxis.range[0] < fig_xrv.layout.xaxis.range[1]

    # Lens 2: Players (Full League leaderboard fallback note on pitch/exact count filter)
    pl_tiles, pl_notes = build_players_tiles(
        df=en_2026, league_bundle=bundle_no_tcp, bench_bundle=bundle_no_tcp,
        scope_mode="Team Pitching Staff", is_full_league=True,
        count_pill="Ahead", pitch_filter="Fastballs", min_pitches=1,
    )
    assert not pl_tiles.empty
    assert len(pl_notes) >= 1
    pl_sorted = sort_command_tiles(pl_tiles, "Volume (n)", "xRV / 100", "Players")
    assert pl_sorted["Pitches"].iloc[0] >= pl_sorted["Pitches"].iloc[-1]

    # Lens 3: 30 Teams graceful fallback without league_team_count_pitch.parquet
    tm_fb, tm_notes = build_teams_tiles(
        df=en_2026, league_bundle=bundle_no_tcp, bench_bundle=bundle_no_tcp,
        count_pill="All", exact_count="1-2", pitch_filter="Slider",
    )
    assert not tm_fb.empty
    assert any("fallback" in n.lower() for n in tm_notes)
    tm_sorted = sort_command_tiles(tm_fb, "Usage %", "xRV / 100", "30 Teams")
    assert tm_sorted["Usage%"].iloc[0] >= tm_sorted["Usage%"].iloc[-1]

    # Verify optional league_team_count_pitch.parquet helper round-trip & exact loading
    tcp_tbl = build_team_count_pitch_table(en_2026, season=2026)
    assert not tcp_tbl.empty and int(tcp_tbl["pitches"].sum()) == len(en_2026)
    all_tables = {**{k: [v] for k, v in tables.items()}, "team_count_pitch": [tcp_tbl]}
    merge_and_write_parquet(all_tables, [2026], tmp_path, overwrite_all=True)
    loaded = _load_league_parquet_bundle_impl((2026,), data_dir=tmp_path)
    assert loaded["has_data"] is True
    assert not loaded["team_count_pitch"].empty
    tm_exact, tm_exact_notes = build_teams_tiles(
        df=en_2026, league_bundle=loaded, bench_bundle=loaded,
        count_pill="All", exact_count="0-0", pitch_filter="All Pitches",
    )
    assert not tm_exact.empty and len(tm_exact_notes) == 0
    assert COMMAND_HERO_METRICS == [
        "BA", "xRV/100", "xwOBA", "xwOBAcon", "Strike%", "CSW%", "Whiff%", "In-Play%",
    ]
    assert COMMAND_HERO_METRICS[0] == "BA"


def test_command_board_glossary_tooltips_resolve():
    """Every Command Board Hero Metric and label resolves cleanly in col_tip."""
    from views.command_board import COMMAND_HERO_METRICS

    labels = list(COMMAND_HERO_METRICS) + [
        "Thrown %", "Take%", "CS%", "Pitches", "BIP",
        "Weak BIP", "Hard BIP", "Called Strike", "Whiff",
        "Foul", "Ball / HBP", "Count Leverage", "MLB Division", "Top Pitch",
        "xRV / 100 vs. LAD Staff", "RV / 100 vs. MLB Avg",
        "Strike% vs. Count Avg", "Overall Strike%", "All Pitches Strike%",
        "All Pitches", "All Pitches (Baseline)", "⚾ All Pitches (Baseline)",
        "Strike %", "BA (Default)", "Best in Count",
    ]
    for lbl in labels:
        tip = col_tip(lbl)
        assert tip and len(tip.strip()) >= 15, f"Missing/short Command Board tooltip for {lbl!r}: {tip!r}"


def test_overall_all_pitches_strike_baseline_and_vs_count_avg_deltas():
    """Verify CS% + Swing% == 1 - Ball% == Strike% baseline, zero-sum weighted deltas, baseline row, and low-sample damping."""
    from src.metrics import compute_count_strike_baseline_and_deltas
    from views.command_board import build_count_pitch_tiles

    bp = pd.DataFrame([
        {
            "Pitch Type": "4-Seam Fastball", "Pitches": 60, "Usage%": 60.0,
            "CalledStrikes": 12, "Swings": 30, "Whiffs": 8, "Fouls": 12, "BIP": 10, "BallsThrown": 18, "CSW": 20,
            "CS%": 0.20, "Called Strike%": 0.20, "Swing%": 0.50, "Ball%": 0.30, "Strike%": 0.70,
            "Whiff/Swing%": 8 / 30, "Whiff%": 8 / 30, "Whiff% (All)": 8 / 60, "Foul%": 0.20, "In-Play%": 10 / 60, "CSW%": 20 / 60,
            "PA": 10, "AB": 10, "Hits": 2, "Outs": 8, "K": 0, "BB": 0, "HBP": 0, "HR": 0,
            "BA": 0.200, "xwOBA": 0.280, "RV/100": 1.0, "xRV/100": 1.2,
        },
        {
            "Pitch Type": "Slider", "Pitches": 30, "Usage%": 30.0,
            "CalledStrikes": 3, "Swings": 12, "Whiffs": 5, "Fouls": 3, "BIP": 4, "BallsThrown": 15, "CSW": 8,
            "CS%": 0.10, "Called Strike%": 0.10, "Swing%": 0.40, "Ball%": 0.50, "Strike%": 0.50,
            "Whiff/Swing%": 5 / 12, "Whiff%": 5 / 12, "Whiff% (All)": 5 / 30, "Foul%": 0.10, "In-Play%": 4 / 30, "CSW%": 8 / 30,
            "PA": 4, "AB": 4, "Hits": 1, "Outs": 3, "K": 0, "BB": 0, "HBP": 0, "HR": 0,
            "BA": 0.250, "xwOBA": 0.300, "RV/100": 0.4, "xRV/100": 0.6,
        },
        {
            "Pitch Type": "Changeup", "Pitches": 10, "Usage%": 10.0,  # < 15 low sample
            "CalledStrikes": 1, "Swings": 7, "Whiffs": 2, "Fouls": 3, "BIP": 2, "BallsThrown": 2, "CSW": 3,
            "CS%": 0.10, "Called Strike%": 0.10, "Swing%": 0.70, "Ball%": 0.20, "Strike%": 0.80,
            "Whiff/Swing%": 2 / 7, "Whiff%": 2 / 7, "Whiff% (All)": 0.20, "Foul%": 0.30, "In-Play%": 0.20, "CSW%": 0.30,
            "PA": 2, "AB": 2, "Hits": 1, "Outs": 1, "K": 0, "BB": 0, "HBP": 0, "HR": 0,
            "BA": 0.500, "xwOBA": 0.450, "RV/100": -1.5, "xRV/100": -1.0,
        },
    ])

    baseline, enriched = compute_count_strike_baseline_and_deltas(bp)
    expected_strike = (16 + 49) / 100.0  # 0.65
    assert baseline["Strike%"] == pytest.approx(expected_strike, abs=1e-6)
    assert baseline["CS%"] + baseline["Swing%"] == pytest.approx(baseline["Strike%"], abs=1e-6)
    assert 1.0 - baseline["Ball%"] == pytest.approx(baseline["Strike%"], abs=1e-6)
    assert baseline["Pitch Type"] == "⚾ All Pitches (Baseline)"

    # Weighted sum of Strike% vs. Count Avg deltas equals 0.0
    weighted_sum = float((enriched["Strike%_vs_Count_Avg_pp"] * enriched["Pitches"]).sum())
    assert weighted_sum == pytest.approx(0.0, abs=1e-6)
    ff_pp = float(enriched.loc[enriched["Pitch Type"] == "4-Seam Fastball", "Strike%_vs_Count_Avg_pp"].iloc[0])
    sl_pp = float(enriched.loc[enriched["Pitch Type"] == "Slider", "Strike%_vs_Count_Avg_pp"].iloc[0])
    assert ff_pp == pytest.approx(5.0, abs=1e-6)
    assert sl_pp == pytest.approx(-15.0, abs=1e-6)

    # build_pitch_story_table with include_baseline_row=True for Pitch Story & 100% Pitch Breakdown
    for view in ("Pitch Story", "100% Pitch Breakdown"):
        df_v, st_v, meta = build_pitch_story_table(
            bp, view, count_str="1-2", include_baseline_row=True
        )
        assert df_v.iloc[0]["Pitch Type"] == "⚾ All Pitches (Baseline)"
        assert df_v.iloc[0]["Strike%"] == "65.0%"
        assert df_v.iloc[0]["Strike% vs. Count Avg"] == "Baseline"
        assert meta["baseline_strike_pct"] == pytest.approx(0.65, abs=1e-6)
        ff_r = df_v[df_v["Pitch Type"] == "4-Seam Fastball"].iloc[0]
        sl_r = df_v[df_v["Pitch Type"] == "Slider"].iloc[0]
        assert ff_r["Strike% vs. Count Avg"] == "+5.0 pp"
        assert sl_r["Strike% vs. Count Avg"] == "-15.0 pp"

        # Low-sample Changeup (< 15 pitches) must NOT receive Strike% vs. Count Avg highlight CSS
        ch_idx = df_v.index[df_v["Pitch Type"].str.startswith("Changeup")][0]
        delta_c_idx = df_v.columns.get_loc("Strike% vs. Count Avg")
        st_v._compute()
        css_pairs = st_v.ctx.get((ch_idx, delta_c_idx), [])
        assert not any("background-color" in str(p) for p in css_pairs)

    # build_count_pitch_tiles attaches per-count baseline & optional ALL PITCHES baseline row
    en_2026 = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=4))
    tables = build_season_tables(en_2026, season=2026, sample_per_season=100)
    bundle = {"has_data": True, **tables, "team_count_pitch": pd.DataFrame()}
    cp_tiles, _ = build_count_pitch_tiles(
        df=en_2026, league_bundle=bundle, bench_bundle=bundle,
        is_full_league=False, compare_enabled=True, include_baseline_row=True,
    )
    assert "Strike%_vs_Count_Avg_pp" in cp_tiles.columns
    assert "ALL PITCHES" in set(cp_tiles["RowGroup"])


def test_team_scope_mlb_avg_benchmark_and_command_center_overall_strike_strip():
    """Verify Team-scope benchmark alignment across filters and explicit Overall Strike% vs. MLB Avg strip HTML."""
    from views.command_board import (
        build_command_kpi_strip_html,
        build_count_totals_tiles,
        build_teams_tiles,
        compute_command_benchmark_summary,
        compute_command_entity_summary,
        render_command_board_html,
    )

    en_2026 = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=6))
    tables = build_season_tables(en_2026, season=2026, sample_per_season=100)
    league_bundle = {"has_data": True, **tables, "team_count_pitch": pd.DataFrame()}

    # Filter parity: Role=Starters (SP), Hand=RHP (R) matches raw pitch slice exactly
    mlb_sp_r = compute_command_benchmark_summary(
        league_bundle, staff_role_filter="Starters (SP)", staff_hand_filter="RHP (R)"
    )
    raw_sp_r = filter_df_by_role_and_hand(en_2026, "Starters (SP)", "RHP (R)")
    expected_sp_r = summarize_pitch_group(raw_sp_r)
    assert mlb_sp_r["Pitches"] == expected_sp_r["Pitches"]
    assert mlb_sp_r["Strike%"] == pytest.approx(expected_sp_r["Strike%"], abs=1e-6)
    assert mlb_sp_r["BA"] == pytest.approx(expected_sp_r["BA"], abs=1e-6)

    # Explicit Overall Strike% vs. MLB Avg strip HTML (flush-left, no 4-space indentation)
    team_stats = {
        **expected_sp_r,
        "Pitches": 500, "Strike%": 0.648, "CS%": 0.168, "Swing%": 0.480, "Ball%": 0.352,
        "BA": 0.231, "xwOBA": 0.302, "CSW%": 0.295, "Whiff/Swing%": 0.260, "xRV/100": 0.85,
    }
    mlb_ref = {
        "Pitches": 10000, "Strike%": 0.636, "CS%": 0.160, "Swing%": 0.476, "Ball%": 0.364,
        "BA": 0.243, "xwOBA": 0.312, "CSW%": 0.280, "Whiff/Swing%": 0.245, "xRV/100": 0.00,
    }
    strip_html = build_command_kpi_strip_html(
        entity_title="SEA Pitching Staff",
        entity_stats=team_stats,
        mlb_stats=mlb_ref,
        bench_stats=mlb_ref,
        bench_label="MLB Avg",
        compare_enabled=True,
        is_self_cmp=False,
    )
    assert "Overall Strike%" in strip_html
    assert "64.8%" in strip_html
    assert "+1.2 pp vs. MLB Avg 63.6%" in strip_html
    assert not any(line.startswith("    ") for line in strip_html.splitlines())

    # 30 Teams tiles + count totals carry _bench_Strike% and render Str XX.X% on tiles
    tm_tiles, _ = build_teams_tiles(
        df=en_2026, league_bundle=league_bundle, bench_bundle=league_bundle,
        compare_enabled=True,
    )
    assert "_bench_Strike%" in tm_tiles.columns
    tm_html = render_command_board_html(
        tm_tiles, "30 Teams", "Rows = MLB Division", "BA", "Count Order", True, "MLB Avg"
    )
    assert "Str " in tm_html and "Overall Strike%" in tm_html
    assert not any(line.startswith("    ") for line in tm_html.splitlines())

    ent_s = compute_command_entity_summary(en_2026, league_bundle, is_full_league=False)
    assert ent_s["Pitches"] == len(en_2026)

    ct_tiles, _ = build_count_totals_tiles(
        df=en_2026, league_bundle=league_bundle, bench_bundle=league_bundle,
        is_full_league=False, count_pill="All", compare_enabled=True,
    )
    assert len(ct_tiles) == 12
    assert "_bench_Strike%" in ct_tiles.columns


def test_command_center_ba_default_metric_switching_and_multi_pitcher_comparison():
    """Verify BA default grading, all 8 Color/Grade By metrics, 12-count default view, and 2-4 pitcher side-by-side comparison."""
    from src.constants import ALL_COUNTS
    from views.command_board import (
        COMMAND_HERO_METRICS,
        COUNT_BREAKDOWN_OPTIONS,
        build_count_totals_tiles,
        build_multi_pitcher_count_tiles,
        compute_finviz_tile_color,
        render_command_board_html,
        render_multi_pitcher_comparison_html,
    )

    # Defaults: BA first, All Pitches (Count Totals) first
    assert COMMAND_HERO_METRICS[0] == "BA"
    assert COUNT_BREAKDOWN_OPTIONS[0] == "All Pitches (Count Totals)"
    assert COUNT_BREAKDOWN_OPTIONS[1] == "By Pitch Type"

    # BA default grading: vs. benchmark AND Off fallback threshold
    ba_good = compute_finviz_tile_color(0.195, "BA", bench_val=0.250, use_bench_diff=True, pitches=40, bip=15)
    ba_bad = compute_finviz_tile_color(0.310, "BA", bench_val=0.250, use_bench_diff=True, pitches=40, bip=15)
    assert ba_good["norm_score"] > 0 and ba_bad["norm_score"] < 0
    ba_off_good = compute_finviz_tile_color(0.190, "BA", bench_val=None, use_bench_diff=False, pitches=40, bip=15)
    ba_off_bad = compute_finviz_tile_color(0.310, "BA", bench_val=None, use_bench_diff=False, pitches=40, bip=15)
    assert ba_off_good["norm_score"] > 0 and ba_off_bad["norm_score"] < 0

    # All 8 Color / Grade By metrics switch cleanly and honor polarity + small-sample slate damping
    metric_pairs = {
        "BA": (0.180, 0.310),
        "xRV/100": (2.2, -2.2),
        "xwOBA": (0.260, 0.370),
        "xwOBAcon": (0.290, 0.440),
        "Strike%": (0.71, 0.56),
        "CSW%": (0.35, 0.21),
        "Whiff%": (0.36, 0.14),
        "In-Play%": (0.10, 0.25),
    }
    assert set(COMMAND_HERO_METRICS) == set(metric_pairs.keys())
    for m, (good_v, bad_v) in metric_pairs.items():
        g = compute_finviz_tile_color(good_v, m, pitches=50, bip=20)
        r = compute_finviz_tile_color(bad_v, m, pitches=50, bip=20)
        assert g["norm_score"] > 0 and r["norm_score"] < 0, f"{m}: {g} vs {r}"
    # Low-BIP guard on BA, xwOBA, xwOBAcon
    for bm in ("BA", "xwOBA", "xwOBAcon"):
        damped = compute_finviz_tile_color(0.500, bm, pitches=40, bip=2)
        assert damped["bg_hex"] == "#2d3342" and damped["is_low_sample"] is True

    # 12-count All Pitches default view renders exact 0-0..3-2 counts & flush-left HTML
    en_2026 = enrich_statcast_df(_make_synthetic_raw_statcast(2026, n_games=6))
    tables = build_season_tables(en_2026, season=2026, sample_per_season=100)
    bundle = {"has_data": True, **tables, "team_count_pitch": pd.DataFrame()}
    ct_df, _ = build_count_totals_tiles(
        df=en_2026, league_bundle=bundle, bench_bundle=bundle,
        is_full_league=False, count_pill="All", compare_enabled=True,
    )
    assert list(ct_df["CountBucket"]) == ALL_COUNTS
    assert "1 BALL" in set(ct_df["RowGroup"])
    ct_html = render_command_board_html(
        ct_df, "Count × Pitch", "Rows = Pitch Type", "BA", "Count Order", True, "MLB Avg",
        count_breakdown="All Pitches (Count Totals)",
    )
    assert "cb-grid-3" in ct_html
    assert not any(line.startswith("    ") for line in ct_html.splitlines())

    # Multi-pitcher side-by-side comparison (3 arms incl. 1 sparse arm) -> all 12 counts aligned
    p1 = en_2026[en_2026["pitcher"] == 1001]
    p2 = en_2026[en_2026["pitcher"] == 1002]
    p3 = p2[p2["count_str"] == "0-0"].head(5)  # sparse arm missing 11 counts
    entries = [
        {"label": "Logan Gilbert", "short_name": "L. GILBERT", "meta": "SEA • SP, RHP", "df": p1},
        {"label": "Andres Munoz", "short_name": "A. MUNOZ", "meta": "SEA • RP, RHP", "df": p2},
        {"label": "Sparse Arm", "short_name": "S. ARM", "meta": "SEA • RP, LHP", "df": p3},
    ]
    panels, cmp_tbl = build_multi_pitcher_count_tiles(
        pitcher_entries=entries, bench_bundle=bundle, count_pill="All", compare_enabled=True,
    )
    assert len(panels) == 3
    for panel in panels:
        assert list(panel["counts_df"]["CountBucket"]) == ALL_COUNTS
    assert list(cmp_tbl["Count"]) == ALL_COUNTS + ["ALL COUNTS"]

    cmp_html = render_multi_pitcher_comparison_html(panels, "BA", use_bench_diff=True, bench_label="MLB Avg")
    assert "cb-cmp-grid-3" in cmp_html
    assert "L. GILBERT" in cmp_html and "A. MUNOZ" in cmp_html and "S. ARM" in cmp_html
    assert not any(line.startswith("    ") for line in cmp_html.splitlines())

    # Switch to xwOBA in comparison HTML cleanly
    cmp_xwo = render_multi_pitcher_comparison_html(panels, "xwOBA", use_bench_diff=False, bench_label="MLB Avg")
    assert "xwOBA:" in cmp_xwo
    assert not any(line.startswith("    ") for line in cmp_xwo.splitlines())



