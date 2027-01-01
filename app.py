import streamlit as st

from src.constants import (
    FULL_LEAGUE_CODE,
    FULL_LEAGUE_LABEL,
    MLB_TEAMS,
    PRESET_PITCHERS,
    SEASON_RANGES,
    TEAM_DROPDOWN_OPTIONS,
    filter_df_by_role_and_hand,
)
from src.data_loaders import (
    _release_memory,
    load_league_parquet_bundle,
    load_pitcher_data,
    load_team_benchmark_bundle,
    load_team_pitching_data,
)
from src.glossary import open_dugout_translator_dialog, render_glossary_content
from views.coach_vs_model import render_coach_vs_model_tab
from views.command_board import render_command_board_tab
from views.count_outcomes import render_count_outcomes_tab
from views.optimal_call import render_optimal_call_tab
from views.sequencing import render_sequencing_tab
from views.staff_leaderboard import render_staff_leaderboard_tab
from views.team_stats import render_team_stats_tab

st.set_page_config(
    page_title="Pitch Read & Sequencing Lab",
    page_icon="⚾",
    layout="wide",
)

st.markdown(
    """
    <style>
        @media (max-width: 1440px) {
            section[data-testid="stSidebar"][data-collapsed="false"],
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 204px !important;
                min-width: 204px !important;
                max-width: 204px !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"] [data-testid="stSidebarContent"],
            section[data-testid="stSidebar"][aria-expanded="true"] > div:first-child {
                width: 204px !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"] [data-testid="stSidebarUserContent"] {
                padding-left: 0.65rem !important;
                padding-right: 0.65rem !important;
            }
        }
        .block-container, [data-testid="stMainBlockContainer"] {
            padding-left: 0.55rem !important;
            padding-right: 0.55rem !important;
            padding-top: 2.75rem !important;
            max-width: 100% !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Header & Built-In Instructions ---
st.title("⚾ Pitch Read & Sequencing Lab")
st.caption(
    "Analyze an individual pitcher, any MLB team's pitching staff, or the entire MLB league — "
    "with aligned MLB League Average or Specific MLB Team benchmarks across sequencing, count outcomes, hitter matchups, and leaderboards."
)

with st.expander("📖 How to Use This Tool (Quick Guide)", expanded=False):
    st.markdown(
        """
        **1. Choose Scope (Left Sidebar):** Switch between **Individual Pitcher** and **Team Pitching Staff**.
        Select **All MLB (Full League)** for instant pre-aggregated league baselines across all 30 clubs, or pick any team to slice by **Starters vs. Relievers**, **RHP vs. LHP**, or specific arms.

        **2. Comparison Benchmark (Sidebar Selector):** Compare any pitcher or team against **MLB League Average** (instant Parquet baselines), any **Specific MLB Team** pitching staff (e.g., `LAD Staff`), or select **Off**. Active benchmarks drive KPI deltas, dashed reference curves, pitch usage markers, and pinned benchmark rows across all 6 tabs.

        **3. Tab 1 — Sequencing Lab:** See what a pitcher, team, or MLB throws in any count, base state, or after a specific previous pitch & height — plus **Whiff%**, **In-Play%**, **BA**, **xwOBA**, **xwOBAcon**, **xRV/100**, and **Ball-in-Play Exit Data**.

        **4. Tab 2 — Count Outcomes (BA / Outs):** Exact `BA`, `OBP`, `SLG`, `K%`, `BB%`, plus the full **Count × Pitch Funnel Matrix** (`Thrown%`, `Swing%`, `CS%`, `In-Play%`, `Whiff/Swing%`, `BA`, `xwOBAcon`, `xRV/100`) and single-count decision-to-damage drill-down.

        **5. Tab 3 — Optimal Pitch Call (v2 Statcast Matchup):** Blend Empirical Bayes `xRV/100` (luck-adjusted, default) or actual `RV/100` with live Baseball Savant batter profiles and K-Means archetypes alongside `In-Play%`, `Ending BA`, `CSW%`, and `Whiff%` context.

        **6. Tab 4 — Coach vs. Model:** Compare your pitch read against the LightGBM tendency model and see where the pitcher/team breaks benchmark probabilities.

        **7. Tab 5 — Staff Leaderboard:** Compare every arm on a team staff (or all 30 MLB teams / qualified pitchers) across `BA`, `OBP`, `xwOBA`, `xRV/100`, `Runs Saved/100`, and contact quality.

        **8. Tab 6 — Command Center:** Finviz-style dark-mode heat wall starting with all 12 individual counts (`0-0` to `3-2`), **BA** default green/red grading (plus `Color / Grade By` advanced metrics), explicit **Overall Strike% vs. MLB Avg**, pitch-type drill-downs, `Compare Pitchers` (2–4 arms side-by-side), `Players`, and `30 Teams` lenses.
        """
    )
    if st.toggle(
        "📖 Open Dugout Stat Translator Cheat Sheet (All Stats & Pitching Scales)",
        value=False,
        key="quick_guide_glossary_toggle",
    ):
        render_glossary_content(key_prefix="qg")

# --- Sidebar: Dugout Stat Translator, Scope, Pitcher/Team, Season & Benchmark Selector ---
with st.sidebar:
    if st.button(
        "📖 Dugout Stat Translator",
        width="stretch",
        key="sidebar_glossary_btn",
        help="Open plain-English dugout definitions & pitching scales without losing your current filters.",
    ):
        open_dugout_translator_dialog()
    st.divider()
    st.header("1. Choose Scope")
    scope_mode = st.radio(
        "Analyze:",
        ["Individual Pitcher", "Team Pitching Staff"],
        index=0,
        key="scope_mode",
    )

    season_label = st.selectbox("Data Window", list(SEASON_RANGES.keys()), index=0)
    start_dt, end_dt, years_list = SEASON_RANGES[season_label]

    is_full_league = False
    team_label = ""
    team_code = ""
    last_name = ""
    first_name = ""
    known_id = None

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
        team_label = st.selectbox("MLB Team Pitching Staff", list(TEAM_DROPDOWN_OPTIONS.keys()), index=0)
        team_code = TEAM_DROPDOWN_OPTIONS[team_label]
        is_full_league = team_code == FULL_LEAGUE_CODE
        entity_label = FULL_LEAGUE_LABEL if is_full_league else f"{team_label} Pitching Staff"
        model_cache_key = f"team_{team_code}_{start_dt}_{end_dt}"

    benchmark_mode = st.selectbox(
        "Comparison Benchmark",
        ["MLB League Average", "Specific MLB Team", "Off"],
        index=0,
        key="benchmark_mode",
        format_func=lambda x: "MLB Average" if x == "MLB League Average" else x,
        help="Compare KPIs, charts, and tables against MLB League Average (instant Parquet), any specific MLB pitching staff, or turn off.",
    )
    bench_team_label = ""
    bench_team_code = ""
    if benchmark_mode == "Specific MLB Team":
        team_keys = list(MLB_TEAMS.keys())
        default_bench_idx = next((i for i, k in enumerate(team_keys) if MLB_TEAMS[k] == "LAD"), 0)
        if scope_mode == "Team Pitching Staff" and not is_full_league and team_code == "LAD":
            default_bench_idx = 0  # SEA
        bench_team_label = st.selectbox(
            "Benchmark MLB Team",
            team_keys,
            index=default_bench_idx,
            key="bench_team_select",
        )
        bench_team_code = MLB_TEAMS[bench_team_label]

    st.divider()
    if is_full_league:
        st.caption("Full League mode reads instant pre-aggregated Parquet baselines (no live 700k-pitch scraping).")
    elif scope_mode == "Team Pitching Staff":
        st.caption("Tip: First load for a 1-season team staff (~23k pitches) takes ~6–12 seconds, then caches for 24 hrs.")
    else:
        st.caption("Tip: Switch to 2–3 Seasons for deeper sample sizes on rare counts, exit data, and hitter splits.")

# Load pre-aggregated league baselines (instant cached Parquet read)
league_bundle = load_league_parquet_bundle(tuple(years_list))

# Graceful notice for missing or partial league Parquet baselines
if not league_bundle["has_data"]:
    if is_full_league:
        built_str = ", ".join(str(s) for s in league_bundle["all_built_seasons"]) or "none yet"
        st.warning(
            f"**All MLB (Full League)** Parquet baselines are not available for **{season_label}** "
            f"(built seasons found: `{built_str}`). Run `python scripts/build_league_baselines.py --seasons "
            f"{' '.join(str(y) for y in years_list)}` or switch to a built season / individual pitcher or team."
        )
        st.stop()
    elif benchmark_mode == "MLB League Average":
        st.info(
            "Pre-aggregated MLB league baselines are not built yet for this Data Window. "
            "Individual Pitcher and Team Staff modes remain fully functional without `vs. MLB Avg` comparisons."
        )
elif league_bundle["missing_seasons"] and (is_full_league or benchmark_mode == "MLB League Average"):
    avail_s = ", ".join(str(s) for s in league_bundle["available_seasons"])
    miss_s = ", ".join(str(s) for s in league_bundle["missing_seasons"])
    label_ctx = "Full League data" if is_full_league else "MLB Average benchmarks"
    st.info(
        f"**Partial League Baselines:** Showing {label_ctx} from built season(s) **{avail_s}** "
        f"(season(s) **{miss_s}** have not been generated yet in `data/league/`)."
    )

# Load base pitch dataset (only for Individual Pitcher or Single MLB Team)
df = None
staff_role_filter = "All Staff"
staff_hand_filter = "All"
selected_arms: list[str] = []

if is_full_league:
    with st.sidebar:
        st.header("2. Filter League Pool")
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

    filter_tags = []
    if staff_role_filter != "All Staff":
        filter_tags.append(staff_role_filter)
    if staff_hand_filter != "All":
        filter_tags.append(staff_hand_filter.split()[0])
    if filter_tags:
        entity_label = f"{FULL_LEAGUE_LABEL} ({' • '.join(filter_tags)})"

    model_cache_key = f"{model_cache_key}_{staff_role_filter}_{staff_hand_filter}"
    pitch_src = league_bundle["count_outcomes"]
    pitch_list = sorted(pitch_src["pitch_name"].dropna().astype(str).unique().tolist())
    opp_list = ["All"]
    df = league_bundle["location_sample"]
else:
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

    df = base_df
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

            roster_df = filter_df_by_role_and_hand(base_df, staff_role_filter, staff_hand_filter)
            roster_counts = roster_df["pitcher_name"].value_counts()
            roster_names = roster_counts[roster_counts > 0].index.tolist()
            selected_arms = st.multiselect(
                f"Isolate Specific Pitcher(s) (optional — {len(roster_names)} arms):",
                options=roster_names,
                default=[],
                key="staff_selected_arms",
            )

        df = roster_df[roster_df["pitcher_name"].isin(selected_arms)] if selected_arms else roster_df

        filter_tags = []
        if staff_role_filter != "All Staff":
            filter_tags.append(staff_role_filter)
        if staff_hand_filter != "All":
            filter_tags.append(staff_hand_filter.split()[0])
        if selected_arms:
            filter_tags.append(", ".join(selected_arms[:3]) + ("..." if len(selected_arms) > 3 else ""))
        if filter_tags:
            entity_label = f"{team_label} ({' • '.join(filter_tags)})"

        model_cache_key = f"{model_cache_key}_{staff_role_filter}_{staff_hand_filter}_{'_'.join(sorted(selected_arms))}"

    if df.empty:
        st.warning("No pitches match your current Team Staff sub-filters in the sidebar. Reset one filter to view data.")
        st.stop()

    pitch_list = sorted(df["pitch_name"].dropna().astype(str).unique().tolist())
    opp_list = ["All"] + sorted(df["opp_team"].dropna().astype(str).unique().tolist())

# Build active benchmark bundle (separate from league_bundle so Full League can compare vs. a Specific Team!)
if benchmark_mode == "Off":
    compare_enabled = False
    bench_base = league_bundle
    bench_meta = {
        "bench_label": "MLB Avg",
        "pinned_label": "⚾ MLB LEAGUE AVG",
        "pinned_team_code": "MLB",
        "is_team_benchmark": False,
        "is_self_cmp": False,
    }
elif benchmark_mode == "MLB League Average":
    compare_enabled = league_bundle.get("has_data", False)
    bench_base = league_bundle
    bench_meta = {
        "bench_label": "MLB Avg",
        "pinned_label": "⚾ MLB LEAGUE AVG",
        "pinned_team_code": "MLB",
        "is_team_benchmark": False,
        "is_self_cmp": is_full_league,
    }
else:
    team_bench_bundle = load_team_benchmark_bundle(bench_team_code, tuple(years_list))
    compare_enabled = team_bench_bundle.get("has_data", False)
    if not compare_enabled:
        st.info(f"Could not load benchmark data for **{bench_team_label}** in **{season_label}**.")
    bench_base = team_bench_bundle
    is_self = (
        scope_mode == "Team Pitching Staff"
        and not is_full_league
        and team_code == bench_team_code
        and not selected_arms
    )
    bench_meta = {
        "bench_label": f"{bench_team_code} Staff",
        "pinned_label": f"⚾ {bench_team_code} STAFF AVG",
        "pinned_team_code": bench_team_code,
        "is_team_benchmark": True,
        "is_self_cmp": is_self,
    }

active_bench = {**bench_base, **bench_meta}

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Sequencing Lab",
    "📋 Count Outcomes (BA / Outs)",
    "🧠 Optimal Pitch Call (v2 Matchup)",
    "🎯 Coach vs. Model",
    "👥 Staff Leaderboard",
    "🟩 Command Center",
    "🏟️ Team Stats & Matchups",
])

with tab1:
    render_sequencing_tab(
        df=df,
        entity_label=entity_label,
        season_label=season_label,
        scope_mode=scope_mode,
        is_full_league=is_full_league,
        pitch_list=pitch_list,
        opp_list=opp_list,
        league_bundle=league_bundle,
        bench_bundle=active_bench,
        compare_enabled=compare_enabled,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
    )

with tab2:
    render_count_outcomes_tab(
        df=df,
        entity_label=entity_label,
        is_full_league=is_full_league,
        pitch_list=pitch_list,
        league_bundle=league_bundle,
        bench_bundle=active_bench,
        compare_enabled=compare_enabled,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
    )

with tab3:
    render_optimal_call_tab(
        df=df,
        entity_label=entity_label,
        season_label=season_label,
        years_list=years_list,
        is_full_league=is_full_league,
        league_bundle=league_bundle,
        bench_bundle=active_bench,
        compare_enabled=compare_enabled,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
    )

with tab4:
    render_coach_vs_model_tab(
        df=df,
        entity_label=entity_label,
        model_cache_key=model_cache_key,
        is_full_league=is_full_league,
        league_bundle=league_bundle,
        bench_bundle=active_bench,
        compare_enabled=compare_enabled,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
    )

with tab5:
    render_staff_leaderboard_tab(
        df=df,
        entity_label=entity_label,
        season_label=season_label,
        scope_mode=scope_mode,
        is_full_league=is_full_league,
        league_bundle=league_bundle,
        bench_bundle=active_bench,
        compare_enabled=compare_enabled,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
    )

team_staff_df = df if (scope_mode == "Team Pitching Staff" and not is_full_league) else None
with tab6:
    render_command_board_tab(
        df=df,
        entity_label=entity_label,
        season_label=season_label,
        scope_mode=scope_mode,
        is_full_league=is_full_league,
        pitch_list=pitch_list,
        league_bundle=league_bundle,
        bench_bundle=active_bench,
        compare_enabled=compare_enabled,
        staff_role_filter=staff_role_filter,
        staff_hand_filter=staff_hand_filter,
        team_df=team_staff_df,
        start_dt=start_dt,
        end_dt=end_dt,
    )

with tab7:
    render_team_stats_tab(
        season_label=season_label,
        years_list=years_list,
        league_bundle=league_bundle,
        active_team_code=team_code if (scope_mode == "Team Pitching Staff" and not is_full_league) else "SEA",
    )

_release_memory()
