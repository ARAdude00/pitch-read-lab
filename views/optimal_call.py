import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.constants import (
    BIP_OUT_EVENTS,
    HIT_EVENTS,
    SF_EVENTS,
    SH_EVENTS,
    count_group,
    filter_df_by_role_and_hand,
    fmt_avg,
    fmt_delta_vs_mlb,
    fmt_pct,
    fmt_pct_already100,
)
from src.data_loaders import load_statcast_batter_profiles
from src.glossary import (
    STAT_TOOLTIP_CUE,
    build_column_config,
    col_tip,
    render_stat_key_popover,
)
from src.metrics import (
    compute_league_pitch_benchmarks_for_opt,
    compute_optimal_pitch_call_v2,
    compute_optimal_pitch_call_v2_from_league,
    summarize_pa_group,
)


TAB3_DEFAULTS = {
    "balls": 0,
    "strikes": 0,
    "bases": "Any",
    "score_basis_index": 0,
}


def render_optimal_call_tab(
    df: pd.DataFrame,
    entity_label: str,
    season_label: str,
    years_list: list[int],
    is_full_league: bool,
    league_bundle: dict,
    bench_bundle: dict,
    compare_enabled: bool,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> None:
    st.subheader(f"Optimal Pitch Call (v2 Real Statcast Matchup) — {entity_label}")
    st.caption(
        "Blends the pitcher or staff's Empirical Bayes-shrunk Expected Runs Saved (`xRV/100`, luck-adjusted) or actual `RV/100` "
        "with live Baseball Savant batter pitch-type performance and K-Means plate-discipline archetypes."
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

            bvp_note = ""
            if not is_full_league and not df.empty:
                b_id = int(selected_batter_row["player_id"])
                bvp_df = df[df["batter"] == b_id]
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
            sc1.metric("xwOBA", fmt_avg(selected_batter_row["xwoba"]), help=col_tip("xwOBA"))
            sc2.metric("Chase%", fmt_pct_already100(selected_batter_row["oz_swing_percent"]), help=col_tip("Chase%"))
            sc3.metric("Whiff%", fmt_pct_already100(selected_batter_row["whiff_percent"]), help=col_tip("Whiff%"))
            sc4.metric("BB%", fmt_pct_already100(selected_batter_row["bb_percent"]), help=col_tip("BB%"))
            sc5.metric("vs Fastball", f"{selected_batter_row['fb_rv100']:+.1f}", help=col_tip("vs Fastball"))
            sc6.metric("vs Breaking", f"{selected_batter_row['brk_rv100']:+.1f}", help=col_tip("vs Breaking"))
            sc7.metric("vs Offspeed", f"{selected_batter_row['off_rv100']:+.1f}", help=col_tip("vs Offspeed"))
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
                sc1.metric("Avg xwOBA", fmt_avg(arow["xwOBA"]), help=col_tip("Avg xwOBA"))
                sc2.metric("Avg Chase%", fmt_pct_already100(arow["Chase%"]), help=col_tip("Avg Chase%"))
                sc3.metric("Avg Whiff%", fmt_pct_already100(arow["Whiff%"]), help=col_tip("Avg Whiff%"))
                sc4.metric("Avg BB%", fmt_pct_already100(arow["BB%"]), help=col_tip("BB%"))
                sc5.metric("vs Fastball", f"{arow['vs FB (RV/100)']:+.1f}", help=col_tip("vs Fastball"))
                sc6.metric("vs Breaking", f"{arow['vs Brk (RV/100)']:+.1f}", help=col_tip("vs Breaking"))
                sc7.metric("vs Offspeed", f"{arow['vs Off (RV/100)']:+.1f}", help=col_tip("vs Offspeed"))

    default_hand_idx = 0
    if not is_full_league and not df.empty and matchup_mode == "Specific MLB Hitter" and selected_batter_row is not None:
        bvp_hand = df[df["batter"] == int(selected_batter_row["player_id"])]["stand"].dropna()
        if not bvp_hand.empty and bvp_hand.mode().iloc[0] == "L":
            default_hand_idx = 1

    score_basis = st.radio(
        "Score Pitch Value By:",
        ["Expected (xRV/100 — Luck-Adjusted)", "Actual (RV/100)"],
        index=0,
        horizontal=True,
        key="opt_score_basis",
        help=col_tip("xRV/100"),
    )
    use_xrv = score_basis.startswith("Expected")

    o1, o2, o3, o4 = st.columns(4)
    opt_hand = o1.selectbox("Batter Hand (Platoon Split)", ["R", "L", "All"], index=default_hand_idx, key="opt_hand")
    opt_balls = o2.selectbox("Balls", [0, 1, 2, 3], index=0, key="opt_balls")
    opt_strikes = o3.selectbox("Strikes", [0, 1, 2], index=0, key="opt_strikes")
    opt_bases = o4.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], key="opt_bases")

    if is_full_league:
        opt_df = compute_optimal_pitch_call_v2_from_league(
            co_df=league_bundle["count_outcomes"],
            loc_sample_df=league_bundle["location_sample"],
            batter_hand=opt_hand,
            balls=opt_balls,
            strikes=opt_strikes,
            runners=opt_bases,
            matchup_mode=matchup_mode,
            selected_batter_row=selected_batter_row,
            selected_archetype=selected_archetype,
            statcast_bundle=statcast_bundle,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            use_xrv=use_xrv,
        )
    else:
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
            use_xrv=use_xrv,
        )

    if opt_df.empty:
        st.warning("Not enough pitch data to generate a recommendation for this selection.")
        return

    bench_label = bench_bundle.get("bench_label", "MLB Avg")
    show_mlb_cmp = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not bench_bundle.get("is_self_cmp", False)
    )
    if show_mlb_cmp:
        mlb_bench = compute_league_pitch_benchmarks_for_opt(
            co_df=bench_bundle["count_outcomes"],
            batter_hand=opt_hand,
            balls=opt_balls,
            strikes=opt_strikes,
            runners=opt_bases,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
        )
        if not mlb_bench.empty:
            opt_df = opt_df.merge(mlb_bench, on="Pitch", how="left")
        else:
            show_mlb_cmp = False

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
        f"**Recommended Call ({opt_balls}-{opt_strikes} vs {target_label} | {opt_hand}HB Split | "
        f"{'xRV/100' if use_xrv else 'Actual RV/100'}):**  \n"
        f"**Primary:** {call_str} — **Best Historical Target:** `{top['Best Target']}`"
    )

    active_p_col = "Pitcher xRV/100" if use_xrv else "Pitcher RV/100"
    active_b_col = "MLB xRV/100" if use_xrv else "MLB RV/100"
    active_lbl = "Pitcher Baseline (xRV/100)" if use_xrv else "Pitcher Baseline (RV/100)"

    # Balanced widths so "Statcast Matchup Edge" never truncates at 1280px
    k1, k2, k3, k4 = st.columns([0.98, 1.16, 1.10, 1.02])
    k1.metric(
        "Recommended Mix (#1)",
        f"{top['Optimal Mix %']:.1f}%",
        f"{top['Gap (Opt - Act)']:+.1f}% vs Actual",
        help=col_tip("Recommended Mix (#1)"),
    )
    if show_mlb_cmp and pd.notna(top.get(active_b_col)):
        rv_d, rv_c = fmt_delta_vs_mlb(
            top[active_p_col], top[active_b_col], kind="num", decimals=2, higher_is_better=True, bench_label=bench_label
        )
        k2.metric(active_lbl, f"{top[active_p_col]:+.2f}", delta=rv_d, delta_color=rv_c, help=col_tip(active_lbl))
    else:
        k2.metric(active_lbl, f"{top[active_p_col]:+.2f}", help=col_tip(active_lbl))
    k3.metric("Statcast Matchup Edge", f"{top['Matchup Edge']:+.2f}", help=col_tip("Statcast Matchup Edge"))
    k4.metric("Best Historical Target", top["Best Target"], help=col_tip("Best Historical Target"))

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
        loc_src = (
            filter_df_by_role_and_hand(league_bundle["location_sample"], staff_role_filter, staff_hand_filter)
            if is_full_league
            else df
        )
        map_src = loc_src[loc_src["pitch_name"] == top_pitch_name]
        if opt_hand != "All" and not map_src.empty:
            map_src = map_src[map_src["stand"] == opt_hand]
        grp_src = map_src[map_src["count_grp"] == count_group(opt_balls, opt_strikes)]
        if len(grp_src) >= 15:
            map_src = grp_src
        map_src = map_src.copy()

        fig_t, ax_t = plt.subplots(figsize=(6.5, 5.2))
        if map_src.empty:
            ax_t.text(0.5, 0.5, "No location data for this pitch.", ha="center", va="center", transform=ax_t.transAxes)
            ax_t.set_axis_off()
        else:
            ev_s = map_src["events"].astype(object).fillna("")
            map_src["Outcome"] = np.select(
                [
                    map_src["is_whiff"],
                    map_src["is_called_strike"],
                    ev_s.isin(HIT_EVENTS),
                    ev_s.isin(BIP_OUT_EVENTS | SF_EVENTS | SH_EVENTS),
                ],
                ["Whiff", "Called Strike", "Hit Allowed", "Out in Play"],
                default="Ball / Foul",
            )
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
            sz_bot = float(map_src["sz_bot"].median()) if map_src["sz_bot"].notna().any() else 1.5
            sz_top = float(map_src["sz_top"].median()) if map_src["sz_top"].notna().any() else 3.5
            ax_t.add_patch(
                patches.Rectangle((-0.83, sz_bot), 1.66, sz_top - sz_bot, fill=False, edgecolor="black", linewidth=2)
            )
            ax_t.set_xlim(-2.2, 2.2)
            ax_t.set_ylim(0.5, 4.5)
            ax_t.set_aspect("equal")
            sample_tag = " [sample]" if is_full_league else ""
            ax_t.set_title(
                f"#1 Call Location Map: {top_pitch_name} (n={len(map_src):,}{sample_tag})\n"
                "Green Heat = Whiffs, Called Strikes & Outs"
            )
            ax_t.set_xlabel("Horizontal Position (ft)  [← RHB Box | LHB Box →]")
            ax_t.set_ylabel("Height from Ground (ft)")
            ax_t.legend(loc="upper right", fontsize=8, framealpha=0.9)
        plt.tight_layout()
        st.pyplot(fig_t)
        plt.close(fig_t)

    hdr_opt_c1, hdr_opt_c2 = st.columns([3.15, 0.85])
    hdr_opt_c1.markdown("**Full Matchup Breakdown (Pitcher/Staff Baseline + Real Statcast Hitter Vulnerability)**")
    table_cols = {
        "Pitch": opt_df["Pitch"],
        "Optimal Mix %": opt_df["Optimal Mix %"].map(lambda x: f"{x:.1f}%"),
        "Actual Usage %": opt_df["Actual Usage %"].map(lambda x: f"{x:.1f}%"),
        "Gap": opt_df["Gap (Opt - Act)"].map(lambda x: f"{x:+.1f}%"),
        "Pitcher xRV/100": opt_df["Pitcher xRV/100"].map(lambda x: f"{x:+.2f}"),
        "Pitcher RV/100": opt_df["Pitcher RV/100"].map(lambda x: f"{x:+.2f}"),
    }
    if show_mlb_cmp:
        bench_tag = "xRV/100" if use_xrv else "RV/100"
        table_cols[f"{bench_label} {bench_tag}"] = opt_df[active_b_col].map(
            lambda x: f"{x:+.2f}" if pd.notna(x) else "---"
        )
        table_cols[f"{bench_tag} Edge vs. {bench_label}"] = (opt_df[active_p_col] - opt_df[active_b_col]).map(
            lambda x: f"{x:+.2f}" if pd.notna(x) else "---"
        )
    table_cols["CSW%"] = opt_df["CSW%"].apply(fmt_pct)
    if show_mlb_cmp:
        table_cols[f"{bench_label} CSW%"] = opt_df["MLB CSW%"].apply(fmt_pct)
    table_cols["Whiff%"] = opt_df["Pitcher Whiff%"].apply(fmt_pct)
    if show_mlb_cmp:
        table_cols[f"{bench_label} Whiff%"] = opt_df["MLB Whiff%"].apply(fmt_pct)
    table_cols.update({
        "In-Play%": opt_df["In-Play%"].apply(fmt_pct),
        "Ending BA": opt_df["Ending BA"].apply(fmt_avg),
        "Hitter vs Pitch (RV/100)": opt_df["Hitter Raw RV/100"].map(lambda x: f"{x:+.2f}" if pd.notna(x) else "---"),
        "Matchup Edge": opt_df["Matchup Edge"].map(lambda x: f"{x:+.2f}"),
        "Best Target": opt_df["Best Target"],
        "Hitter Pitches": opt_df["Hitter Pitches"],
        "Hitter Whiff%": opt_df["Hitter Whiff%"].apply(fmt_pct_already100),
    })

    opt_tbl_df = pd.DataFrame(table_cols)
    with hdr_opt_c2:
        render_stat_key_popover(opt_tbl_df.columns)
    st.caption(STAT_TOOLTIP_CUE)
    st.dataframe(
        opt_tbl_df,
        width="stretch",
        hide_index=True,
        column_config=build_column_config(opt_tbl_df.columns),
    )

    if statcast_bundle is not None:
        with st.expander("🔍 Explore All 5 Data-Driven MLB Hitter Archetypes (K-Means Clusters)", expanded=False):
            cs_disp = statcast_bundle["cluster_summary"].copy()
            for col_p in ("Chase%", "Whiff%", "Z-Whiff%", "BB%", "Barrel%"):
                cs_disp[col_p] = cs_disp[col_p].apply(fmt_pct_already100)
            cs_disp["xwOBA"] = cs_disp["xwOBA"].apply(fmt_avg)
            for col_rv in ("vs FB (RV/100)", "vs Brk (RV/100)", "vs Off (RV/100)"):
                cs_disp[col_rv] = cs_disp[col_rv].map(lambda x: f"{x:+.2f}" if pd.notna(x) else "---")
            st.caption(STAT_TOOLTIP_CUE)
            st.dataframe(
                cs_disp,
                width="stretch",
                hide_index=True,
                column_config=build_column_config(cs_disp.columns),
            )
            st.caption(
                "Clustered via K-Means on standardized Baseball Savant Chase%, Whiff%, Zone-Whiff%, BB%, Barrel%, "
                "and Fastball/Breaking/Offspeed Run Values across all qualified MLB hitters in the selected Data Window."
            )
