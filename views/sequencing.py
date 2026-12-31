from collections.abc import MutableMapping

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.constants import (
    apply_base_filter,
    fmt_avg,
    fmt_delta_vs_mlb,
    fmt_num,
    fmt_pct,
    fmt_signed,
)
from src.glossary import (
    STAT_TOOLTIP_CUE,
    build_column_config,
    col_tip,
    render_stat_key_popover,
)
from src.metrics import (
    filter_league_df,
    reaggregate_sequencing,
    summarize_pitch_group,
)
from src.outcome_story import (
    TAB1_VIEWS,
    build_outcome_story_figure,
    build_pitch_story_table,
    build_pitch_table_column_config,
    render_view_switcher,
)

TAB1_DEFAULTS = {
    "batter_hand": "All",
    "balls": "0",
    "strikes": "0",
    "outs": "Any",
    "bases": "Any",
    "tto": "Any",
    "prev_pitch": "First Pitch of AB",
    "prev_height": "Any",
    "prev_result": "Any",
    "opp_team": "All",
}


def sync_tab1_first_pitch_filters(state: MutableMapping) -> bool:
    """Auto-reset First Pitch of AB previous-pitch filters to Any when count leaves 0-0."""
    balls = str(state.get("t1_balls", TAB1_DEFAULTS["balls"]))
    strikes = str(state.get("t1_strikes", TAB1_DEFAULTS["strikes"]))
    cur_count = (balls, strikes)
    last_count = state.get("_t1_last_count", (TAB1_DEFAULTS["balls"], TAB1_DEFAULTS["strikes"]))
    changed = False
    if cur_count == ("0", "0"):
        state["_t1_prev_auto_reset"] = False
    elif cur_count != last_count:
        for prev_key in ("t1_prev_p", "t1_prev_h", "t1_prev_r"):
            if state.get(prev_key) == "First Pitch of AB":
                state[prev_key] = "Any"
                changed = True
        if changed:
            state["_t1_prev_auto_reset"] = True
    state["_t1_last_count"] = cur_count
    return changed


def _on_t1_count_change() -> None:
    sync_tab1_first_pitch_filters(st.session_state)


def _on_t1_prev_change() -> None:
    st.session_state["_t1_prev_auto_reset"] = False


def render_sequencing_tab(
    df: pd.DataFrame,
    entity_label: str,
    season_label: str,
    scope_mode: str,
    is_full_league: bool,
    pitch_list: list[str],
    opp_list: list[str],
    league_bundle: dict,
    bench_bundle: dict,
    compare_enabled: bool,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> None:
    if is_full_league:
        total_p = int(
            filter_league_df(
                league_bundle["sequencing"],
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
            )["pitches"].sum()
        )
        st.subheader(f"{entity_label} — {season_label} ({total_p:,} total MLB pitches)")
        st.caption("Powered by pre-aggregated Statcast league tables (heatmaps use a stratified full-league sample).")
    else:
        n_arms_total = int(df["pitcher"].nunique())
        arms_suffix = f" across {n_arms_total} pitchers" if scope_mode == "Team Pitching Staff" else ""
        st.subheader(f"{entity_label} — {season_label} ({len(df):,} total pitches{arms_suffix})")

    disabled_note = "Not segmented in pre-aggregated Full League mode." if is_full_league else None

    prev_p_opts = ["Any", "First Pitch of AB"] + pitch_list
    if "t1_prev_p" in st.session_state and st.session_state["t1_prev_p"] not in prev_p_opts:
        cur_c = (
            str(st.session_state.get("t1_balls", TAB1_DEFAULTS["balls"])),
            str(st.session_state.get("t1_strikes", TAB1_DEFAULTS["strikes"])),
        )
        st.session_state["t1_prev_p"] = "First Pitch of AB" if cur_c == ("0", "0") else "Any"
    if "t1_opp" in st.session_state and st.session_state["t1_opp"] not in opp_list:
        st.session_state["t1_opp"] = "All"

    sync_tab1_first_pitch_filters(st.session_state)

    st.markdown("**Game Situation**")
    r1c1, r1c2, r1c3, r1c4, r1c5, r1c6 = st.columns(6)
    batter_hand = r1c1.selectbox("Batter Hand", ["All", "R", "L"], index=0, key="t1_hand")
    balls = r1c2.selectbox("Balls", ["Any", "0", "1", "2", "3"], index=1, key="t1_balls", on_change=_on_t1_count_change)
    strikes = r1c3.selectbox("Strikes", ["Any", "0", "1", "2"], index=1, key="t1_strikes", on_change=_on_t1_count_change)
    outs = r1c4.selectbox("Outs", ["Any", "0", "1", "2"], index=0, key="t1_outs", disabled=is_full_league, help=disabled_note)
    runners = r1c5.selectbox("Bases", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], index=0, key="t1_bases")
    tto = r1c6.selectbox("Times Thru Order", ["Any", "1st", "2nd", "3rd+"], index=0, key="t1_tto", disabled=is_full_league, help=disabled_note or col_tip("TTO"))

    st.markdown("**Previous Pitch & Matchup Context**")
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    default_prev = prev_p_opts.index("First Pitch of AB") if "First Pitch of AB" in prev_p_opts else 0
    prev_pitch = r2c1.selectbox("Previous Pitch", prev_p_opts, index=default_prev, key="t1_prev_p", on_change=_on_t1_prev_change)
    prev_height = r2c2.selectbox(
        "Previous Pitch Height",
        ["Any", "Up / Elevated", "Middle", "Down / Low", "First Pitch of AB"],
        index=0,
        key="t1_prev_h",
        on_change=_on_t1_prev_change,
    )
    prev_result = r2c3.selectbox(
        "Previous Pitch Result",
        ["Any", "Ball", "Called Strike", "Whiff", "Foul", "First Pitch of AB"],
        index=0,
        key="t1_prev_r",
        on_change=_on_t1_prev_change,
    )
    opp_team = r2c4.selectbox("Opponent Team", opp_list, index=0, key="t1_opp", disabled=is_full_league, help=disabled_note)

    st.session_state["_t1_last_count"] = (balls, strikes)
    if st.session_state.get("_t1_prev_auto_reset", False):
        st.caption("ℹ️ Auto-switched Previous Pitch filter from **First Pitch of AB** to **Any** for non-`0-0` count.")

    # Compute entity metrics & mix
    sub = pd.DataFrame()
    if is_full_league:
        seq_slice = filter_league_df(
            league_bundle["sequencing"],
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
            balls=balls,
            strikes=strikes,
            prev_pitch=prev_pitch,
            prev_height=prev_height,
            prev_result=prev_result,
        )
        overall_m, by_pitch_df = reaggregate_sequencing(seq_slice)
        n = overall_m["Pitches"]
        if n > 0:
            mix = by_pitch_df.set_index("Pitch Type")["Usage%"].round(1)
            heat_base = filter_league_df(
                league_bundle["location_sample"],
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                batter_hand=batter_hand,
                runners=runners,
                balls=balls,
                strikes=strikes,
                prev_pitch=prev_pitch,
                prev_height=prev_height,
                prev_result=prev_result,
            )
            if len(heat_base) < 15:
                heat_base = filter_league_df(
                    league_bundle["location_sample"],
                    staff_role_filter=staff_role_filter,
                    staff_hand_filter=staff_hand_filter,
                    batter_hand=batter_hand,
                    balls=balls,
                    strikes=strikes,
                )
        else:
            mix = pd.Series(dtype=float)
            heat_base = pd.DataFrame()
    else:
        sub = df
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
        if n > 0:
            vc_mix = sub["pitch_name"].value_counts(normalize=True)
            mix = vc_mix[vc_mix > 0].mul(100).round(1)
            mix.index = mix.index.astype(str)
            mix = mix.sort_values(ascending=False)
            overall_m = summarize_pitch_group(sub)
            seq_rows = []
            for p_name, grp in sub.groupby("pitch_name", observed=True):
                pg = summarize_pitch_group(grp)
                pg["Pitch Type"] = p_name
                pg["Usage%"] = len(grp) / n * 100.0
                seq_rows.append(pg)
            by_pitch_df = pd.DataFrame(seq_rows).sort_values("Pitches", ascending=False).reset_index(drop=True)
            heat_base = sub
        else:
            overall_m = {}
            by_pitch_df = pd.DataFrame()
            mix = pd.Series(dtype=float)
            heat_base = pd.DataFrame()

    if n == 0:
        st.info("No pitches matched that exact combination. Try setting one filter back to **Any** or widening the Data Window in the sidebar.")
        return

    if n < 15:
        st.warning(f"Small sample size ({n} pitches). Consider loosening one filter or switching to 2–3 Seasons in the sidebar.")

    # Aligned benchmark (MLB Avg or Specific MLB Team)
    bench_label = bench_bundle.get("bench_label", "MLB Avg")
    show_mlb_cmp = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not bench_bundle.get("is_self_cmp", False)
    )
    mlb_overall = {}
    mlb_by_pitch = pd.DataFrame()
    if show_mlb_cmp:
        mlb_seq_slice = filter_league_df(
            bench_bundle["sequencing"],
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=batter_hand,
            runners=runners,
            balls=balls,
            strikes=strikes,
            prev_pitch=prev_pitch,
            prev_height=prev_height,
            prev_result=prev_result,
        )
        if not mlb_seq_slice.empty:
            mlb_overall, mlb_by_pitch = reaggregate_sequencing(mlb_seq_slice)
        else:
            show_mlb_cmp = False

    # Two clean summary rows (4 + 3) so zero delta text ellipsizes at 1280px
    m1, m2, m3, m4 = st.columns(4)
    p_delta = f"{int(sub['pitcher'].nunique())} pitchers" if (not is_full_league and scope_mode == "Team Pitching Staff") else None
    m1.metric("Matching Pitches", f"{n:,}", delta=p_delta, delta_color="off", help=col_tip("Matching Pitches"))
    m2.metric("Most Likely Next Pitch", f"{mix.index[0]} ({mix.iloc[0]:.1f}%)", help=col_tip("Most Likely Next Pitch"))

    if show_mlb_cmp:
        st_d, st_c = fmt_delta_vs_mlb(
            overall_m.get("Strike%"), mlb_overall.get("Strike%"), kind="pct", higher_is_better=True, bench_label=bench_label
        )
        m3.metric("Overall Strike%", fmt_pct(overall_m.get("Strike%")), delta=st_d, delta_color=st_c, help=col_tip("Overall Strike%"))
        xrv_d, xrv_c = fmt_delta_vs_mlb(
            overall_m.get("xRV/100"), mlb_overall.get("xRV/100"), kind="num", decimals=2, higher_is_better=True, bench_label=bench_label
        )
        m4.metric("Expected Runs Saved (xRV/100)", fmt_signed(overall_m.get("xRV/100"), decimals=2), delta=xrv_d, delta_color=xrv_c, help=col_tip("xRV/100"))
    else:
        st_sub = f"CS {fmt_pct(overall_m.get('CS%'))} + Sw {fmt_pct(overall_m.get('Swing%'))}"
        m3.metric("Overall Strike%", fmt_pct(overall_m.get("Strike%")), delta=st_sub, delta_color="off", help=col_tip("Overall Strike%"))
        rv_sub = f"Actual RV/100: {fmt_signed(overall_m.get('RV/100'), decimals=2)}" if pd.notna(overall_m.get("RV/100")) else None
        m4.metric("Expected Runs Saved (xRV/100)", fmt_signed(overall_m.get("xRV/100"), decimals=2), delta=rv_sub, delta_color="off", help=col_tip("xRV/100"))

    m5, m6, m7 = st.columns(3)
    if show_mlb_cmp:
        wh_d, wh_c = fmt_delta_vs_mlb(
            overall_m["Whiff%"], mlb_overall.get("Whiff%"), kind="pct", higher_is_better=True, bench_label=bench_label
        )
        ip_d, _ = fmt_delta_vs_mlb(
            overall_m.get("In-Play%"), mlb_overall.get("In-Play%"), kind="pct", higher_is_better=False, bench_label=bench_label
        )
        ba_d, ba_c = fmt_delta_vs_mlb(
            overall_m["BA"], mlb_overall.get("BA"), kind="avg", higher_is_better=False, bench_label=bench_label
        )
        m5.metric("Whiff / Swing Rate", fmt_pct(overall_m["Whiff%"]), delta=wh_d, delta_color=wh_c, help=col_tip("Whiff / Swing Rate"))
        m6.metric("In-Play Rate (In-Play%)", fmt_pct(overall_m.get("In-Play%")), delta=ip_d, delta_color="off", help=col_tip("In-Play%"))
        m7.metric("Batting Average (BA)", fmt_avg(overall_m["BA"]), delta=ba_d, delta_color=ba_c, help=col_tip("BA"))
    else:
        m5.metric(
            "Whiff / Swing Rate",
            fmt_pct(overall_m["Whiff%"]),
            delta=f"{overall_m['Whiffs']:,} whiffs / {overall_m['Swings']:,} swings",
            delta_color="off",
            help=col_tip("Whiff / Swing Rate"),
        )
        m6.metric(
            "In-Play Rate (In-Play%)",
            fmt_pct(overall_m.get("In-Play%")),
            delta=f"{overall_m['BIP']:,} BIP / {n:,} pitches",
            delta_color="off",
            help=col_tip("In-Play%"),
        )
        ba_delta = (
            f"{overall_m['Hits']}-for-{overall_m['AB']} ({overall_m['PA']} PA ended)"
            if overall_m["AB"] > 0
            else f"{overall_m['PA']} PA ended"
        )
        m7.metric("Batting Average (BA)", fmt_avg(overall_m["BA"]), delta=ba_delta, delta_color="off", help=col_tip("BA"))

    # Ball-in-Play Exit Data (two clean 3-card rows so zero labels ellipsize at 1280px)
    st.markdown("**Ball-in-Play (BIP) Exit Data**")
    b1, b2, b3 = st.columns(3)
    b4, b5, b6 = st.columns(3)
    b1.metric("Balls in Play (BIP)", f"{overall_m['BIP']:,}", help=col_tip("BIP"))

    if show_mlb_cmp:
        ev_d, ev_c = fmt_delta_vs_mlb(
            overall_m["Avg_EV"], mlb_overall.get("Avg_EV"), kind="num", suffix=" mph", higher_is_better=False, bench_label=bench_label
        )
        hh_d, hh_c = fmt_delta_vs_mlb(
            overall_m["HardHit%"], mlb_overall.get("HardHit%"), kind="pct", higher_is_better=False, bench_label=bench_label
        )
        br_d, br_c = fmt_delta_vs_mlb(
            overall_m["Barrel%"], mlb_overall.get("Barrel%"), kind="pct", higher_is_better=False, bench_label=bench_label
        )
        xb_d, xb_c = fmt_delta_vs_mlb(
            overall_m["BIP_xBA"], mlb_overall.get("BIP_xBA"), kind="avg", higher_is_better=False, bench_label=bench_label
        )
        b2.metric("Avg Exit Velo", fmt_num(overall_m["Avg_EV"], " mph"), delta=ev_d, delta_color=ev_c, help=col_tip("Avg Exit Velo"))
        b3.metric("Hard-Hit% (95+ mph)", fmt_pct(overall_m["HardHit%"]), delta=hh_d, delta_color=hh_c, help=col_tip("Hard-Hit%"))
        b4.metric("Barrel%", fmt_pct(overall_m["Barrel%"]), delta=br_d, delta_color=br_c, help=col_tip("Barrel%"))
        b5.metric("BIP xBA", fmt_avg(overall_m["BIP_xBA"]), delta=xb_d, delta_color=xb_c, help=col_tip("BIP xBA"))
        b6.metric("Avg Launch Angle", fmt_num(overall_m["Avg_LA"], "°"), help=col_tip("Avg Launch Angle"))
        st.caption(
            f"Sample context: {overall_m['Whiffs']:,}/{overall_m['Swings']:,} whiffs/swings • "
            f"{overall_m['Hits']}-for-{overall_m['AB']} ({overall_m['PA']} PA ended) • "
            f"Max EV {fmt_num(overall_m['Max_EV'], ' mph')} • GB {fmt_pct(overall_m['GB%'])} | LD {fmt_pct(overall_m['LD%'])} • "
            f"{bench_label} benchmark n={mlb_overall.get('Pitches', 0):,} pitches (green = better for pitcher)"
        )
    else:
        ev_delta = f"Max {overall_m['Max_EV']:.1f} mph" if pd.notna(overall_m["Max_EV"]) else None
        gb_ld_delta = (
            f"GB {fmt_pct(overall_m['GB%'])} | LD {fmt_pct(overall_m['LD%'])}"
            if pd.notna(overall_m["GB%"])
            else None
        )
        b2.metric("Avg Exit Velo", fmt_num(overall_m["Avg_EV"], " mph"), delta=ev_delta, delta_color="off", help=col_tip("Avg Exit Velo"))
        b3.metric("Hard-Hit% (95+ mph)", fmt_pct(overall_m["HardHit%"]), help=col_tip("Hard-Hit%"))
        b4.metric("Barrel%", fmt_pct(overall_m["Barrel%"]), help=col_tip("Barrel%"))
        b5.metric("BIP xBA", fmt_avg(overall_m["BIP_xBA"]), delta=gb_ld_delta, delta_color="off", help=col_tip("BIP xBA"))
        b6.metric("Avg Launch Angle", fmt_num(overall_m["Avg_LA"], "°"), help=col_tip("Avg Launch Angle"))

    focus_opts = ["All"] + sorted(by_pitch_df["Pitch Type"].unique().tolist())
    map_focus = st.radio("Focus Location Heatmap on:", focus_opts, horizontal=True, key="t1_heat_focus")
    heat_df = heat_base if (heat_base.empty or map_focus == "All") else heat_base[heat_base["pitch_name"] == map_focus]

    col_left, col_right = st.columns(2)
    with col_left:
        mix_labels = [str(x) for x in mix.index.tolist()]
        mix_vals = mix.values.astype(float)
        fig1, ax1 = plt.subplots(figsize=(6.5, 5))
        sns.barplot(x=mix_vals, y=mix_labels, order=mix_labels, ax=ax1, palette="viridis", hue=mix_labels, legend=False)
        mlb_usage_map = {}
        if show_mlb_cmp and not mlb_by_pitch.empty:
            mlb_usage_map = mlb_by_pitch.set_index("Pitch Type")["Usage%"].to_dict()
            mlb_x = [mlb_usage_map.get(p, 0.0) for p in mix_labels]
            mlb_y = np.arange(len(mix_labels))
            ax1.scatter(
                mlb_x,
                mlb_y,
                marker="D",
                s=65,
                color="#111111",
                edgecolor="white",
                linewidth=0.9,
                zorder=5,
                label=f"{bench_label} Usage",
            )
            ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

        max_x = max(float(mix_vals.max()), max(mlb_usage_map.values(), default=0.0))
        ax1.set_xlim(0, max(50.0, min(115.0, max_x + 16.0)))
        ax1.set_title(f"{entity_label} — Next Pitch Mix (n={n:,})")
        ax1.set_xlabel("Usage (%)")
        ax1.set_ylabel("")
        for i, (p_lbl, v) in enumerate(zip(mix_labels, mix_vals)):
            txt_x = max(v, mlb_usage_map.get(p_lbl, 0.0)) + 1.8 if show_mlb_cmp else v + 1.5
            ax1.text(txt_x, i, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_right:
        fig2, ax2 = plt.subplots(figsize=(6.5, 5.5))
        if heat_df.empty:
            ax2.text(0.5, 0.5, "No sampled pitch locations match this filter.", ha="center", va="center", transform=ax2.transAxes)
            ax2.set_axis_off()
        else:
            plot_pts = (heat_df.sample(1500, random_state=42) if len(heat_df) > 1500 else heat_df).copy()
            plot_pts["pitch_name"] = plot_pts["pitch_name"].astype(str)
            if plot_pts["pitch_name"].nunique() > 7:
                top7 = plot_pts["pitch_name"].value_counts().head(7).index
                plot_pts["pitch_legend"] = np.where(plot_pts["pitch_name"].isin(top7), plot_pts["pitch_name"], "Other")
                hue_col = "pitch_legend"
            else:
                hue_col = "pitch_name"
            n_leg = int(plot_pts[hue_col].nunique())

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
                hue=hue_col, s=40 if len(plot_pts) > 400 else 55,
                alpha=0.65 if len(plot_pts) > 400 else 0.85,
                edgecolor="white", linewidth=0.4, ax=ax2,
            )
            sz_bot = float(heat_df["sz_bot"].median()) if heat_df["sz_bot"].notna().any() else 1.5
            sz_top = float(heat_df["sz_top"].median()) if heat_df["sz_top"].notna().any() else 3.5
            ax2.add_patch(
                patches.Rectangle((-0.83, sz_bot), 1.66, sz_top - sz_bot, fill=False, edgecolor="black", linewidth=2)
            )
            ax2.set_xlim(-2.2, 2.2)
            ax2.set_ylim(0.4, 4.85)
            ax2.set_aspect("equal")
            sample_tag = " [stratified sample]" if is_full_league else ""
            ax2.set_title(f"Catcher's View Location (n={len(heat_df):,}{sample_tag})")
            ax2.set_xlabel("Horizontal Position (ft)  [← RHB Box | LHB Box →]")
            ax2.set_ylabel("Height from Ground (ft)")
            ax2.legend(loc="upper right", fontsize=7.5, ncol=2 if n_leg > 5 else 1, framealpha=0.92)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    # 100-Pitch Outcome Story Chart (Plotly) directly above per-pitch breakdown
    st.divider()
    st.markdown("**100-Pitch Outcome Story by Next Pitch Type**")
    fig_story, degraded_hh = build_outcome_story_figure(
        by_pitch_df,
        title=f"Every Next Pitch Accounted For (n={n:,}) — Hover Any Segment for Details",
    )
    st.plotly_chart(fig_story, width="stretch", config={"displayModeBar": False})
    if degraded_hh:
        st.caption("Note: 95+ mph hard-hit split is unavailable in this pre-aggregated source, so all balls in play are combined.")

    # Focused 3-View Breakdown Table with inline benchmark diffs (zero horizontal clipping)
    st.markdown("**Results & Ball-in-Play Exit Data by Next Pitch Type**")
    view_c, diff_c = st.columns([3.1, 1.15])
    with view_c:
        active_view = render_view_switcher(TAB1_VIEWS, key="t1_table_view")
    show_tbl_diff = False
    if show_mlb_cmp and not mlb_by_pitch.empty:
        show_tbl_diff = diff_c.toggle(f"Show Diff vs. {bench_label}", value=True, key="t1_show_diff")

    active_cnt_str = f"{balls}-{strikes}" if (balls != "Any" and strikes != "Any") else None
    seq_tbl_df, seq_styled_df, tbl_meta = build_pitch_story_table(
        by_pitch_df=by_pitch_df,
        view_name=active_view,
        bench_by_pitch_df=mlb_by_pitch if show_tbl_diff else None,
        show_diff=show_tbl_diff,
        count_str=active_cnt_str,
        overall_baseline=overall_m,
        bench_overall=mlb_overall if show_tbl_diff else None,
        include_baseline_row=True,
    )
    cue_c, key_c = st.columns([3.15, 0.85])
    cue_c.caption(STAT_TOOLTIP_CUE)
    with key_c:
        render_stat_key_popover(seq_tbl_df.columns)

    st.dataframe(
        seq_styled_df,
        width="stretch",
        hide_index=True,
        column_config=build_pitch_table_column_config(seq_tbl_df.columns, show_diff=show_tbl_diff),
    )

    notes = []
    if active_view in ("Pitch Story", "100% Pitch Breakdown"):
        notes.append("Pinned **⚾ All Pitches (Baseline)** row sets the situation norm; `Strike% vs. Count Avg` shows pp above/below it.")
    if active_view == "100% Pitch Breakdown":
        notes.append("Every pitch thrown is accounted for: `Ball% + Called Strike% + Whiff% (All) + Foul% + In-Play% = 100%`.")
    if show_tbl_diff:
        notes.append(f"Inline diffs compare directly vs. **{bench_label}** (`pp` = percentage points; green = better for pitcher, red = worse).")
    if tbl_meta["has_low_sample"]:
        notes.append(f"`*` Low sample (< {tbl_meta['low_sample_pitches']} pitches or < {tbl_meta['low_sample_bip']} BIP) — interpret cautiously; strong highlights suppressed.")
    if notes:
        st.caption(" • ".join(notes))
