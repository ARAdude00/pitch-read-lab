import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.constants import COUNT_GROUPS, fmt_avg, fmt_delta_vs_mlb, fmt_pct, fmt_signed
from src.glossary import (
    STAT_TOOLTIP_CUE,
    build_column_config,
    col_tip,
    render_stat_key_popover,
)
from src.metrics import (
    compute_leaderboard_league_avg_row,
    filter_league_df,
    reaggregate_leaderboard_table,
    summarize_pitch_group,
)

SORT_SPEC = {
    "Pitches (High → Low)": ("Pitches", False),
    "xRV / 100 (Best → Worst)": ("xRV/100", False),
    "Runs Saved / 100 (Best → Worst)": ("Runs Saved/100", False),
    "xwOBA Allowed (Low → High)": ("xwOBA", True),
    "BA Allowed (Low → High)": ("BA", True),
    "Strike% (High → Low)": ("Strike%", False),
    "Whiff% (High → Low)": ("Whiff%", False),
    "CSW% (High → Low)": ("CSW%", False),
    "K% (High → Low)": ("K%", False),
    "Avg Exit Velo (Low → High)": ("Avg EV", True),
    "Hard-Hit% (Low → High)": ("Hard-Hit%", True),
}

PCT_COLS = {"Strike%", "Whiff%", "CSW%", "K%", "BB%", "Hard-Hit%", "Barrel%"}


def _format_display_table(raw_df: pd.DataFrame, is_team_mode: bool) -> pd.DataFrame:
    cols = {}
    if is_team_mode:
        cols["Team"] = raw_df["Team"]
    else:
        cols["Pitcher"] = raw_df["Pitcher"]
        if "Team" in raw_df.columns:
            cols["Team"] = raw_df["Team"]
        cols["Role"] = raw_df["Role"]
        cols["Throws"] = raw_df["Throws"]

    cols.update({
        "Pitches": raw_df["Pitches"].astype(int),
        "PA": raw_df["PA"].astype(int),
        "BA": raw_df["BA"].round(3),
        "OBP": raw_df["OBP"].round(3),
        "xwOBA": raw_df["xwOBA"].round(3),
        "K%": (raw_df["K%"] * 100.0).round(1),
        "BB%": (raw_df["BB%"] * 100.0).round(1),
        "Strike%": (raw_df["Strike%"] * 100.0).round(1),
        "Whiff%": (raw_df["Whiff%"] * 100.0).round(1),
        "CSW%": (raw_df["CSW%"] * 100.0).round(1),
        "Avg EV (mph)": raw_df["Avg EV"].round(1),
        "Hard-Hit%": (raw_df["Hard-Hit%"] * 100.0).round(1),
        "Barrel%": (raw_df["Barrel%"] * 100.0).round(1),
        "Runs Saved/100": raw_df["Runs Saved/100"].round(2),
        "xRV/100": raw_df["xRV/100"].round(2),
        "Primary Pitch": raw_df["Primary Pitch"],
    })
    return pd.DataFrame(cols)


STYLER_FORMATS = {
    "Pitches": "{:,}",
    "PA": "{:,}",
    "BA": "{:.3f}",
    "OBP": "{:.3f}",
    "xwOBA": "{:.3f}",
    "K%": "{:.1f}%",
    "BB%": "{:.1f}%",
    "Strike%": "{:.1f}%",
    "Whiff%": "{:.1f}%",
    "CSW%": "{:.1f}%",
    "Avg EV (mph)": "{:.1f}",
    "Hard-Hit%": "{:.1f}%",
    "Barrel%": "{:.1f}%",
    "Runs Saved/100": "{:+.2f}",
    "xRV/100": "{:+.2f}",
}


def _highlight_bench_row(row: pd.Series, id_col: str, pinned_label: str) -> list[str]:
    val = str(row.get(id_col, ""))
    if val == pinned_label:
        return ["background-color: rgba(76, 120, 168, 0.22); font-weight: 700;" for _ in row]
    if val == "⭐ STAFF TOTAL":
        return ["background-color: rgba(44, 160, 44, 0.16); font-weight: 700;" for _ in row]
    return ["" for _ in row]


def _render_leaderboard_chart(
    chart_df: pd.DataFrame,
    label_col: str,
    s_col: str,
    lb_sort: str,
    mlb_avg_row: dict | None,
    is_team_mode: bool,
    bench_label: str = "MLB Avg",
    is_team_bench: bool = False,
) -> None:
    if chart_df.empty:
        return

    fig_lb, ax_lb = plt.subplots(figsize=(10.5, max(3.8, len(chart_df) * 0.42)))
    vals = chart_df[s_col].values.astype(float)
    is_pct = s_col in PCT_COLS
    plot_vals = vals * 100.0 if is_pct else vals

    if is_team_mode:
        bar_colors = ["#4c78a8"] * len(chart_df)
        title_suffix = ""
    else:
        bar_colors = ["#1f77b4" if r == "SP" else "#2ca02c" for r in chart_df["Role"]]
        title_suffix = "  (Blue = SP | Green = RP)"

    ax_lb.barh(chart_df[label_col], plot_vals, color=bar_colors)
    ax_lb.invert_yaxis()
    ax_lb.set_title(f"Top {len(chart_df)} {'Teams' if is_team_mode else 'Pitchers'} — {lb_sort}{title_suffix}")
    ax_lb.set_xlabel(f"{s_col} (%)" if is_pct else s_col)

    # Dashed vertical benchmark reference line
    ref_val = None
    ref_lbl = ""
    if mlb_avg_row is not None and pd.notna(mlb_avg_row.get(s_col)):
        if s_col == "Pitches" and is_team_mode:
            if is_team_bench:
                ref_val = float(mlb_avg_row["Pitches"])
                ref_lbl = f"{bench_label} ({int(round(ref_val)):,})"
            else:
                ref_val = float(mlb_avg_row["Pitches"]) / 30.0
                ref_lbl = f"MLB Team Avg ({int(round(ref_val)):,})"
        elif s_col != "Pitches":
            ref_val = float(mlb_avg_row[s_col]) * (100.0 if is_pct else 1.0)
            if s_col in ("BA", "OBP", "xwOBA"):
                ref_lbl = f"{bench_label} ({fmt_avg(ref_val)})"
            elif is_pct:
                ref_lbl = f"{bench_label} ({ref_val:.1f}%)"
            elif s_col in ("Runs Saved/100", "xRV/100"):
                ref_lbl = f"{bench_label} ({ref_val:+.2f})"
            else:
                ref_lbl = f"{bench_label} ({ref_val:.1f})"
        if ref_val is not None:
            ax_lb.axvline(ref_val, color="#d62728", linestyle="--", linewidth=1.7, label=ref_lbl, zorder=4)
            ax_lb.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    min_v = min(0.0, float(np.nanmin(plot_vals)) * 1.18) if len(plot_vals) > 0 else 0.0
    max_v = max(float(np.nanmax(plot_vals)) * 1.16, 0.01) if len(plot_vals) > 0 else 1.0
    if ref_val is not None:
        max_v = max(max_v, ref_val * 1.12)
        min_v = min(min_v, ref_val * 1.12 if ref_val < 0 else min_v)
    ax_lb.set_xlim(min_v, max_v)

    max_abs = float(np.nanmax(np.abs(plot_vals))) if len(plot_vals) > 0 else 1.0
    offset = max(max_abs * 0.015, 0.008)
    for i, v in enumerate(plot_vals):
        if s_col in ("BA", "OBP", "xwOBA"):
            lbl = fmt_avg(v)
        elif is_pct:
            lbl = f"{v:.1f}%"
        elif s_col in ("Runs Saved/100", "xRV/100"):
            lbl = f"{v:+.2f}"
        elif s_col == "Pitches":
            lbl = f"{int(v):,}"
        else:
            lbl = f"{v:.1f}"
        ax_lb.text(
            v + (offset if v >= 0 else -offset),
            i,
            lbl,
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8.4,
            fontweight="bold",
        )
    plt.tight_layout()
    st.pyplot(fig_lb)
    plt.close(fig_lb)


def render_staff_leaderboard_tab(
    df: pd.DataFrame,
    entity_label: str,
    season_label: str,
    scope_mode: str,
    is_full_league: bool,
    league_bundle: dict,
    bench_bundle: dict,
    compare_enabled: bool,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> None:
    if scope_mode != "Team Pitching Staff":
        st.info(
            "Switch **Analyze** in the left sidebar to **Team Pitching Staff** to load **All MLB (Full League)** "
            "or any MLB club's pitching roster, filter by Starters/Relievers or RHP/LHP, and compare side-by-side here."
        )
        return

    st.subheader(f"{entity_label} — Pitching Staff Leaderboard ({season_label})")
    st.caption("Compare and sort across pitch mix, whiff rate, traditional BA/OBP, xwOBA, exit data, Runs Saved/100, and luck-adjusted xRV/100.")

    is_team_mode = False
    if is_full_league:
        lb_mode = st.radio(
            "Leaderboard Mode:",
            ["All 30 MLB Teams", "All Qualified MLB Pitchers"],
            horizontal=True,
            key="lb_full_mode",
        )
        is_team_mode = lb_mode == "All 30 MLB Teams"

    sf1, sf2, sf3, sf4 = st.columns([1.1, 1.35, 1.65, 1.15])
    lb_hand = sf1.selectbox("vs Batter Hand", ["All", "R", "L"], key="lb_hand")
    lb_count = sf2.selectbox("Count Leverage", COUNT_GROUPS, key="lb_count")
    lb_sort = sf3.selectbox("Sort Staff By", list(SORT_SPEC.keys()), key="lb_sort")

    if is_full_league and is_team_mode:
        min_p_lb = sf4.slider("Min Pitches", min_value=100, max_value=15000, value=1000, step=100, key="lb_min_p_team")
    elif is_full_league:
        min_p_lb = sf4.slider("Min Pitches", min_value=50, max_value=3000, value=250, step=50, key="lb_min_p_mlb")
    else:
        min_p_lb = sf4.slider("Min Pitches", min_value=10, max_value=500, value=100, step=10, key="lb_min_p")

    if is_full_league:
        src_tbl = league_bundle["team_staff_summary"] if is_team_mode else league_bundle["pitcher_leaderboard"]
        filtered_src = filter_league_df(
            src_tbl,
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=lb_hand,
            count_grp=lb_count,
        )
        lb_raw = reaggregate_leaderboard_table(
            filtered_src,
            entity_col="pitching_team" if is_team_mode else "pitcher",
            min_pitches=min_p_lb,
        )
    else:
        lb_df = df
        if lb_hand != "All":
            lb_df = lb_df[lb_df["stand"] == lb_hand]
        if lb_count != "All Counts":
            lb_df = lb_df[lb_df["count_grp"] == lb_count]

        team_tot_pg = summarize_pitch_group(lb_df) if not lb_df.empty else None
        staff_rows = []
        for (_, pname), grp in lb_df.groupby(["pitcher", "pitcher_name"], observed=True):
            if len(grp) < min_p_lb:
                continue
            pg = summarize_pitch_group(grp)
            vc_p = grp["pitch_name"].value_counts()
            top_p = f"{vc_p.index[0]} ({vc_p.iloc[0] / len(grp) * 100:.0f}%)"
            role_mode = grp["role_code"].mode().iloc[0] if "role_code" in grp.columns else "RP"
            hand_mode = grp["p_throws"].mode().iloc[0] if not grp["p_throws"].mode().empty else "R"

            staff_rows.append({
                "Pitcher": pname,
                "Role": role_mode,
                "Throws": hand_mode,
                "Pitches": pg["Pitches"],
                "PA": pg["PA"],
                "BA": pg["BA"],
                "OBP": pg["OBP"],
                "xwOBA": pg["xwOBA"],
                "K%": pg["K%"],
                "BB%": pg["BB%"],
                "Strike%": pg["Strike%"],
                "Whiff%": pg["Whiff%"],
                "CSW%": pg["CSW%"],
                "Avg EV": pg["Avg_EV"],
                "Hard-Hit%": pg["HardHit%"],
                "Barrel%": pg["Barrel%"],
                "Runs Saved/100": pg["RV/100"],
                "xRV/100": pg["xRV/100"],
                "Primary Pitch": top_p,
            })
        lb_raw = pd.DataFrame(staff_rows)

    if lb_raw.empty:
        st.info(f"No {'teams' if is_team_mode else 'pitchers'} met the minimum of {min_p_lb:,} pitches under these filters. Lower the Min Pitches slider above.")
        return

    s_col, s_asc = SORT_SPEC[lb_sort]
    lb_raw = lb_raw.sort_values(s_col, ascending=s_asc, na_position="last").reset_index(drop=True)

    bench_label = bench_bundle.get("bench_label", "MLB Avg")
    pinned_label = bench_bundle.get("pinned_label", "⚾ MLB LEAGUE AVG")
    pinned_team_code = bench_bundle.get("pinned_team_code", "MLB")
    is_team_bench = bench_bundle.get("is_team_benchmark", False)

    # Pinned benchmark row aligned to exact same Role/Throws/Hand/Count filters
    mlb_avg_row = None
    if compare_enabled and bench_bundle.get("has_data", False):
        bench_team_slice = filter_league_df(
            bench_bundle["team_staff_summary"],
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=lb_hand,
            count_grp=lb_count,
        )
        mlb_avg_row = compute_leaderboard_league_avg_row(
            bench_team_slice,
            is_team_mode=is_team_mode,
            pinned_label=pinned_label,
            pinned_team_code=pinned_team_code,
        )

    # 5-card Team Staff vs. Benchmark summary strip for single-team staff view
    staff_total_row = None
    if not is_full_league and team_tot_pg is not None and team_tot_pg["Pitches"] > 0:
        vc_all = lb_df["pitch_name"].value_counts() if not lb_df.empty else pd.Series(dtype=int)
        top_all_p = f"{vc_all.index[0]} ({vc_all.iloc[0] / len(lb_df) * 100:.0f}%)" if not vc_all.empty else "---"
        staff_total_row = {
            "Pitcher": "⭐ STAFF TOTAL",
            "Role": "ALL",
            "Throws": "ALL",
            "Pitches": team_tot_pg["Pitches"],
            "PA": team_tot_pg["PA"],
            "BA": team_tot_pg["BA"],
            "OBP": team_tot_pg["OBP"],
            "xwOBA": team_tot_pg["xwOBA"],
            "K%": team_tot_pg["K%"],
            "BB%": team_tot_pg["BB%"],
            "Strike%": team_tot_pg["Strike%"],
            "Whiff%": team_tot_pg["Whiff%"],
            "CSW%": team_tot_pg["CSW%"],
            "Avg EV": team_tot_pg["Avg_EV"],
            "Hard-Hit%": team_tot_pg["HardHit%"],
            "Barrel%": team_tot_pg["Barrel%"],
            "Runs Saved/100": team_tot_pg["RV/100"],
            "xRV/100": team_tot_pg["xRV/100"],
            "Primary Pitch": top_all_p,
        }
        sk1, sk2, sk3, sk4, sk5 = st.columns(5)
        if mlb_avg_row is not None:
            sd, sc = fmt_delta_vs_mlb(team_tot_pg["Strike%"], mlb_avg_row.get("Strike%"), kind="pct", higher_is_better=True, bench_label=bench_label)
            bd, bc = fmt_delta_vs_mlb(team_tot_pg["BA"], mlb_avg_row.get("BA"), kind="avg", higher_is_better=False, bench_label=bench_label)
            xd, xc = fmt_delta_vs_mlb(team_tot_pg["xwOBA"], mlb_avg_row.get("xwOBA"), kind="avg", higher_is_better=False, bench_label=bench_label)
            cd, cc = fmt_delta_vs_mlb(team_tot_pg["CSW%"], mlb_avg_row.get("CSW%"), kind="pct", higher_is_better=True, bench_label=bench_label)
            rd, rc = fmt_delta_vs_mlb(team_tot_pg["xRV/100"], mlb_avg_row.get("xRV/100"), kind="num", decimals=2, higher_is_better=True, bench_label=bench_label)
            sk1.metric("Overall Strike%", fmt_pct(team_tot_pg["Strike%"]), delta=sd, delta_color=sc, help=col_tip("Overall Strike%"))
            sk2.metric("BA Allowed", fmt_avg(team_tot_pg["BA"]), delta=bd, delta_color=bc, help=col_tip("BA"))
            sk3.metric("xwOBA Allowed", fmt_avg(team_tot_pg["xwOBA"]), delta=xd, delta_color=xc, help=col_tip("xwOBA"))
            sk4.metric("CSW%", fmt_pct(team_tot_pg["CSW%"]), delta=cd, delta_color=cc, help=col_tip("CSW%"))
            sk5.metric("xRV/100", fmt_signed(team_tot_pg["xRV/100"], decimals=2), delta=rd, delta_color=rc, help=col_tip("xRV/100"))
        else:
            st_sub = f"CS {fmt_pct(team_tot_pg['CS%'])} + Sw {fmt_pct(team_tot_pg['Swing%'])}"
            sk1.metric("Overall Strike%", fmt_pct(team_tot_pg["Strike%"]), delta=st_sub, delta_color="off", help=col_tip("Overall Strike%"))
            sk2.metric("BA Allowed", fmt_avg(team_tot_pg["BA"]), help=col_tip("BA"))
            sk3.metric("xwOBA Allowed", fmt_avg(team_tot_pg["xwOBA"]), help=col_tip("xwOBA"))
            sk4.metric("CSW%", fmt_pct(team_tot_pg["CSW%"]), help=col_tip("CSW%"))
            sk5.metric("xRV/100", fmt_signed(team_tot_pg["xRV/100"], decimals=2), help=col_tip("xRV/100"))

    table_raw = lb_raw.copy()
    pinned_rows: list[dict] = []
    if mlb_avg_row is not None:
        pinned = {c: mlb_avg_row.get(c, np.nan) for c in table_raw.columns}
        if not is_team_mode and "Team" not in table_raw.columns:
            pinned.pop("Team", None)
        pinned_rows.append(pinned)
    if staff_total_row is not None:
        pinned_rows.append({c: staff_total_row.get(c, np.nan) for c in table_raw.columns})
    if pinned_rows:
        table_raw = pd.concat([pd.DataFrame(pinned_rows), table_raw], ignore_index=True)

    lb_display = _format_display_table(table_raw, is_team_mode=is_team_mode)
    id_col = "Team" if is_team_mode else "Pitcher"
    styled = lb_display.style.format(STYLER_FORMATS, na_rep="---")
    if pinned_rows:
        styled = styled.apply(_highlight_bench_row, id_col=id_col, pinned_label=pinned_label, axis=1)
    col_cfg = build_column_config(
        lb_display.columns,
        overrides={
            id_col: st.column_config.TextColumn(id_col, width="medium", help=col_tip(id_col)),
            "Pitches": st.column_config.Column("Pitches", width="medium", help=col_tip("Pitches")),
        },
    )
    cue_c1, cue_c2 = st.columns([3.15, 0.85])
    cue_c1.caption(STAT_TOOLTIP_CUE)
    with cue_c2:
        render_stat_key_popover(lb_display.columns)
    st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
        height=540,
        column_config=col_cfg,
    )

    chart_limit = 30 if (is_full_league and is_team_mode) else 12
    chart_df = lb_raw.dropna(subset=[s_col]).head(chart_limit).copy()
    _render_leaderboard_chart(
        chart_df=chart_df,
        label_col=id_col,
        s_col=s_col,
        lb_sort=lb_sort,
        mlb_avg_row=mlb_avg_row,
        is_team_mode=is_team_mode,
        bench_label=bench_label,
        is_team_bench=is_team_bench,
    )
