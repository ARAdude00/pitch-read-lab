import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.constants import (
    ALL_COUNTS,
    apply_base_filter,
    fmt_avg,
    fmt_delta_vs_mlb,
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
    reaggregate_count_outcomes,
    reaggregate_sequencing,
    summarize_pa_group,
    summarize_pitch_group,
)
from src.outcome_story import (
    LOW_SAMPLE_BIP,
    LOW_SAMPLE_PITCHES,
    TAB2_DRILL_VIEWS,
    build_outcome_story_figure,
    build_pitch_story_table,
    build_pitch_table_column_config,
    render_view_switcher,
)

FUNNEL_MATRIX_OPTIONS = [
    "Thrown %",
    "Strike %",
    "Swing %",
    "Called Strike %",
    "In-Play %",
    "Whiff/Swing %",
    "BA",
    "xwOBAcon",
    "xRV / 100",
]

FUNNEL_METRIC_META = {
    "Thrown %": ("usage", "pct100", None),
    "Strike %": ("Strike%", "pct", True),
    "Swing %": ("Swing%", "pct", None),
    "Called Strike %": ("CS%", "pct", True),
    "In-Play %": ("In-Play%", "pct", None),
    "Whiff/Swing %": ("Whiff%", "pct", True),
    "BA": ("BA", "avg", False),
    "xwOBAcon": ("xwOBAcon", "avg", False),
    "xRV / 100": ("xRV/100", "num2", True),
}


def _fmt_matrix_val(val, kind: str) -> str:
    if val is None or pd.isna(val):
        return "---"
    if kind == "pct100":
        return f"{float(val):.1f}%"
    if kind == "pct":
        return fmt_pct(val)
    if kind == "avg":
        return fmt_avg(val)
    return f"{float(val):+.2f}"


def _fmt_matrix_diff(val, bench_val, kind: str) -> str:
    if val is None or bench_val is None or pd.isna(val) or pd.isna(bench_val):
        return "---"
    diff = float(val) - float(bench_val)
    if kind == "pct100":
        return f"{diff:+.1f}%"
    if kind == "pct":
        return f"{diff * 100.0:+.1f}%"
    if kind == "avg":
        return f"{diff:+.3f}"
    return f"{diff:+.2f}"


def _style_funnel_diff_cell(
    val,
    kind: str,
    higher_is_better: bool | None,
    low_sample: bool = False,
) -> str:
    if low_sample or not isinstance(val, str) or val in ("---", ""):
        return ""
    try:
        num = float(val.replace("%", "").replace("+", ""))
    except ValueError:
        return ""

    if kind in ("pct", "pct100"):
        hi, lo = 10.0, 4.0
    elif kind == "avg":
        hi, lo = 0.060, 0.025
    else:
        hi, lo = 2.0, 0.75

    if abs(num) < lo:
        return ""

    if higher_is_better is None:
        if num >= hi:
            return "background-color: rgba(31, 119, 180, 0.30); font-weight: 600;"
        if num >= lo:
            return "background-color: rgba(31, 119, 180, 0.14);"
        if num <= -hi:
            return "background-color: rgba(214, 39, 40, 0.28); font-weight: 600;"
        return "background-color: rgba(214, 39, 40, 0.13);"

    good_sign = num if higher_is_better else -num
    if good_sign >= hi:
        return "background-color: rgba(44, 160, 44, 0.30); font-weight: 600;"
    if good_sign >= lo:
        return "background-color: rgba(44, 160, 44, 0.14);"
    if good_sign <= -hi:
        return "background-color: rgba(214, 39, 40, 0.30); font-weight: 600;"
    return "background-color: rgba(214, 39, 40, 0.14);"


def _compute_cell_metric(stats: dict, metric_key: str, tot_n: int) -> float:
    if metric_key == "usage":
        return (stats["Pitches"] / tot_n * 100.0) if tot_n > 0 else np.nan
    return stats.get(metric_key, np.nan)


def render_count_outcomes_tab(
    df: pd.DataFrame,
    entity_label: str,
    is_full_league: bool,
    pitch_list: list[str],
    league_bundle: dict,
    bench_bundle: dict,
    compare_enabled: bool,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> None:
    st.subheader(f"{entity_label} — Batting Average, Terminal Outcomes & Pitch Funnel by Count")
    st.caption(
        "Every plate appearance that ended (Out, Hit, Strikeout, Walk, or HBP) alongside the full "
        "pitch decision-to-damage funnel (`Take%`, `CS%`, `Swing%`, `In-Play%`, `xwOBAcon`, `xRV/100`) in every count."
    )

    disabled_note = "Not segmented in pre-aggregated Full League mode." if is_full_league else None
    c2_1, c2_2, c2_3, c2_4 = st.columns(4)
    co_hand = c2_1.selectbox("Batter Hand", ["All", "R", "L"], key="co_hand")
    co_bases = c2_2.selectbox("Base State", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], key="co_bases")
    co_pitch = c2_3.selectbox("Ending Pitch Type", ["All"] + pitch_list, key="co_pitch")
    co_tto = c2_4.selectbox("Times Thru Order", ["Any", "1st", "2nd", "3rd+"], key="co_tto", disabled=is_full_league, help=disabled_note or col_tip("TTO"))

    if is_full_league:
        all_cnt_co = filter_league_df(
            league_bundle["count_outcomes"],
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=co_hand,
            runners=co_bases,
        )
        pa_co = all_cnt_co if co_pitch == "All" else all_cnt_co[all_cnt_co["pitch_name"] == co_pitch]
        overall = reaggregate_count_outcomes(pa_co)
        pitch_overall = overall
        has_pas = overall["PA"] > 0
        count_rows = []
        for cnt in ALL_COUNTS:
            st_c = reaggregate_count_outcomes(pa_co[pa_co["count_str"] == cnt])
            st_c["Count"] = cnt
            count_rows.append(st_c)
    else:
        all_cnt_sub = df
        if co_hand != "All":
            all_cnt_sub = all_cnt_sub[all_cnt_sub["stand"] == co_hand]
        all_cnt_sub = apply_base_filter(all_cnt_sub, co_bases)
        if co_tto != "Any":
            all_cnt_sub = all_cnt_sub[all_cnt_sub["tto"] == co_tto]

        all_pitch_sub = all_cnt_sub if co_pitch == "All" else all_cnt_sub[all_cnt_sub["pitch_name"] == co_pitch]
        pitch_overall = summarize_pitch_group(all_pitch_sub)

        pa_sub = all_cnt_sub[all_cnt_sub["is_pa_end"]]
        if co_pitch != "All":
            pa_sub = pa_sub[pa_sub["pitch_name"] == co_pitch]
        overall = summarize_pa_group(pa_sub)
        for s_k in ("Strike%", "CS%", "Swing%", "Ball%"):
            overall[s_k] = pitch_overall.get(s_k, np.nan)
        has_pas = not pa_sub.empty
        count_rows = []
        for cnt in ALL_COUNTS:
            st_c = summarize_pa_group(pa_sub[pa_sub["count_str"] == cnt])
            st_p = summarize_pitch_group(all_pitch_sub[all_pitch_sub["count_str"] == cnt])
            for s_k in ("Strike%", "CS%", "Swing%", "Ball%"):
                st_c[s_k] = st_p.get(s_k, np.nan)
            st_c["Count"] = cnt
            count_rows.append(st_c)

    if not has_pas:
        st.info("No completed plate appearances matched those filters. Loosen one filter or widen the Data Window.")
        return

    bench_label = bench_bundle.get("bench_label", "MLB Avg")
    show_mlb_cmp = (
        compare_enabled
        and bench_bundle.get("has_data", False)
        and not bench_bundle.get("is_self_cmp", False)
    )
    mlb_all_co = pd.DataFrame()
    mlb_pa_co = pd.DataFrame()
    mlb_overall = {}
    mlb_by_count: dict[str, dict] = {}
    mlb_by_count_ba = {}
    if show_mlb_cmp:
        mlb_all_co = filter_league_df(
            bench_bundle["count_outcomes"],
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
            batter_hand=co_hand,
            runners=co_bases,
        )
        mlb_pa_co = mlb_all_co if co_pitch == "All" else mlb_all_co[mlb_all_co["pitch_name"] == co_pitch]
        if not mlb_pa_co.empty:
            mlb_overall = reaggregate_count_outcomes(mlb_pa_co)
            mlb_by_count["ALL COUNTS"] = mlb_overall
            for cnt in ALL_COUNTS:
                c_m = reaggregate_count_outcomes(mlb_pa_co[mlb_pa_co["count_str"] == cnt])
                mlb_by_count[cnt] = c_m
                mlb_by_count_ba[cnt] = c_m["BA"]
        else:
            show_mlb_cmp = False

    bb_hbp_rate = overall["BB_HBP%"]
    k1, k2, k3, k4, k5, k6 = st.columns([0.82, 1.15, 1.0, 1.0, 1.02, 1.02])
    k1.metric("Completed PAs", f"{overall['PA']:,}", help=col_tip("Completed PAs"))
    if show_mlb_cmp:
        st_d, st_c = fmt_delta_vs_mlb(overall.get("Strike%"), mlb_overall.get("Strike%"), kind="pct", higher_is_better=True, bench_label=bench_label)
        ba_d, ba_c = fmt_delta_vs_mlb(overall["BA"], mlb_overall.get("BA"), kind="avg", higher_is_better=False, bench_label=bench_label)
        obp_d, obp_c = fmt_delta_vs_mlb(overall["OBP"], mlb_overall.get("OBP"), kind="avg", higher_is_better=False, bench_label=bench_label)
        k_d, k_c = fmt_delta_vs_mlb(overall["K%"], mlb_overall.get("K%"), kind="pct", higher_is_better=True, bench_label=bench_label)
        bh_d, bh_c = fmt_delta_vs_mlb(bb_hbp_rate, mlb_overall.get("BB_HBP%"), kind="pct", higher_is_better=False, bench_label=bench_label)
        k2.metric("Overall Strike%", fmt_pct(overall.get("Strike%")), delta=st_d, delta_color=st_c, help=col_tip("Overall Strike%"))
        k3.metric("Overall BA", fmt_avg(overall["BA"]), delta=ba_d, delta_color=ba_c, help=col_tip("Overall BA"))
        k4.metric("Overall OBP", fmt_avg(overall["OBP"]), delta=obp_d, delta_color=obp_c, help=col_tip("Overall OBP"))
        k5.metric("Strikeout Rate (K%)", fmt_pct(overall["K%"]), delta=k_d, delta_color=k_c, help=col_tip("Strikeout Rate (K%)"))
        k6.metric("Walk + HBP Rate", fmt_pct(bb_hbp_rate), delta=bh_d, delta_color=bh_c, help=col_tip("Walk + HBP Rate"))
    else:
        st_sub = f"CS {fmt_pct(overall.get('CS%'))} + Sw {fmt_pct(overall.get('Swing%'))}"
        k2.metric("Overall Strike%", fmt_pct(overall.get("Strike%")), delta=st_sub, delta_color="off", help=col_tip("Overall Strike%"))
        k3.metric("Overall BA", fmt_avg(overall["BA"]), help=col_tip("Overall BA"))
        k4.metric("Overall OBP", fmt_avg(overall["OBP"]), help=col_tip("Overall OBP"))
        k5.metric("Strikeout Rate (K%)", fmt_pct(overall["K%"]), help=col_tip("Strikeout Rate (K%)"))
        k6.metric("Walk + HBP Rate", fmt_pct(bb_hbp_rate), help=col_tip("Walk + HBP Rate"))

    overall_row = overall.copy()
    overall_row["Count"] = "ALL COUNTS"
    count_df_raw = pd.DataFrame(count_rows)
    display_df = pd.DataFrame(count_rows + [overall_row])

    hdr_main_c1, hdr_main_c2 = st.columns([2.2, 1.1])
    hdr_main_c1.caption(STAT_TOOLTIP_CUE)
    show_main_diff = False
    if show_mlb_cmp:
        show_main_diff = hdr_main_c2.toggle(f"Show Diff vs. {bench_label}", value=True, key="co_main_show_diff")

    def _fmt_main_cell(val, cnt_lbl: str, col_key: str, kind: str) -> str:
        base = fmt_avg(val) if kind == "avg" else fmt_pct(val)
        if not show_main_diff or base == "---":
            return base
        b_val = mlb_by_count.get(cnt_lbl, {}).get(col_key)
        if b_val is None or pd.isna(b_val):
            return base
        diff = float(val) - float(b_val)
        if kind == "avg":
            if abs(diff) < 0.0005:
                return f"{base} (.000)"
            sign = "+" if diff > 0 else "-"
            body = f"{abs(diff):.3f}".lstrip("0") if abs(diff) < 1.0 else f"{abs(diff):.3f}"
            return f"{base} ({sign}{body})"
        pp = diff * 100.0
        if abs(pp) < 0.05:
            pp = 0.0
        return f"{base} ({pp:+.1f} pp)"

    display_table = pd.DataFrame({
        "Count": display_df["Count"],
        "PA": display_df["PA"],
        "AB": display_df["AB"],
        "Hits": display_df["Hits"],
        "Outs": display_df["Outs"],
        "K": display_df["K"],
        "BB": display_df["BB"],
        "HBP": display_df["HBP"],
        "HR": display_df["HR"],
        "Strike%": [_fmt_main_cell(v, c, "Strike%", "pct") for v, c in zip(display_df["Strike%"], display_df["Count"])],
        "BA": [_fmt_main_cell(v, c, "BA", "avg") for v, c in zip(display_df["BA"], display_df["Count"])],
        "OBP": [_fmt_main_cell(v, c, "OBP", "avg") for v, c in zip(display_df["OBP"], display_df["Count"])],
        "SLG": [_fmt_main_cell(v, c, "SLG", "avg") for v, c in zip(display_df["SLG"], display_df["Count"])],
        "K%": [_fmt_main_cell(v, c, "K%", "pct") for v, c in zip(display_df["K%"], display_df["Count"])],
        "BB%": [_fmt_main_cell(v, c, "BB%", "pct") for v, c in zip(display_df["BB%"], display_df["Count"])],
        "Top Put-Away Pitch": display_df["Top Put-Away Pitch"],
    })
    cue_co1, cue_co2 = st.columns([3.15, 0.85])
    cue_co1.caption(
        f"Inline diffs show vs. **{bench_label}** (`pp` = percentage points)." if show_main_diff else "All 12 counts + ALL COUNTS summary."
    )
    with cue_co2:
        render_stat_key_popover(display_table.columns)
    st.dataframe(
        display_table,
        width="stretch",
        hide_index=True,
        height=495,
        column_config=build_column_config(
            display_table.columns,
            overrides={"Count": st.column_config.TextColumn("Count", width="medium", help=col_tip("Count"))},
        ),
    )

    ch_left, ch_right = st.columns(2)
    with ch_left:
        ba_plot = count_df_raw.copy()
        ba_vals = ba_plot["BA"].fillna(0.0).values
        fig_ba, ax_ba = plt.subplots(figsize=(6.9, 5.0))
        colors = [
            "#2ca02c" if (pd.notna(v) and v <= 0.200)
            else ("#d62728" if (pd.notna(v) and v >= 0.300) else "#4c78a8")
            for v in ba_plot["BA"]
        ]
        x_pos = np.arange(len(ba_plot))
        bars = ax_ba.bar(x_pos, ba_vals, color=colors, edgecolor="white")
        ax_ba.set_xticks(x_pos)
        ax_ba.set_xticklabels(ba_plot["Count"])

        top_y = float(np.nanmax(ba_vals)) if len(ba_vals) > 0 else 0.3
        mlb_line = [mlb_by_count_ba.get(c, np.nan) for c in ba_plot["Count"]] if (show_mlb_cmp and mlb_by_count_ba) else []
        if mlb_line and any(pd.notna(v) for v in mlb_line):
            ax_ba.plot(
                x_pos,
                mlb_line,
                color="#1a1a1a",
                linestyle="--",
                linewidth=1.7,
                marker="o",
                markersize=4.5,
                label=f"{bench_label} BA (by count)",
                zorder=5,
            )
            top_y = max(top_y, float(np.nanmax(mlb_line)))
        if pd.notna(overall["BA"]):
            ax_ba.axhline(
                overall["BA"],
                color="#555555",
                linestyle=":",
                linewidth=1.2,
                label=f"{'MLB' if is_full_league else 'Overall'} BA ({fmt_avg(overall['BA'])})",
            )
        ax_ba.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

        max_lbl_y = 0.0
        for idx_b, (bar, ab_n, raw_ba) in enumerate(zip(bars, ba_plot["AB"], ba_plot["BA"])):
            ab_int = int(ab_n)
            n_str = f"{ab_int / 1000:.1f}k" if ab_int >= 10000 else f"{ab_int:,}"
            label_txt = f"{fmt_avg(raw_ba)}\n({n_str})" if ab_int > 0 else "n=0"
            bar_h = float(bar.get_height())
            y_lbl = bar_h + 0.018
            if mlb_line:
                span_vals = []
                if pd.notna(mlb_line[idx_b]):
                    span_vals.append(float(mlb_line[idx_b]))
                if idx_b > 0 and pd.notna(mlb_line[idx_b]) and pd.notna(mlb_line[idx_b - 1]):
                    span_vals.append(0.6 * float(mlb_line[idx_b]) + 0.4 * float(mlb_line[idx_b - 1]))
                if idx_b + 1 < len(mlb_line) and pd.notna(mlb_line[idx_b]) and pd.notna(mlb_line[idx_b + 1]):
                    span_vals.append(0.6 * float(mlb_line[idx_b]) + 0.4 * float(mlb_line[idx_b + 1]))
                if span_vals:
                    seg_top = max(span_vals)
                    if seg_top <= bar_h + 0.135:
                        y_lbl = max(bar_h, seg_top) + 0.034
            max_lbl_y = max(max_lbl_y, y_lbl)
            ax_ba.text(
                bar.get_x() + bar.get_width() / 2,
                y_lbl,
                label_txt,
                ha="center",
                va="bottom",
                fontsize=6.5 if ab_int >= 1000 else 7.1,
                fontweight="bold",
            )
        ax_ba.set_ylim(0, max(0.62, top_y + 0.18, max_lbl_y + 0.115))
        ax_ba.set_title("Batting Average on Ending Count (Green ≤ .200 | Red ≥ .300)")
        ax_ba.set_ylabel("Batting Average (BA)")
        ax_ba.set_xlabel("Count When Plate Appearance Ended")
        plt.tight_layout()
        st.pyplot(fig_ba)
        plt.close(fig_ba)

    with ch_right:
        mix_plot = count_df_raw[count_df_raw["PA"] > 0].copy()
        if not mix_plot.empty:
            pa_tot = mix_plot["PA"].values.astype(float)
            k_pct = mix_plot["K"].values / pa_tot * 100
            bip_out_pct = mix_plot["BIP_Outs"].values / pa_tot * 100
            hit_pct = mix_plot["Hits"].values / pa_tot * 100
            free_pct = (mix_plot["BB"].values + mix_plot["HBP"].values) / pa_tot * 100

            fig_mix, ax_mix = plt.subplots(figsize=(6.8, 5.0))
            x_lbls = mix_plot["Count"].values
            ax_mix.bar(x_lbls, k_pct, label="Strikeout (K)", color="#1f77b4")
            ax_mix.bar(x_lbls, bip_out_pct, bottom=k_pct, label="Out in Play", color="#7ec8e3")
            ax_mix.bar(x_lbls, hit_pct, bottom=k_pct + bip_out_pct, label="Hit", color="#d62728")
            ax_mix.bar(
                x_lbls,
                free_pct,
                bottom=k_pct + bip_out_pct + hit_pct,
                label="Walk / HBP",
                color="#ff9800",
            )
            ax_mix.set_ylim(0, 115)
            ax_mix.set_ylabel("Share of Ended PAs (%)")
            ax_mix.set_xlabel("Count When Plate Appearance Ended")
            ax_mix.set_title("Terminal Outcome Breakdown by Ending Count")
            ax_mix.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.5, frameon=False)
            plt.tight_layout()
            st.pyplot(fig_mix)
            plt.close(fig_mix)

    # Upgraded 12-Count x Pitch Funnel Matrix
    st.divider()
    hdr_c1, hdr_c2 = st.columns([2.2, 1.1])
    hdr_c1.markdown("**Count × Pitch Funnel Matrix**")
    diff_mix_toggle = False
    if show_mlb_cmp and not mlb_all_co.empty:
        diff_mix_toggle = hdr_c2.toggle(f"Diff vs. {bench_label}", value=False, key="co_mix_diff_mlb")

    sel_c1, sel_c2 = st.columns([1.6, 1.4])
    matrix_metric = sel_c1.selectbox(
        "Matrix Metric:",
        FUNNEL_MATRIX_OPTIONS,
        index=0,
        key="co_matrix_metric",
        help="Switch across usage, swing/take decisions, contact rate, BA, expected contact damage, and luck-adjusted xRV/100.",
    )
    metric_key, metric_kind, metric_higher_better = FUNNEL_METRIC_META[matrix_metric]
    is_usage_mode = matrix_metric == "Thrown %"
    mix_scope = sel_c2.radio(
        "Calculate Pitch Type % Over:",
        ["All Pitches Thrown in Count", "PA-Ending Pitches Only"],
        horizontal=True,
        key="co_mix_scope",
        disabled=not is_usage_mode,
        help=None if is_usage_mode else "Full-pitch funnel metrics evaluate across all pitches thrown in that count.",
    )
    use_pa_only = is_usage_mode and (mix_scope == "PA-Ending Pitches Only")

    ordered_pitches: list[str] = []
    pct_rows_display: list[dict] = []
    pct_rows_numeric: list[dict] = []
    pct_rows_low_sample: list[dict[str, bool]] = []

    if is_full_league:
        val_col = "pa" if use_pa_only else "pitches"
        mix_tot_by_p = all_cnt_co.groupby("pitch_name", observed=True)[val_col].sum().sort_values(ascending=False)
        total_mix_n = int(mix_tot_by_p.sum())
        ordered_pitches = mix_tot_by_p[mix_tot_by_p >= max(50, int(total_mix_n * 0.004))].index.tolist()
        if not ordered_pitches:
            ordered_pitches = mix_tot_by_p.index.tolist()

        for cnt in ALL_COUNTS + ["ALL COUNTS"]:
            c_slice = all_cnt_co if cnt == "ALL COUNTS" else all_cnt_co[all_cnt_co["count_str"] == cnt]
            tot_c = int(c_slice[val_col].sum())
            m_slice = (
                (mlb_all_co if cnt == "ALL COUNTS" else mlb_all_co[mlb_all_co["count_str"] == cnt])
                if diff_mix_toggle
                else pd.DataFrame()
            )
            m_tot_c = int(m_slice[val_col].sum()) if (diff_mix_toggle and not m_slice.empty) else 0

            row_disp: dict = {"Count": cnt, "PAs" if use_pa_only else "Pitches": tot_c}
            row_num: dict = {"Count": cnt, "Pitches": tot_c}
            row_low: dict[str, bool] = {}
            if is_usage_mode:
                all_val = 100.0 if tot_c > 0 else np.nan
                all_bench = 100.0 if (diff_mix_toggle and m_tot_c > 0) else np.nan
            else:
                all_val = _compute_cell_metric(reaggregate_count_outcomes(c_slice), metric_key, tot_c)
                all_bench = (
                    _compute_cell_metric(reaggregate_count_outcomes(m_slice), metric_key, m_tot_c)
                    if (diff_mix_toggle and not m_slice.empty)
                    else np.nan
                )
            row_disp["All Pitches"] = _fmt_matrix_diff(all_val, all_bench, metric_kind) if diff_mix_toggle else _fmt_matrix_val(all_val, metric_kind)
            for p_col in ordered_pitches:
                p_sub = c_slice[c_slice["pitch_name"] == p_col]
                cell_pitches = int(p_sub["pitches"].sum()) if not p_sub.empty else 0
                cell_bip = int(p_sub["bip"].sum()) if (not p_sub.empty and "bip" in p_sub.columns) else 0
                is_low = (cell_pitches < LOW_SAMPLE_PITCHES) or (
                    matrix_metric in ("BA", "xwOBAcon") and cell_bip < LOW_SAMPLE_BIP
                )
                row_low[p_col] = is_low
                if is_usage_mode:
                    val = (float(p_sub[val_col].sum()) / tot_c * 100.0) if tot_c > 0 else np.nan
                    bench_val = (
                        (float(m_slice[m_slice["pitch_name"] == p_col][val_col].sum()) / m_tot_c * 100.0)
                        if (diff_mix_toggle and m_tot_c > 0)
                        else np.nan
                    )
                else:
                    st_cell = reaggregate_count_outcomes(p_sub)
                    val = _compute_cell_metric(st_cell, metric_key, tot_c)
                    if diff_mix_toggle and not m_slice.empty:
                        mp_sub = m_slice[m_slice["pitch_name"] == p_col]
                        bench_val = _compute_cell_metric(reaggregate_count_outcomes(mp_sub), metric_key, m_tot_c) if not mp_sub.empty else np.nan
                    else:
                        bench_val = np.nan

                row_num[p_col] = 0.0 if (is_usage_mode and pd.isna(val)) else val
                row_disp[p_col] = _fmt_matrix_diff(val, bench_val, metric_kind) if diff_mix_toggle else _fmt_matrix_val(val, metric_kind)
            pct_rows_display.append(row_disp)
            pct_rows_low_sample.append(row_low)
            if cnt != "ALL COUNTS":
                pct_rows_numeric.append(row_num)
    else:
        mix_src = all_cnt_sub[all_cnt_sub["is_pa_end"]] if use_pa_only else all_cnt_sub
        if not mix_src.empty:
            vc_all = mix_src["pitch_name"].value_counts()
            ordered_pitches = vc_all[vc_all >= max(3, int(len(mix_src) * 0.004))].index.tolist()
            if not ordered_pitches:
                ordered_pitches = vc_all.index.tolist()

            mlb_val_col = "pa" if use_pa_only else "pitches"
            for cnt in ALL_COUNTS + ["ALL COUNTS"]:
                c_slice = mix_src if cnt == "ALL COUNTS" else mix_src[mix_src["count_str"] == cnt]
                tot_c = len(c_slice)
                m_slice = (
                    (mlb_all_co if cnt == "ALL COUNTS" else mlb_all_co[mlb_all_co["count_str"] == cnt])
                    if diff_mix_toggle
                    else pd.DataFrame()
                )
                m_tot_c = int(m_slice[mlb_val_col].sum()) if (diff_mix_toggle and not m_slice.empty) else 0

                row_disp = {"Count": cnt, "PAs" if use_pa_only else "Pitches": tot_c}
                row_num = {"Count": cnt, "Pitches": tot_c}
                row_low = {}
                if is_usage_mode:
                    all_val = 100.0 if tot_c > 0 else np.nan
                    all_bench = 100.0 if (diff_mix_toggle and m_tot_c > 0) else np.nan
                else:
                    all_val = _compute_cell_metric(summarize_pitch_group(c_slice), metric_key, tot_c) if not c_slice.empty else np.nan
                    all_bench = (
                        _compute_cell_metric(reaggregate_count_outcomes(m_slice), metric_key, m_tot_c)
                        if (diff_mix_toggle and not m_slice.empty)
                        else np.nan
                    )
                row_disp["All Pitches"] = _fmt_matrix_diff(all_val, all_bench, metric_kind) if diff_mix_toggle else _fmt_matrix_val(all_val, metric_kind)
                for p_col in ordered_pitches:
                    p_sub = c_slice[c_slice["pitch_name"] == p_col]
                    cell_pitches = len(p_sub)
                    cell_bip = int((p_sub["description"] == "hit_into_play").sum()) if (not p_sub.empty and "description" in p_sub.columns) else 0
                    row_low[p_col] = (cell_pitches < LOW_SAMPLE_PITCHES) or (
                        matrix_metric in ("BA", "xwOBAcon") and cell_bip < LOW_SAMPLE_BIP
                    )
                    if is_usage_mode:
                        val = (len(p_sub) / tot_c * 100.0) if tot_c > 0 else np.nan
                        bench_val = (
                            (float(m_slice[m_slice["pitch_name"] == p_col][mlb_val_col].sum()) / m_tot_c * 100.0)
                            if (diff_mix_toggle and m_tot_c > 0)
                            else np.nan
                        )
                    else:
                        st_cell = summarize_pitch_group(p_sub) if not p_sub.empty else {}
                        val = _compute_cell_metric(st_cell, metric_key, tot_c) if st_cell else np.nan
                        if diff_mix_toggle and not m_slice.empty:
                            mp_sub = m_slice[m_slice["pitch_name"] == p_col]
                            bench_val = _compute_cell_metric(reaggregate_count_outcomes(mp_sub), metric_key, m_tot_c) if not mp_sub.empty else np.nan
                        else:
                            bench_val = np.nan

                    row_num[p_col] = 0.0 if (is_usage_mode and pd.isna(val)) else val
                    row_disp[p_col] = _fmt_matrix_diff(val, bench_val, metric_kind) if diff_mix_toggle else _fmt_matrix_val(val, metric_kind)
                pct_rows_display.append(row_disp)
                pct_rows_low_sample.append(row_low)
                if cnt != "ALL COUNTS":
                    pct_rows_numeric.append(row_num)

    if pct_rows_display:
        mix_tbl_df = pd.DataFrame(pct_rows_display)
        mtx_tip = col_tip(matrix_metric)
        mtx_overrides = {"Count": st.column_config.TextColumn("Count", width="medium", help=col_tip("Count"))}
        if mtx_tip:
            for p_col in ordered_pitches:
                mtx_overrides[p_col] = st.column_config.Column(p_col, help=mtx_tip)
        col_cfg_mtx = build_column_config(
            mix_tbl_df.columns,
            overrides=mtx_overrides,
        )
        cue_m1, cue_m2 = st.columns([3.15, 0.85])
        cue_m1.caption(STAT_TOOLTIP_CUE)
        with cue_m2:
            render_stat_key_popover(mix_tbl_df.columns)
        if diff_mix_toggle:
            def _style_matrix_frame(data: pd.DataFrame) -> pd.DataFrame:
                css = pd.DataFrame("", index=data.index, columns=data.columns)
                for i, row_low in enumerate(pct_rows_low_sample):
                    if "All Pitches" in css.columns:
                        css.at[data.index[i], "All Pitches"] = "background-color: rgba(76, 120, 168, 0.14); font-weight: 700;"
                    for p_col in ordered_pitches:
                        if p_col in css.columns:
                            css.at[data.index[i], p_col] = _style_funnel_diff_cell(
                                data.at[data.index[i], p_col],
                                metric_kind,
                                metric_higher_better,
                                low_sample=row_low.get(p_col, False),
                            )
                return css

            styled = mix_tbl_df.style.apply(_style_matrix_frame, axis=None)
            st.dataframe(styled, width="stretch", hide_index=True, height=495, column_config=col_cfg_mtx)
            if metric_higher_better is None:
                st.caption(f"Showing **{matrix_metric}** vs. {bench_label} (Blue = higher than benchmark • Red = lower than benchmark; low-sample cells unshaded).")
            else:
                st.caption(f"Showing **{matrix_metric}** vs. {bench_label} (Green = better for pitcher • Red = worse for pitcher; low-sample cells unshaded).")
        else:
            st.dataframe(mix_tbl_df, width="stretch", hide_index=True, height=495, column_config=col_cfg_mtx)

        if is_usage_mode:
            num_df = pd.DataFrame(pct_rows_numeric)
            num_df = num_df[num_df["Pitches"] > 0]
            if not num_df.empty:
                fig_pmix, ax_pmix = plt.subplots(figsize=(11.5, 4.2))
                palette_p = sns.color_palette("tab10", n_colors=len(ordered_pitches))
                bottoms = np.zeros(len(num_df))
                x_cnts = num_df["Count"].values
                for idx_p, p_col in enumerate(ordered_pitches):
                    vals = num_df[p_col].values
                    ax_pmix.bar(
                        x_cnts, vals, bottom=bottoms, label=p_col,
                        color=palette_p[idx_p], edgecolor="white", linewidth=0.5,
                    )
                    for xi, (v, btm) in enumerate(zip(vals, bottoms)):
                        if v >= 11.0:
                            ax_pmix.text(
                                xi, btm + v / 2, f"{v:.0f}%",
                                ha="center", va="center", fontsize=7.5, color="white", fontweight="bold",
                            )
                    bottoms += vals
                ax_pmix.set_ylim(0, 108)
                ax_pmix.set_ylabel("Pitch Usage (%)")
                ax_pmix.set_xlabel("Count")
                ax_pmix.set_title(f"{entity_label} — Pitch Mix (%) by Count ({mix_scope})")
                ax_pmix.legend(
                    loc="upper center", bbox_to_anchor=(0.5, 1.18),
                    ncol=min(6, len(ordered_pitches)), fontsize=8, frameon=False,
                )
                plt.tight_layout()
                st.pyplot(fig_pmix)
                plt.close(fig_pmix)

    # Single-count drill-down (100-Pitch Outcome Story + focused 4-view switcher)
    st.divider()
    st.markdown("**Drill Down Into Any Single Count (Usage % & Outcomes by Pitch Type)**")
    st.info(
        "⚾ **Dugout Read:** Always read **`BA`** right next to **`In-Play%`** and **`xRV / 100`** — "
        "a pitch that freezes hitters for strikes 90% of the time can print a `.500` BA on 2% balls in play while still saving runs."
    )
    drill_count = st.selectbox("Inspect Count:", ALL_COUNTS, index=ALL_COUNTS.index("1-2"), key="co_drill")

    # Gather exact per-pitch metrics (prefer sequencing Parquet in Full League / Benchmark mode for exact Hard-Hit/EV split!)
    drill_overall: dict = {}
    drill_by_pitch = pd.DataFrame()
    tot_p = 0
    if is_full_league:
        seq_src = league_bundle.get("sequencing", pd.DataFrame())
        if not seq_src.empty:
            drill_seq_slice = filter_league_df(
                seq_src,
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                batter_hand=co_hand,
                runners=co_bases,
                count_str=drill_count,
            )
            if not drill_seq_slice.empty:
                drill_overall, drill_by_pitch = reaggregate_sequencing(drill_seq_slice)
                tot_p = int(drill_overall["Pitches"])
        if drill_by_pitch.empty:
            drill_co = all_cnt_co[all_cnt_co["count_str"] == drill_count]
            tot_p = int(drill_co["pitches"].sum())
            if tot_p > 0:
                drill_overall = reaggregate_count_outcomes(drill_co)
                p_rows_fb = []
                for p_name, grp in drill_co.groupby("pitch_name", observed=True):
                    st_p = reaggregate_count_outcomes(grp)
                    st_p["Pitch Type"] = p_name
                    st_p["Usage%"] = st_p["Pitches"] / tot_p * 100.0
                    p_rows_fb.append(st_p)
                drill_by_pitch = pd.DataFrame(p_rows_fb).sort_values("Pitches", ascending=False).reset_index(drop=True)
    else:
        drill_all = all_cnt_sub[all_cnt_sub["count_str"] == drill_count]
        tot_p = len(drill_all)
        if tot_p > 0:
            drill_overall = summarize_pitch_group(drill_all)
            p_rows_live = []
            for p_name, grp in drill_all.groupby("pitch_name", observed=True):
                st_p = summarize_pitch_group(grp)
                st_p["Pitch Type"] = p_name
                st_p["Usage%"] = len(grp) / tot_p * 100.0
                p_rows_live.append(st_p)
            drill_by_pitch = pd.DataFrame(p_rows_live).sort_values("Pitches", ascending=False).reset_index(drop=True)

    if drill_by_pitch.empty or tot_p == 0:
        st.info(f"No pitches found on a **{drill_count}** count with current filters.")
        return

    # Aligned benchmark per-pitch stats for inline diffs in drill_count
    bench_drill_overall: dict = {}
    bench_drill_by_pitch = pd.DataFrame()
    if show_mlb_cmp:
        b_seq = bench_bundle.get("sequencing", pd.DataFrame())
        if not b_seq.empty:
            b_seq_slice = filter_league_df(
                b_seq,
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                batter_hand=co_hand,
                runners=co_bases,
                count_str=drill_count,
            )
            if not b_seq_slice.empty:
                bench_drill_overall, bench_drill_by_pitch = reaggregate_sequencing(b_seq_slice)
        if bench_drill_by_pitch.empty and not mlb_all_co.empty:
            md = mlb_all_co[mlb_all_co["count_str"] == drill_count]
            md_tot = float(md["pitches"].sum()) if not md.empty else 0.0
            if md_tot > 0:
                bench_drill_overall = reaggregate_count_outcomes(md)
                b_rows_fb = []
                for p_name, grp_m in md.groupby("pitch_name", observed=True):
                    agg_m = reaggregate_count_outcomes(grp_m)
                    agg_m["Pitch Type"] = p_name
                    agg_m["Usage%"] = agg_m["Pitches"] / md_tot * 100.0
                    b_rows_fb.append(agg_m)
                bench_drill_by_pitch = pd.DataFrame(b_rows_fb).sort_values("Pitches", ascending=False).reset_index(drop=True)

    # Prominent 4-card Count Baseline Strip above Outcome Story
    db1, db2, db3, db4 = st.columns(4)
    if show_mlb_cmp and bench_drill_overall:
        ds_d, ds_c = fmt_delta_vs_mlb(drill_overall.get("Strike%"), bench_drill_overall.get("Strike%"), kind="pct", higher_is_better=True, bench_label=bench_label)
        dip_d, _ = fmt_delta_vs_mlb(drill_overall.get("In-Play%"), bench_drill_overall.get("In-Play%"), kind="pct", higher_is_better=False, bench_label=bench_label)
        dba_d, dba_c = fmt_delta_vs_mlb(drill_overall.get("BA"), bench_drill_overall.get("BA"), kind="avg", higher_is_better=False, bench_label=bench_label)
        db1.metric(f"{drill_count} All Pitches Strike%", fmt_pct(drill_overall.get("Strike%")), delta=ds_d, delta_color=ds_c, help=col_tip("All Pitches Strike%"))
        db2.metric(f"{drill_count} CS% + Swing% (1 − Ball%)", f"{fmt_pct(drill_overall.get('CS%'))} + {fmt_pct(drill_overall.get('Swing%'))}", delta=f"Ball% {fmt_pct(drill_overall.get('Ball%'))}", delta_color="off", help=col_tip("All Pitches (Baseline)"))
        db3.metric(f"{drill_count} In-Play%", fmt_pct(drill_overall.get("In-Play%")), delta=dip_d, delta_color="off", help=col_tip("In-Play%"))
        db4.metric(f"{drill_count} Ending BA", fmt_avg(drill_overall.get("BA")), delta=dba_d, delta_color=dba_c, help=col_tip("BA"))
    else:
        db1.metric(f"{drill_count} All Pitches Strike%", fmt_pct(drill_overall.get("Strike%")), delta=f"CS {fmt_pct(drill_overall.get('CS%'))} + Sw {fmt_pct(drill_overall.get('Swing%'))}", delta_color="off", help=col_tip("All Pitches Strike%"))
        db2.metric(f"{drill_count} CS% + Swing% (1 − Ball%)", f"{fmt_pct(drill_overall.get('CS%'))} + {fmt_pct(drill_overall.get('Swing%'))}", delta=f"Ball% {fmt_pct(drill_overall.get('Ball%'))}", delta_color="off", help=col_tip("All Pitches (Baseline)"))
        db3.metric(f"{drill_count} In-Play%", fmt_pct(drill_overall.get("In-Play%")), delta=f"{int(drill_overall.get('BIP', 0)):,} BIP / {tot_p:,}p", delta_color="off", help=col_tip("In-Play%"))
        db4.metric(f"{drill_count} Ending BA", fmt_avg(drill_overall.get("BA")), delta=f"xRV/100 {fmt_signed(drill_overall.get('xRV/100'), decimals=2)}", delta_color="off", help=col_tip("BA"))

    # 100-Pitch Outcome Story Chart (Plotly) directly above Single-Count Drill-Down table
    st.markdown(f"**100-Pitch Outcome Story — `{drill_count}` Count**")
    fig_drill_story, drill_degraded_hh = build_outcome_story_figure(
        drill_by_pitch,
        title=f"{drill_count} Count Outcome Split (n={tot_p:,}) — Hover Any Segment for Details",
    )
    st.plotly_chart(fig_drill_story, width="stretch", config={"displayModeBar": False})
    if drill_degraded_hh:
        st.caption("Note: 95+ mph hard-hit split is unavailable in this pre-aggregated source, so all balls in play are combined.")

    # Focused 4-View Switcher with inline benchmark diffs (zero horizontal clipping)
    dv_c, dd_c = st.columns([3.1, 1.15])
    with dv_c:
        drill_view = render_view_switcher(TAB2_DRILL_VIEWS, key="t2_drill_view")
    show_drill_diff = False
    if show_mlb_cmp and not bench_drill_by_pitch.empty:
        show_drill_diff = dd_c.toggle(f"Show Diff vs. {bench_label}", value=True, key="t2_drill_show_diff")

    drill_tbl, drill_styled, drill_meta = build_pitch_story_table(
        by_pitch_df=drill_by_pitch,
        view_name=drill_view,
        bench_by_pitch_df=bench_drill_by_pitch if show_drill_diff else None,
        show_diff=show_drill_diff,
        count_str=drill_count,
        overall_baseline=drill_overall,
        bench_overall=bench_drill_overall if show_drill_diff else None,
        include_baseline_row=True,
    )
    dcue_c, dk_c = st.columns([3.15, 0.85])
    dcue_c.caption(STAT_TOOLTIP_CUE)
    with dk_c:
        render_stat_key_popover(drill_tbl.columns)

    st.dataframe(
        drill_styled,
        width="stretch",
        hide_index=True,
        column_config=build_pitch_table_column_config(drill_tbl.columns, show_diff=show_drill_diff),
    )

    d_notes = []
    if drill_view in ("Pitch Story", "100% Pitch Breakdown"):
        d_notes.append("Pinned **⚾ All Pitches (Baseline)** row sets the count norm; `Strike% vs. Count Avg` shows pp above/below it.")
    if drill_view == "100% Pitch Breakdown":
        d_notes.append("Every pitch thrown is accounted for: `Ball% + Called Strike% + Whiff% (All) + Foul% + In-Play% = 100%`.")
    if drill_meta["omitted_k_note"]:
        d_notes.append(f"`K` column hidden on `{drill_count}` (strikeouts only occur with 2 strikes).")
    if show_drill_diff:
        d_notes.append(f"Inline diffs compare directly vs. **{bench_label}** (`pp` = percentage points; green = better for pitcher, red = worse).")
    if drill_meta["has_low_sample"]:
        d_notes.append(f"`*` Low sample (< {drill_meta['low_sample_pitches']} pitches or < {drill_meta['low_sample_bip']} BIP) — interpret cautiously; strong highlights suppressed.")
    if d_notes:
        st.caption(" • ".join(d_notes))
