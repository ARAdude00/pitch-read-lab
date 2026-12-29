import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.constants import filter_df_by_role_and_hand
from src.glossary import col_tip
from src.metrics import compute_league_tendency_probs
from src.modeling import predict_situation_probs, train_pitch_model


TAB4_DEFAULTS = {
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


def check_tab4_first_pitch_mismatch(
    balls: int,
    strikes: int,
    pitch_number: int,
    prev_pitch: str,
    prev_height: str = "",
    prev_result: str = "",
) -> str | None:
    """Return a concise inline heads-up if mid-count inputs are submitted with First Pitch of AB."""
    is_mid_count = int(balls) != 0 or int(strikes) != 0 or int(pitch_number) > 1
    has_first_pitch_prev = any(
        val == "First Pitch of AB" for val in (prev_pitch, prev_height, prev_result)
    )
    if is_mid_count and has_first_pitch_prev:
        return (
            "Heads-up: You submitted a mid-count situation "
            f"({int(balls)}-{int(strikes)}, Pitch #{int(pitch_number)}) while a Previous Pitch field is still "
            "**First Pitch of AB**. Update **Previous Pitch** (and Height/Result / **Pitch #**) for an accurate mid-count read."
        )
    return None


def render_coach_vs_model_tab(
    df: pd.DataFrame,
    entity_label: str,
    model_cache_key: str,
    is_full_league: bool,
    league_bundle: dict,
    bench_bundle: dict,
    compare_enabled: bool,
    staff_role_filter: str | None = None,
    staff_hand_filter: str | None = None,
) -> None:
    st.subheader(f"Coach vs. Model (Tendency Quiz) — {entity_label}")
    if is_full_league:
        st.write(
            "Trained on the stratified full-league sample (up to 40,000 pitches). Set up a situation, "
            "lock in what pitch you expect next, then hit **Reveal Model Prediction**."
        )
        train_df = filter_df_by_role_and_hand(
            league_bundle["location_sample"],
            staff_role_filter=staff_role_filter,
            staff_hand_filter=staff_hand_filter,
        )
    else:
        st.write("Set up a situation, lock in what pitch you think will be thrown next, then hit **Reveal Model Prediction**.")
        train_df = df

    model_bundle = train_pitch_model(model_cache_key, train_df)

    if model_bundle is None:
        st.warning("Not enough tracked pitches to train the prediction model for this selection. Try a wider Data Window in the sidebar.")
        return

    metrics = model_bundle["metrics"]
    cats = model_bundle["categories"]
    classes = model_bundle["classes"]

    with st.form("coach_vs_model_form"):
        f1, f2, f3, f4 = st.columns(4)
        m_hand = f1.selectbox("Batter Hand", ["R", "L"], index=1)
        m_balls = f2.selectbox("Balls", [0, 1, 2, 3], index=0)
        m_strikes = f3.selectbox("Strikes", [0, 1, 2], index=0)
        m_outs = f4.selectbox("Outs", [0, 1, 2], index=0)

        f5, f6, f7, f8 = st.columns(4)
        m_runners = f5.selectbox(
            "Base State",
            ["Bases Empty", "1st Only", "RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded"],
            index=0,
        )
        m_tto = f6.selectbox("Times Thru Order", ["1st", "2nd", "3rd+"], index=0, help=col_tip("TTO"))
        m_opp = f7.selectbox("Opponent", sorted(cats["opp_team"]))
        m_pnum = f8.slider("Pitch # in At-Bat", min_value=1, max_value=10, value=1)

        f9, f10, f11 = st.columns(3)
        prev_p_cats = sorted(cats["prev_pitch"])
        def_p = prev_p_cats.index("First Pitch of AB") if "First Pitch of AB" in prev_p_cats else 0
        m_prev_p = f9.selectbox("Previous Pitch", prev_p_cats, index=def_p)

        prev_h_cats = sorted(cats["prev_height"])
        def_h = prev_h_cats.index("First Pitch of AB") if "First Pitch of AB" in prev_h_cats else 0
        m_prev_h = f10.selectbox("Previous Pitch Height", prev_h_cats, index=def_h)

        prev_r_cats = sorted(cats["prev_result"])
        def_r = prev_r_cats.index("First Pitch of AB") if "First Pitch of AB" in prev_r_cats else 0
        m_prev_r = f11.selectbox("Previous Pitch Result", prev_r_cats, index=def_r)

        st.divider()
        dad_pick = st.selectbox(
            "Your Call (Optional — lock in before revealing):",
            ["Just show me the model"] + classes,
        )
        submitted = st.form_submit_button("🎯 Reveal Model Prediction", type="primary", width="stretch")

    if submitted:
        mismatch_msg = check_tab4_first_pitch_mismatch(
            m_balls, m_strikes, m_pnum, m_prev_p, m_prev_h, m_prev_r
        )
        if mismatch_msg:
            st.warning(mismatch_msg)
        r1 = 1 if m_runners in ("1st Only", "Bases Loaded") else 0
        r2 = 1 if m_runners in ("RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded") else 0
        r3 = 1 if m_runners in ("RISP (2nd & 3rd)", "Bases Loaded") else 0

        res = predict_situation_probs(
            model_bundle,
            {
                "stand": m_hand,
                "tto": m_tto,
                "opp_team": m_opp,
                "prev_pitch": m_prev_p,
                "prev_height": m_prev_h,
                "prev_result": m_prev_r,
                "balls": m_balls,
                "strikes": m_strikes,
                "outs_when_up": m_outs,
                "r1": r1,
                "r2": r2,
                "r3": r3,
                "pitch_number": m_pnum,
            },
        )
        top_pitch = res.index[0]
        top_pct = res.iloc[0]

        if dad_pick != "Just show me the model":
            dad_pct = res.get(dad_pick, 0.0)
            if dad_pick == top_pitch:
                st.success(f"**Exact match!** Both you and the model lean **{top_pitch}** ({top_pct:.1f}%).")
            else:
                st.info(
                    f"**Interesting split:** You called **{dad_pick}** (model gives it **{dad_pct:.1f}%**), "
                    f"while the model favors **{top_pitch}** (**{top_pct:.1f}%**). Worth noting *why* you'd go the other way!"
                )

        bench_label = bench_bundle.get("bench_label", "MLB Avg")
        is_team_bench = bench_bundle.get("is_team_benchmark", False)
        show_mlb_cmp = (
            compare_enabled
            and bench_bundle.get("has_data", False)
            and not bench_bundle.get("is_self_cmp", False)
        )
        mlb_probs = pd.Series(dtype=float)
        mlb_n = 0
        mlb_lvl = ""
        if show_mlb_cmp:
            mlb_probs, mlb_n, mlb_lvl = compute_league_tendency_probs(
                bench_bundle["sequencing"],
                batter_hand=m_hand,
                balls=m_balls,
                strikes=m_strikes,
                runners=m_runners,
                prev_pitch=m_prev_p,
                prev_height=m_prev_h,
                prev_result=m_prev_r,
                staff_role_filter=staff_role_filter,
                staff_hand_filter=staff_hand_filter,
                min_n=10 if is_team_bench else 25,
            )
            if mlb_probs.empty:
                show_mlb_cmp = False

        fig3, ax3 = plt.subplots(figsize=(8.6, 4.2))
        sns.barplot(x=res.values, y=res.index, ax=ax3, palette="magma", hue=res.index, legend=False)
        max_x = float(res.max())
        mlb_lookup = {}
        if show_mlb_cmp:
            mlb_lookup = mlb_probs.to_dict()
            mx = [mlb_lookup.get(p, 0.0) for p in res.index]
            my = np.arange(len(res.index))
            max_x = max(max_x, max(mx, default=0.0))
            ax3.scatter(
                mx,
                my,
                marker="D",
                s=68,
                color="#111111",
                edgecolor="white",
                linewidth=0.9,
                zorder=5,
                label=f"{bench_label} ({mlb_lvl}, n={mlb_n:,})",
            )
            ax3.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

        ax3.set_title(
            f"Model Prediction — {entity_label} | {m_balls}-{m_strikes} vs {m_hand}HB ({m_runners})\n"
            f"After: {m_prev_p} ({m_prev_h}, {m_prev_r}) | {m_tto} TTO"
        )
        ax3.set_xlabel("Predicted Probability (%)")
        ax3.set_ylabel("")
        ax3.set_xlim(0, max(50.0, min(115.0, max_x + 16.0)))
        for i, (p_lbl, v) in enumerate(zip(res.index, res.values)):
            txt_x = max(v, mlb_lookup.get(p_lbl, 0.0)) + 1.8 if show_mlb_cmp else v + 1.5
            ax3.text(txt_x, i, f"{v:.1f}%", va="center", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

        if show_mlb_cmp:
            diffs = {p: float(v) - float(mlb_lookup.get(p, 0.0)) for p, v in res.items()}
            biggest_p = max(diffs, key=lambda k: abs(diffs[k]))
            st.caption(
                f"Biggest break vs. {bench_label} ({mlb_lvl}, n={mlb_n:,}): "
                f"**{biggest_p}** ({diffs[biggest_p]:+.1f} pp relative to {bench_label})."
            )

    with st.expander("📈 Model Accuracy & Backtest Stats (Chronological 80/20 Split)"):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Test Sample", f"{metrics['test_n']:,} pitches", help=col_tip("Test Sample"))
        b2.metric("Naive Baseline (#1 Pitch)", f"{metrics['naive_acc']:.1f}%", help=col_tip("Naive Baseline (#1 Pitch)"))
        b3.metric(
            "Model Top-1 Accuracy",
            f"{metrics['top1']:.1f}%",
            f"{metrics['top1'] - metrics['naive_acc']:+.1f}%",
            help=col_tip("Model Top-1 Accuracy"),
        )
        b4.metric("Model Top-2 Accuracy", f"{metrics['top2']:.1f}%", help=col_tip("Model Top-2 Accuracy"))
        st.caption(
            f"Multi-class Log-Loss: {metrics['log_loss']:.3f} — lower means sharper, more honest probability reads on unseen pitches."
        )
