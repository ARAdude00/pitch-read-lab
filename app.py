import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import streamlit as st
import lightgbm as lgb
from sklearn.metrics import accuracy_score, log_loss
from pybaseball import playerid_lookup, statcast_pitcher

st.set_page_config(
    page_title="Pitch Read & Sequencing Lab",
    page_icon="⚾",
    layout="wide",
)

PRESET_PITCHERS = {
    "Logan Gilbert": ("gilbert", "logan"),
    "George Kirby": ("kirby", "george"),
    "Bryan Woo": ("woo", "bryan"),
    "Luis Castillo": ("castillo", "luis"),
    "Bryce Miller": ("miller", "bryce"),
    "Tarik Skubal": ("skubal", "tarik"),
    "Paul Skenes": ("skenes", "paul"),
    "Garrett Crochet": ("crochet", "garrett"),
    "Look Up Any MLB Pitcher...": None,
}

SEASON_RANGES = {
    "2026 Season": ("2026-03-25", "2026-10-01"),
    "2025–2026 (2 Seasons)": ("2025-03-25", "2026-10-01"),
    "2024–2026 (3 Seasons)": ("2024-03-25", "2026-10-01"),
}


def bucket_result(desc: str) -> str:
    if desc in ("swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"):
        return "Whiff"
    if desc == "called_strike":
        return "Called Strike"
    if desc in ("foul", "foul_bunt"):
        return "Foul"
    if desc in ("ball", "blocked_ball", "pitchout", "hit_by_pitch"):
        return "Ball"
    return "Other"


@st.cache_data(show_spinner="Downloading Statcast pitch data...", ttl=86400)
def load_pitcher_data(last_name: str, first_name: str, start_dt: str, end_dt: str) -> pd.DataFrame:
    lookup = playerid_lookup(last_name.strip().lower(), first_name.strip().lower())
    if lookup.empty:
        return pd.DataFrame()

    mlbam_id = int(
        lookup.sort_values("mlb_played_last", ascending=False, na_position="last")
        .iloc[0]["key_mlbam"]
    )
    df = statcast_pitcher(start_dt, end_dt, player_id=mlbam_id)
    if df.empty:
        return df

    df = df.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"]).copy()
    df["pitch_name"] = df["pitch_name"].fillna("Unknown")

    # Opponent team (Top = away bats, Bot = home bats)
    df["opp_team"] = np.where(df["inning_topbot"] == "Top", df["away_team"], df["home_team"])

    # Times Through the Order (1st, 2nd, 3rd+)
    pa_order = (
        df[["game_pk", "batter", "at_bat_number"]]
        .drop_duplicates()
        .sort_values(["game_pk", "at_bat_number"])
    )
    pa_order["tto_num"] = pa_order.groupby(["game_pk", "batter"]).cumcount() + 1
    pa_order["tto"] = pa_order["tto_num"].apply(
        lambda x: "3rd+" if x >= 3 else ("1st" if x == 1 else "2nd")
    )
    df = df.merge(
        pa_order[["game_pk", "at_bat_number", "tto"]],
        on=["game_pk", "at_bat_number"],
        how="left",
    )

    # Pitch height relative to batter's strike zone
    sz_top = df["sz_top"].fillna(3.5)
    sz_bot = df["sz_bot"].fillna(1.5)
    zone_h = (sz_top - sz_bot).clip(lower=1.0)
    df["pitch_height"] = np.select(
        [df["plate_z"] >= (sz_top - zone_h / 3), df["plate_z"] <= (sz_bot + zone_h / 3)],
        ["Up / Elevated", "Down / Low"],
        default="Middle",
    )
    df["pitch_result"] = df["description"].apply(bucket_result)

    # Previous pitch context within the same at-bat
    ab_grp = df.groupby(["game_pk", "at_bat_number"])
    df["prev_pitch"] = ab_grp["pitch_name"].shift(1).fillna("First Pitch of AB")
    df["prev_height"] = ab_grp["pitch_height"].shift(1).fillna("First Pitch of AB")
    df["prev_result"] = ab_grp["pitch_result"].shift(1).fillna("First Pitch of AB")

    return df.dropna(subset=["plate_x", "plate_z"]).copy()


@st.cache_resource(show_spinner="Training next-pitch prediction model...")
def train_pitch_model(cache_key: str, df: pd.DataFrame):
    model_df = df.copy()
    pitch_counts = model_df["pitch_name"].value_counts()
    valid_pitches = pitch_counts[pitch_counts >= 15].index.tolist()
    model_df = model_df[model_df["pitch_name"].isin(valid_pitches)].copy()

    if len(valid_pitches) < 2 or len(model_df) < 80:
        return None

    model_df["r1"] = model_df["on_1b"].notna().astype(int)
    model_df["r2"] = model_df["on_2b"].notna().astype(int)
    model_df["r3"] = model_df["on_3b"].notna().astype(int)

    cat_cols = ["stand", "tto", "opp_team", "prev_pitch", "prev_height", "prev_result"]
    num_cols = ["balls", "strikes", "outs_when_up", "r1", "r2", "r3", "pitch_number"]
    feature_cols = cat_cols + num_cols

    categories = {}
    for col in cat_cols:
        model_df[col] = model_df[col].astype("category")
        categories[col] = model_df[col].cat.categories.tolist()

    classes = sorted(model_df["pitch_name"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    model_df["target"] = model_df["pitch_name"].map(class_to_idx)

    split_idx = int(len(model_df) * 0.80)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=20,
        subsample_for_bin=5000,
        random_state=42,
        verbose=-1,
    )
    clf.fit(train_df[feature_cols], train_df["target"])

    probs = clf.predict_proba(test_df[feature_cols])
    preds = probs.argmax(axis=1)
    y_test = test_df["target"].values

    top1 = accuracy_score(y_test, preds) * 100
    top2 = np.mean([y in np.argsort(p)[-2:] for y, p in zip(y_test, probs)]) * 100
    ll = log_loss(y_test, probs, labels=list(range(len(classes))))
    naive_acc = (y_test == train_df["target"].mode()[0]).mean() * 100

    return {
        "clf": clf,
        "classes": classes,
        "cat_cols": cat_cols,
        "categories": categories,
        "metrics": {
            "test_n": len(test_df),
            "naive_acc": naive_acc,
            "top1": top1,
            "top2": top2,
            "log_loss": ll,
        },
    }


# --- Header & Built-In Instructions ---
st.title("⚾ Pitch Read & Sequencing Lab")
st.caption("Explore real Statcast pitch sequencing, location heatmaps, and test your pitch reads against a live prediction model.")

with st.expander("📖 How to Use This Tool (Quick Guide)", expanded=False):
    st.markdown(
        """
        **1. Pick a Pitcher (Left Sidebar):** Choose from the preset list or pick **Look Up Any MLB Pitcher...** to type any active pitcher's name. If sample sizes get small, switch **Data Window** to 2 or 3 seasons.

        **2. Tab 1 — Sequencing & Tendency Lab:** Dial in the count, batter handedness, runners, times through the order (TTO), or the **previous pitch & height** (e.g., *1-2 count right after an Elevated 4-Seam Fastball*). Charts update automatically.
        * *Reading the Location Map:* Plotted from the **catcher's view** — the left side is the right-handed batter's box (RHB) and the right side is the left-handed batter's box (LHB). Darker red means higher pitch concentration.

        **3. Tab 2 — Call the Pitch (Coach vs. Model):** Set up any game situation, pick the pitch *you* would call, and click **Reveal Model Prediction** to compare your read against what the AI model expects.
        """
    )

# --- Sidebar: Pitcher & Season Selection ---
with st.sidebar:
    st.header("1. Choose Pitcher")
    pitcher_choice = st.selectbox("Pitcher", list(PRESET_PITCHERS.keys()))

    if PRESET_PITCHERS[pitcher_choice] is None:
        first_name = st.text_input("First Name", value="tarik")
        last_name = st.text_input("Last Name", value="skubal")
        pitcher_label = f"{first_name.strip().title()} {last_name.strip().title()}"
    else:
        last_name, first_name = PRESET_PITCHERS[pitcher_choice]
        pitcher_label = pitcher_choice

    season_label = st.selectbox("Data Window", list(SEASON_RANGES.keys()), index=0)
    start_dt, end_dt = SEASON_RANGES[season_label]

    st.divider()
    st.caption("Tip: First load for a new pitcher takes ~10–15 seconds. After that, all filters update instantly.")

df = load_pitcher_data(last_name, first_name, start_dt, end_dt)

if df.empty:
    st.warning(
        f"No Statcast pitches found for **{pitcher_label}** in **{season_label}**. "
        "Double-check spelling or switch to a wider Data Window in the sidebar."
    )
    st.stop()

pitch_list = sorted(df["pitch_name"].unique().tolist())
opp_list = ["All"] + sorted(df["opp_team"].dropna().unique().tolist())

tab1, tab2 = st.tabs(["📊 Sequencing & Tendency Lab", "🎯 Call the Pitch (Coach vs. Model)"])

# =========================================================
# TAB 1: SEQUENCING & TENDENCY LAB
# =========================================================
with tab1:
    st.subheader(f"{pitcher_label} — {season_label} ({len(df):,} total pitches)")

    st.markdown("**Game Situation**")
    r1c1, r1c2, r1c3, r1c4, r1c5, r1c6 = st.columns(6)
    batter_hand = r1c1.selectbox("Batter Hand", ["All", "R", "L"], key="t1_hand")
    balls = r1c2.selectbox("Balls", ["Any", "0", "1", "2", "3"], index=2, key="t1_balls")
    strikes = r1c3.selectbox("Strikes", ["Any", "0", "1", "2"], index=3, key="t1_strikes")
    outs = r1c4.selectbox("Outs", ["Any", "0", "1", "2"], key="t1_outs")
    runners = r1c5.selectbox("Bases", ["Any", "Bases Empty", "Runners On", "RISP (2nd/3rd)"], key="t1_bases")
    tto = r1c6.selectbox("Times Thru Order", ["Any", "1st", "2nd", "3rd+"], key="t1_tto")

    st.markdown("**Previous Pitch & Matchup Context**")
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    prev_p_opts = ["Any", "First Pitch of AB"] + pitch_list
    default_prev = prev_p_opts.index("4-Seam Fastball") if "4-Seam Fastball" in prev_p_opts else 0
    prev_pitch = r2c1.selectbox("Previous Pitch", prev_p_opts, index=default_prev, key="t1_prev_p")
    prev_height = r2c2.selectbox(
        "Previous Pitch Height",
        ["Any", "Up / Elevated", "Middle", "Down / Low", "First Pitch of AB"],
        index=1 if default_prev > 0 else 0,
        key="t1_prev_h",
    )
    prev_result = r2c3.selectbox(
        "Previous Pitch Result",
        ["Any", "Ball", "Called Strike", "Whiff", "Foul", "First Pitch of AB"],
        key="t1_prev_r",
    )
    opp_team = r2c4.selectbox("Opponent Team", opp_list, key="t1_opp")

    # Apply filters
    sub = df.copy()
    if batter_hand != "All":
        sub = sub[sub["stand"] == batter_hand]
    if balls != "Any":
        sub = sub[sub["balls"] == int(balls)]
    if strikes != "Any":
        sub = sub[sub["strikes"] == int(strikes)]
    if outs != "Any":
        sub = sub[sub["outs_when_up"] == int(outs)]
    if runners == "Bases Empty":
        sub = sub[sub["on_1b"].isna() & sub["on_2b"].isna() & sub["on_3b"].isna()]
    elif runners == "Runners On":
        sub = sub[sub["on_1b"].notna() | sub["on_2b"].notna() | sub["on_3b"].notna()]
    elif runners == "RISP (2nd/3rd)":
        sub = sub[sub["on_2b"].notna() | sub["on_3b"].notna()]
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
    if n == 0:
        st.info("No pitches matched that exact combination. Try setting one filter back to **Any** or widening the Data Window in the sidebar.")
    else:
        if n < 15:
            st.warning(f"Small sample size ({n} pitches). Consider loosening one filter or switching to 2–3 Seasons in the sidebar.")

        mix = sub["pitch_name"].value_counts(normalize=True).mul(100).round(1)
        swings = sub["description"].isin(
            ["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play", "foul_bunt", "missed_bunt"]
        ).sum()
        whiffs = sub["description"].isin(
            ["swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"]
        ).sum()
        whiff_str = f"{(whiffs / swings * 100):.1f}%" if swings > 0 else "N/A"

        m1, m2, m3 = st.columns(3)
        m1.metric("Matching Pitches", f"{n:,}")
        m2.metric("Most Likely Next Pitch", f"{mix.index[0]} ({mix.iloc[0]:.1f}%)")
        m3.metric("Whiff / Swing Rate", whiff_str)

        focus_opts = ["All"] + sorted(sub["pitch_name"].unique().tolist())
        map_focus = st.radio("Focus Location Heatmap on:", focus_opts, horizontal=True)
        heat_df = sub if map_focus == "All" else sub[sub["pitch_name"] == map_focus]

        col_left, col_right = st.columns(2)
        with col_left:
            fig1, ax1 = plt.subplots(figsize=(6.5, 5))
            sns.barplot(x=mix.values, y=mix.index, ax=ax1, palette="viridis", hue=mix.index, legend=False)
            ax1.set_title(f"{pitcher_label} — Next Pitch Mix (n={n})")
            ax1.set_xlabel("Usage (%)")
            ax1.set_ylabel("")
            ax1.set_xlim(0, 108)
            for i, v in enumerate(mix.values):
                ax1.text(v + 1.5, i, f"{v:.1f}%", va="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_right:
            fig2, ax2 = plt.subplots(figsize=(6.5, 5.5))
            if len(heat_df) >= 8:
                try:
                    sns.kdeplot(
                        data=heat_df, x="plate_x", y="plate_z",
                        fill=True, cmap="Reds", alpha=0.65, levels=8, thresh=0.1, ax=ax2,
                    )
                except Exception:
                    pass
            sns.scatterplot(
                data=heat_df, x="plate_x", y="plate_z",
                hue="pitch_name", s=55, alpha=0.85, edgecolor="white", linewidth=0.5, ax=ax2,
            )
            sz_bot = heat_df["sz_bot"].median() if heat_df["sz_bot"].notna().any() else 1.5
            sz_top = heat_df["sz_top"].median() if heat_df["sz_top"].notna().any() else 3.5
            ax2.add_patch(
                patches.Rectangle((-0.83, sz_bot), 1.66, sz_top - sz_bot, fill=False, edgecolor="black", linewidth=2)
            )
            ax2.set_xlim(-2.2, 2.2)
            ax2.set_ylim(0.5, 4.5)
            ax2.set_aspect("equal")
            ax2.set_title(f"Catcher's View Location (n={len(heat_df)})")
            ax2.set_xlabel("Horizontal Position (ft)  [← RHB Box | LHB Box →]")
            ax2.set_ylabel("Height from Ground (ft)")
            ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

# =========================================================
# TAB 2: CALL THE PITCH (COACH VS. MODEL)
# =========================================================
with tab2:
    st.subheader(f"Coach vs. Model — {pitcher_label}")
    st.write("Set up a situation, lock in what pitch you'd expect or call, then hit **Reveal Model Prediction**.")

    model_bundle = train_pitch_model(f"{last_name}_{first_name}_{start_dt}_{end_dt}", df)

    if model_bundle is None:
        st.warning("Not enough tracked pitches to train the prediction model for this selection. Try a wider Data Window in the sidebar.")
    else:
        metrics = model_bundle["metrics"]
        cats = model_bundle["categories"]
        classes = model_bundle["classes"]

        with st.form("coach_vs_model_form"):
            f1, f2, f3, f4 = st.columns(4)
            m_hand = f1.selectbox("Batter Hand", ["R", "L"], index=1)
            m_balls = f2.selectbox("Balls", [0, 1, 2, 3], index=1)
            m_strikes = f3.selectbox("Strikes", [0, 1, 2], index=2)
            m_outs = f4.selectbox("Outs", [0, 1, 2], index=1)

            f5, f6, f7, f8 = st.columns(4)
            m_runners = f5.selectbox(
                "Base State",
                ["Bases Empty", "1st Only", "RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded"],
                index=2,
            )
            m_tto = f6.selectbox("Times Thru Order", ["1st", "2nd", "3rd+"], index=1)
            m_opp = f7.selectbox("Opponent", sorted(cats["opp_team"]))
            m_pnum = f8.slider("Pitch # in At-Bat", min_value=1, max_value=10, value=4)

            f9, f10, f11 = st.columns(3)
            prev_p_cats = sorted(cats["prev_pitch"])
            def_p = prev_p_cats.index("4-Seam Fastball") if "4-Seam Fastball" in prev_p_cats else 0
            m_prev_p = f9.selectbox("Previous Pitch", prev_p_cats, index=def_p)

            prev_h_cats = sorted(cats["prev_height"])
            def_h = prev_h_cats.index("Up / Elevated") if "Up / Elevated" in prev_h_cats else 0
            m_prev_h = f10.selectbox("Previous Pitch Height", prev_h_cats, index=def_h)

            prev_r_cats = sorted(cats["prev_result"])
            def_r = prev_r_cats.index("Foul") if "Foul" in prev_r_cats else 0
            m_prev_r = f11.selectbox("Previous Pitch Result", prev_r_cats, index=def_r)

            st.divider()
            dad_pick = st.selectbox("Your Call (Optional — lock in before revealing):", ["Just show me the model"] + classes)
            submitted = st.form_submit_button("🎯 Reveal Model Prediction", type="primary", use_container_width=True)

        if submitted:
            r1 = 1 if m_runners in ("1st Only", "Bases Loaded") else 0
            r2 = 1 if m_runners in ("RISP (2nd)", "RISP (2nd & 3rd)", "Bases Loaded") else 0
            r3 = 1 if m_runners in ("RISP (2nd & 3rd)", "Bases Loaded") else 0

            row = pd.DataFrame([{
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
            }])
            for col in model_bundle["cat_cols"]:
                row[col] = pd.Categorical(row[col], categories=cats[col])

            probs = model_bundle["clf"].predict_proba(row)[0] * 100
            res = pd.Series(probs, index=classes).sort_values(ascending=False)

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

            fig3, ax3 = plt.subplots(figsize=(8.5, 4))
            sns.barplot(x=res.values, y=res.index, ax=ax3, palette="magma", hue=res.index, legend=False)
            ax3.set_title(
                f"Model Prediction — {pitcher_label} | {m_balls}-{m_strikes} vs {m_hand}HB ({m_runners})\n"
                f"After: {m_prev_p} ({m_prev_h}, {m_prev_r}) | {m_tto} TTO"
            )
            ax3.set_xlabel("Predicted Probability (%)")
            ax3.set_ylabel("")
            ax3.set_xlim(0, 108)
            for i, v in enumerate(res.values):
                ax3.text(v + 1.5, i, f"{v:.1f}%", va="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with st.expander("📈 Model Accuracy & Backtest Stats (Chronological 80/20 Split)"):
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Test Sample", f"{metrics['test_n']:,} pitches")
            b2.metric("Naive Baseline (#1 Pitch)", f"{metrics['naive_acc']:.1f}%")
            b3.metric("Model Top-1 Accuracy", f"{metrics['top1']:.1f}%", f"{metrics['top1'] - metrics['naive_acc']:+.1f}%")
            b4.metric("Model Top-2 Accuracy", f"{metrics['top2']:.1f}%")
            st.caption(f"Multi-class Log-Loss: {metrics['log_loss']:.3f} (lower means sharper probabilities).")
