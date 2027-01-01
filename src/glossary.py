"""Plain-English Dugout Stat Translator: single source of truth for tooltips & glossary modal."""

from __future__ import annotations

from typing import Iterable

import streamlit as st

GLOSSARY_CATEGORIES = [
    "Swings, Takes & Missing Bats",
    "Contact Quality (How Hard Did They Hit It?)",
    "Traditional Results vs. Stripping Out Luck & Defense",
    "The All-Pitch Verdict",
    "How the Computer Thinks (No Jargon)",
]

TAKE_TRAP_CALLOUT_MD = """
### ⚾ The .500 BA / 90% Take Trap (Why We Show `BA` Next to `In-Play%` and `xRV/100`)

Picture **100 pitches** of a back-door cutter or front-hip two-seamer thrown in `0-0` or `0-1` counts:
- **90 takes** (`90% Take%`) — **65 called strikes** (`65% CS%`) and **25 balls** (`25% Ball%`).
- **10 swings** (`10% Swing%`) — **4 whiffs**, **4 fouls**, and only **2 balls put in play** (`2% In-Play%`).
- On those 2 balls in play: **1 weak groundout** and **1 jam-shot bloop single**.

Look at the board:
- Raw **Batting Average (`BA`)** reads **`.500`** (1-for-2). We *keep* `BA` visible so you always see the actual hits in the box score — it really was 1-for-2.
- Yet **65% called strikes** with only **2% balls in play** is stealing free strikes all night long. Once you price every take, strike, whiff, ball, and quality of contact together, Expected Runs Saved reads roughly **`+2.0 xRV/100`** — genuinely *elite* pitching value.

**Bottom line:** Never yank a pitch just because `BA` spikes on a low-swing count. Check **`In-Play%`**, **`xwOBAcon`**, and **`xRV/100`** right next to it before calling a pitch hittable.
"""

# Each item holds a concise hover tooltip, full dugout read, pitcher-friendly scale, and header aliases.
GLOSSARY_ENTRIES: list[dict] = [
    # --- 1. Swings, Takes & Missing Bats ---
    {
        "key": "Take%",
        "label": "Take%",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of all pitches the hitter didn't swing at (called strikes + balls). High Take% with high CS% means you're stealing strikes.",
        "dugout_read": "Percentage of pitches where the bat stayed on the hitter's shoulder — combining called strikes and balls. On its own, Take% just tells you how passive hitters are on that pitch; pair it with CS% to see whether you're freezing them or missing the plate.",
        "scale": "Context metric — compare CS% vs. Ball% inside every take (MLB ~53% overall, higher on 0-0 / 3-0).",
        "aliases": ["Take %"],
    },
    {
        "key": "CS%",
        "label": "CS% (Called Strike %)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of all pitches frozen for a called strike. Free strikes without risking contact. Good: 18%+ | MLB Avg: ~16% | Danger: <13%.",
        "dugout_read": "Percentage of all pitches thrown that the umpire rung up as a strike with the hitter watching. Called strikes are pure gold on early counts and painted corners because they climb ahead in the count with zero chance of a barrel.",
        "scale": "Good: 18%+ | MLB Avg: ~16% | Danger: <13% (count-dependent — much higher on 0-0).",
        "aliases": ["CS %", "Called Strike %", "Called Strike%"],
    },
    {
        "key": "Ball%",
        "label": "Ball%",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of all pitches taken outside the zone for a ball (including HBP/blocked balls). Low = pounding the zone or getting chases.",
        "dugout_read": "Percentage of pitches that ended up as balls, pitchouts, or hit-by-pitches without a swing. High Ball% puts you behind in hitter counts where you have to groove a fastball.",
        "scale": "Good: <33% | MLB Avg: ~36% | Danger: 40%+.",
        "aliases": ["Ball %"],
    },
    {
        "key": "Swing%",
        "label": "Swing%",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of all pitches the hitter offered at (whiffs + fouls + balls in play). Tells you how aggressive hitters are against this pitch.",
        "dugout_read": "Percentage of total pitches where the hitter pulled the trigger. Swing% is the front door of the decision funnel: if hitters rarely swing (low Swing%), raw BA on ended at-bats comes from a tiny handful of balls in play.",
        "scale": "Context metric — MLB Avg ~47% overall (~28% on 0-0, ~60%+ with two strikes).",
        "aliases": ["Swing %"],
    },
    {
        "key": "Whiff%",
        "label": "Whiff% (Whiff / Swing %)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Swings-and-misses divided by total swings (includes foul tips & missed bunts). Good: 28%+ | MLB Avg: ~24% | Danger: <19%.",
        "dugout_read": "When the hitter does swing, how often does he come up empty? Whiff% measures pure bat-missing ability — how nasty the pitch's speed, ride, bite, or tunnel actually plays once a hitter commits.",
        "scale": "Good: 28%+ | MLB Avg: ~24% | Danger: <19% (35%+ is put-away elite for breaking/offspeed).",
        "aliases": ["Whiff/Swing%", "Whiff/Swing %", "Whiff / Swing Rate", "Hitter Whiff%", "Avg Whiff%"],
    },
    {
        "key": "Foul%",
        "label": "Foul%",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of all pitches fouled off. Early fouls help the pitcher gain strikes; two-strike fouls drive up pitch count.",
        "dugout_read": "Percentage of total pitches ticked foul (including foul bunts). Early in the count, a foul is a free strike. With two strikes, lots of fouls mean hitters are seeing the pitch well enough to stay alive and tax your arm.",
        "scale": "Context metric — MLB Avg ~18% overall.",
        "aliases": ["Foul %"],
    },
    {
        "key": "CSW%",
        "label": "CSW% (Called Strikes + Whiffs)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Combined Called Strikes + Whiffs over all pitches. Best quick pulse of command + stuff. Good: 30%+ | MLB Avg: ~28% | Danger: <25%.",
        "dugout_read": "The single cleanest old-school pulse check for a pitcher's outing: add every pitch frozen for a strike plus every swing-and-miss, divided by total pitches thrown. It rewards both a guy who paints corners and a guy who blows doors off.",
        "scale": "Good: 30%+ | MLB Avg: ~28% | Danger: <25%.",
        "aliases": ["CSW %"],
    },
    {
        "key": "In-Play%",
        "label": "In-Play%",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Balls put in play divided by TOTAL pitches thrown. Crucial context next to BA so 1 bloop hit on 50 pitches doesn't fool you.",
        "dugout_read": "Percentage of all pitches thrown that get put in fair play (hits + outs on contact). Always read this right next to Batting Average: if hitters only put 2% or 5% of pitches in play, raw BA is swinging wildly on just a few balls.",
        "scale": "Good: <15% (low contact risk) | MLB Avg: ~17–18% | Danger: 21%+ (unless weak groundballs).",
        "aliases": ["In-Play %", "In-Play Rate (In-Play%)"],
    },
    {
        "key": "Thrown %",
        "label": "Thrown % (Pitch Usage)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of all pitches in this situation that were this pitch type (Pitches ÷ Total Situation Pitches).",
        "dugout_read": "How often the pitcher went to this pitch in the selected situation. Check Thrown % first to see whether a pitch is a true staple or an occasional surprise weapon.",
        "scale": "Context metric — sums to 100% across the arsenal in any given count or situation.",
        "aliases": ["Thrown%", "Usage %", "Usage%", "Actual Usage %", "Most Likely Next Pitch"],
    },
    {
        "key": "Strike%",
        "label": "Strike% (All Non-Ball Pitches)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of all pitches resulting in a strike or ball in play — (Called Strikes + Whiffs + Fouls + BIP) ÷ Total Pitches (all non-ball/non-HBP pitches).",
        "dugout_read": "Every pitch that wasn't a ball or hit-by-pitch: called strikes, whiffs, fouls, and balls put in play. High Strike% means the pitcher is attacking the zone or earning swings and avoiding free passes.",
        "scale": "Good: 66%+ | MLB Avg: ~64% | Danger: <60%.",
        "aliases": ["Strike %", "Overall Strike%", "All Pitches Strike%"],
    },
    {
        "key": "Whiff% (All)",
        "label": "Whiff% (All Pitches)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Share of ALL pitches thrown (including takes) that generated a swing-and-miss — Whiffs ÷ Total Pitches.",
        "dugout_read": "Unlike Whiff/Swing% (which only counts swings), Whiff% (All) shows how many pitches out of every 100 thrown actually miss a bat — making the 100% Pitch Breakdown sum cleanly to 100%.",
        "scale": "Good: 14%+ | MLB Avg: ~11–12% | Danger: <9%.",
        "aliases": ["Whiff % (All)"],
    },
    {
        "key": "Chase%",
        "label": "Chase% (O-Swing%)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "How often a hitter swings at pitches outside the strike zone. High Chase% means expand with two strikes; low means earn strikes in the zone.",
        "dugout_read": "Percentage of pitches thrown outside the rulebook strike zone that a hitter expands to swing at. Against an aggressive chaser (32%+), bury sliders and splitters below the knees; against a patient hitter (<24%), you have to win inside the zone.",
        "scale": "Hitter discipline: Free Swinger 32%+ | MLB Avg ~28% | Selective <24%.",
        "aliases": ["Chase %", "Avg Chase%", "O-Swing%"],
    },
    {
        "key": "Z-Whiff%",
        "label": "Z-Whiff% (In-Zone Miss %)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "How often a hitter swings and misses at pitches INSIDE the strike zone. High Z-Whiff% lets power arms attack up in the zone.",
        "dugout_read": "Whiff rate strictly on swings at strikes. Hitters with high Z-Whiff% get beat by ride fastballs at the top of the zone or sharp stuff inside the black — they miss even when you throw it right in the frame.",
        "scale": "Hitter miss rate: High (attack zone) 20%+ | MLB Avg ~16% | Low (tough pest) <12%.",
        "aliases": ["Z-Whiff %", "Zone-Whiff%"],
    },
    {
        "key": "K%",
        "label": "K% (Strikeout Rate)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Strikeouts per plate appearance. Defense-independent outs. Good: 26%+ | MLB Avg: ~22% | Danger: <18%.",
        "dugout_read": "Share of completed plate appearances that end in a punchout. Still the cleanest out a pitcher can get because no fielder can bobble it and no runner can steal on it.",
        "scale": "Good: 26%+ | MLB Avg: ~22% | Danger: <18%.",
        "aliases": ["K %", "Strikeout Rate (K%)"],
    },
    {
        "key": "BB%",
        "label": "BB% (Walk Rate)",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Walks per plate appearance. Free passes kill innings. Good: <6.5% | MLB Avg: ~8.2% | Danger: 10%+.",
        "dugout_read": "Share of plate appearances that end in a walk (including intentional walks). Walks hand hitters free traffic and force pitchers into the stretch with higher pitch counts.",
        "scale": "Good: <6.5% | MLB Avg: ~8.2% | Danger: 10%+.",
        "aliases": ["BB %", "BB_HBP%", "Walk + HBP Rate"],
    },

    # --- 2. Contact Quality (How Hard Did They Hit It?) ---
    {
        "key": "BIP",
        "label": "BIP (Balls in Play)",
        "category": "Contact Quality (How Hard Did They Hit It?)",
        "tooltip": "Total fair balls hit into play (hits, field outs, double plays, sac flies, errors). Check BIP count before trusting any contact stat.",
        "dugout_read": "Every pitch put in fair play. Checking the raw BIP count tells you whether an Exit Velo, Barrel%, or Batting Average split is backed by real sample size or just three swings.",
        "scale": "Reliability guide: <15 BIP = noisy | 50+ BIP = starting to stabilize | 200+ = trustworthy.",
        "aliases": ["Balls in Play (BIP)", "Tracked_BIP"],
    },
    {
        "key": "Avg EV",
        "label": "Avg / Max Exit Velo (mph)",
        "category": "Contact Quality (How Hard Did They Hit It?)",
        "tooltip": "Average (or peak) bat-off-ball speed in mph. Lower is weaker contact for pitchers. Good: <87 mph | MLB Avg: ~88.5 | Danger: 90+ mph.",
        "dugout_read": "How fast the ball came off the barrel as measured off the bat. Max EV shows the hardest mistake allowed; Avg EV measures how consistently you kept hitters off the sweet spot.",
        "scale": "Good: <87.0 mph | MLB Avg: ~88.5 mph | Danger: 90.0+ mph.",
        "aliases": ["Avg EV (mph)", "Avg Exit Velo", "Max EV", "Avg_EV", "Max_EV"],
    },
    {
        "key": "Avg LA",
        "label": "Launch Angle (°)",
        "category": "Contact Quality (How Hard Did They Hit It?)",
        "tooltip": "Vertical angle off the bat in degrees. Negative = grounders; 10–25° = dangerous line drives & homers; 45°+ = harmless popups.",
        "dugout_read": "The angle the ball left the bat relative to the ground. Pitchers usually love negative/low angles (easy groundballs for the infield) or steep popups (50°+). The danger zone is 10° to 30° when paired with hard contact.",
        "scale": "Pitcher sweet spot: <6° (grounders) or >45° (popups) | Danger: 12–28° line drives & deep fly balls.",
        "aliases": ["Avg Launch Angle", "Avg_LA", "Launch Angle"],
    },
    {
        "key": "Hard-Hit%",
        "label": "Hard-Hit% (95+ mph)",
        "category": "Contact Quality (How Hard Did They Hit It?)",
        "tooltip": "Share of tracked balls in play hit 95+ mph off the bat. Good: <35% | MLB Avg: ~39% | Danger: 44%+.",
        "dugout_read": "Percentage of balls in play hammered at 95 mph or harder — the Statcast line where batting average and extra-base damage jump sharply, even if some of those rockets turn into loud outs.",
        "scale": "Good: <35% | MLB Avg: ~39% | Danger: 44%+.",
        "aliases": ["Hard-Hit% (95+ mph)", "HardHit%", "Hard-Hit %"],
    },
    {
        "key": "Barrel%",
        "label": "Barrel%",
        "category": "Contact Quality (How Hard Did They Hit It?)",
        "tooltip": "Share of batted balls struck with the ideal speed + angle combo for homers/doubles (Statcast class 6). Good: <6% | MLB Avg: ~8% | Danger: 10%+.",
        "dugout_read": "The true 'squared-up mistake' tracker: batted balls combining elite exit velocity with the right launch angle (historically ~.500+ BA and ~1.500+ SLG across MLB). One bloop hit isn't a barrel; a 106 mph shot at 27° is.",
        "scale": "Good: <6.0% | MLB Avg: ~8.0% | Danger: 10.5%+.",
        "aliases": ["Barrel %"],
    },
    {
        "key": "GB%",
        "label": "GB% / LD% / FB%",
        "category": "Contact Quality (How Hard Did They Hit It?)",
        "tooltip": "Share of balls in play hit as grounders (GB%), line drives (LD%), or flies/popups (FB%). Grounders keep the ball in the yard.",
        "dugout_read": "Batted-ball trajectory mix: sinkerballers thrive on 48%+ GB% (double plays, no homers), while high-ride four-seamers live with harmless popups and weak flies. Line drives (LD%) are the toughest balls to catch — keep LD% low.",
        "scale": "GB% Good: 48%+ (MLB ~44%) | LD% Good: <18% (MLB ~20% — lower is better).",
        "aliases": ["GB %", "LD%", "LD %", "FB%", "FB %"],
    },

    # --- 3. Traditional Results vs. Stripping Out Luck & Defense ---
    {
        "key": "BA",
        "label": "BA (Batting Average)",
        "category": "Traditional Results vs. Stripping Out Luck & Defense",
        "tooltip": "Actual Hits ÷ At-Bats. Always kept on the board! Good: <.220 | MLB Avg: ~.243 | Danger: .275+. Always check In-Play% on low-swing counts.",
        "dugout_read": "Classic Hits divided by At-Bats — we keep it front and center on every tab because actual results matter. Just remember two old-school caveats: BA ignores walks and power (doubles/homers), and on low-swing counts a single bloop hit in 2 balls in play prints a scary `.500` even if you dominated the count.",
        "scale": "Good: <.220 | MLB Avg: ~.243 | Danger: .275+ (read next to In-Play% & xwOBA).",
        "aliases": ["Overall BA", "Batting Average (BA)", "Ending BA", "BA Allowed"],
    },
    {
        "key": "OBP",
        "label": "OBP (On-Base Percentage)",
        "category": "Traditional Results vs. Stripping Out Luck & Defense",
        "tooltip": "Actual times reaching base via hit, walk, or HBP. Good: <.290 | MLB Avg: ~.312 | Danger: .340+.",
        "dugout_read": "How often batters reach first base without making an out (hits, walks, and hit-by-pitches). Keeps pitchers honest about free passes alongside hits allowed.",
        "scale": "Good: <.290 | MLB Avg: ~.312 | Danger: .340+.",
        "aliases": ["Overall OBP"],
    },
    {
        "key": "SLG",
        "label": "SLG (Slugging Percentage)",
        "category": "Traditional Results vs. Stripping Out Luck & Defense",
        "tooltip": "Total bases divided by at-bats (singles=1, doubles=2, triples=3, HR=4). Good: <.360 | MLB Avg: ~.400 | Danger: .450+.",
        "dugout_read": "Measures damage allowed per at-bat by counting total bases instead of treating a wall-scraper single the same as a three-run blast.",
        "scale": "Good: <.360 | MLB Avg: ~.400 | Danger: .450+.",
        "aliases": ["Slugging"],
    },
    {
        "key": "wOBA",
        "label": "wOBA (Weighted On-Base Avg)",
        "category": "Traditional Results vs. Stripping Out Luck & Defense",
        "tooltip": "One-number scoreboard of ACTUAL run damage allowed per PA (walks, hits, HRs weighted fairly). Good: <.290 | MLB Avg: ~.312 | Danger: .340+.",
        "dugout_read": "Looks just like OBP on a .300-ish scale, except it weights every outcome (walk, single, double, triple, HR, out) by how many runs it actually creates. Think of it as the honest, defense-included version of the box score line.",
        "scale": "Good: <.290 | MLB Avg: ~.312 | Danger: .340+.",
        "aliases": ["Actual wOBA"],
    },
    {
        "key": "xwOBA",
        "label": "xwOBA (Expected wOBA)",
        "category": "Traditional Results vs. Stripping Out Luck & Defense",
        "tooltip": "Statcast Expected wOBA on all ended PAs (K, BB, HBP + BIP exit speed/angle). Strips out wind, shifts & diving catches. Good: <.290 | Avg: ~.312.",
        "dugout_read": "The exact same OBP-like scale as wOBA, using strikeouts, walks, HBPs, and *how hard* each ball in play was hit (exit velocity + launch angle) instead of where it landed. Strips out bloopers, sun-balls, wind, and Gold Glove plays so you see what the pitcher truly deserved.",
        "scale": "Good: <.290 | MLB Avg: ~.312 | Danger: .340+.",
        "aliases": ["Avg xwOBA", "Expected wOBA"],
    },
    {
        "key": "xwOBAcon",
        "label": "xwOBAcon (Expected Damage on Contact)",
        "category": "Traditional Results vs. Stripping Out Luck & Defense",
        "tooltip": "Expected wOBA strictly on BALLS IN PLAY. Tells you how dangerous the contact is when hitters connect. Good: <.320 | MLB Avg: ~.365 | Danger: .410+.",
        "dugout_read": "Grades *only* the contact allowed — ignoring strikeouts and walks — by pricing exit velocity and launch angle on every ball in play. A great way to spot a sinker or cutter that induces weak contact even before the strikeouts show up.",
        "scale": "Good: <.320 | MLB Avg: ~.365 | Danger: .410+ (note: contact-only, so higher than overall xwOBA).",
        "aliases": ["xwOBA on Contact"],
    },
    {
        "key": "xBA",
        "label": "xBA / BIP xBA (Expected Batting Avg)",
        "category": "Traditional Results vs. Stripping Out Luck & Defense",
        "tooltip": "Expected hit probability on tracked balls in play from exit speed + launch angle. Compare to actual BA to spot bloop luck or great defense.",
        "dugout_read": "Ask: 'Across MLB, how often does a ball hit at that exact speed and angle fall for a hit?' Compare BIP xBA against actual BA to tell instantly whether a pitch is genuinely getting shelled or just getting burned by bleeders.",
        "scale": "BIP-only Good: <.270 | MLB Avg: ~.310–.330 | Danger: .360+ (higher than overall BA because Ks are excluded).",
        "aliases": ["BIP xBA", "BIP_xBA", "Expected BA"],
    },

    # --- 4. The All-Pitch Verdict ---
    {
        "key": "RV/100",
        "label": "RV/100 (Actual Runs Saved / 100 Pitches)",
        "category": "The All-Pitch Verdict",
        "tooltip": "ACTUAL runs saved per 100 pitches thrown (+ = good for pitcher, - = runs allowed). Good: +1.0+ | MLB Avg: 0.0 | Danger: -1.0 or worse.",
        "dugout_read": "Every single pitch — ball, called strike, whiff, foul, weak grounder, or homer — changes the odds of scoring in that inning. RV/100 adds up every actual change and scales it to 100 pitches. Positive (+) means the pitcher is *saving* runs; negative (-) means giving them up.",
        "scale": "Pitcher Elite: +1.5+ | Good: +0.5 to +1.5 | MLB Avg: 0.0 | Danger: -1.0 or worse.",
        "aliases": ["Runs Saved/100", "Runs Saved / 100", "RV / 100", "RV100", "Pitcher RV/100", "Staff/Pitcher Baseline (RV/100)"],
    },
    {
        "key": "xRV/100",
        "label": "xRV/100 (Expected Runs Saved / 100 Pitches)",
        "category": "The All-Pitch Verdict",
        "tooltip": "LUCK-ADJUSTED Runs Saved per 100 pitches (+ = good for pitcher). Keeps every ball, called strike, whiff & foul, and swaps BIP luck for exit speed/angle.",
        "dugout_read": "Our best all-pitch truth teller. Every ball, called strike, foul, and whiff keeps its exact count value, while balls in play are graded on *contact quality* (xwOBA) instead of lucky bloops or diving catches. Positive (+) means winning pitch; negative (-) means losing pitch.",
        "scale": "Pitcher Elite: +1.5+ | Good: +0.5 to +1.5 | MLB Avg: 0.0 | Danger: -1.0 or worse.",
        "aliases": ["xRV / 100", "xRV100", "Pitcher xRV/100", "Expected Runs Saved (xRV/100)", "Pitcher Baseline (xRV/100)"],
    },

    # --- 5. How the Computer Thinks (No Jargon) ---
    {
        "key": "TTO",
        "label": "TTO (Times Through the Order)",
        "category": "How the Computer Thinks (No Jargon)",
        "tooltip": "1st, 2nd, or 3rd+ matchup between this same pitcher and batter in the same game. Hitters adjust noticeably the 3rd time through.",
        "dugout_read": "Tracks whether a hitter is seeing the pitcher for the 1st, 2nd, or 3rd+ time that day. Catchers and coaches often change pitch mix the second and third time around the lineup so hitters can't sit on the same sequence.",
        "scale": "Typical MLB penalty: hitters jump ~20–30 points of wOBA the 3rd time through.",
        "aliases": ["Times Thru Order"],
    },
    {
        "key": "Optimal Mix %",
        "label": "Optimal Mix %",
        "category": "How the Computer Thinks (No Jargon)",
        "tooltip": "Suggested pitch usage % that leans into your best matchup pitches without becoming 100% predictable and tipping the hitter off.",
        "dugout_read": "Even if a slider grades as your #1 pitch against a hitter, throwing it 100% of the time lets a big-leaguer sit on it and hammer it. Optimal Mix % balances your best stuff with enough secondary pitches to keep the hitter honest and off-balance.",
        "scale": "Green bar > Gray bar = pitch is under-thrown relative to its matchup value.",
        "aliases": ["Recommended Mix (#1)"],
    },
    {
        "key": "Small-Sample Guard",
        "label": "Small-Sample Guard (Empirical Bayes)",
        "category": "How the Computer Thinks (No Jargon)",
        "tooltip": "Pulls tiny counts or rare matchups gently back toward the pitcher's broader track record so 3 lucky pitches don't hijack a call.",
        "dugout_read": "Think of a pitching coach refusing to scrap a gameplan off two pitches. When an exact spot (like `2-1, RISP vs. LHB`) only has a handful of pitches, the app blends that small slice with the pitcher's count-group and overall baseline so one stray homer or lucky bloop doesn't skew the Optimal Call.",
        "scale": "More real pitches in the exact count = less blending, more trust in the specific split.",
        "aliases": ["Empirical Bayes"],
    },
    {
        "key": "Hitter Archetypes",
        "label": "Hitter Archetypes (K-Means Clustering)",
        "category": "How the Computer Thinks (No Jargon)",
        "tooltip": "Groups MLB hitters into 5 realistic dugout profiles (Power Threats, Low-Whiff Pests, Chasers, Patient, Balanced) using Savant discipline & damage.",
        "dugout_read": "Instead of treating every hitter like a generic average batter, the app sorts qualified MLB hitters into 5 scouting buckets — Power / Damage Threats, Contact / Low-Whiff Pests, Aggressive Chasers, Patient / Disciplined, and Balanced — based on Chase%, Whiff%, BB%, Barrel%, and performance vs. Fastball/Breaking/Offspeed.",
        "scale": "Handy for scouting minor-league call-ups or rookies with thin MLB pitch-type samples.",
        "aliases": ["Statcast Archetype", "K-Means"],
    },
    {
        "key": "Matchup Edge",
        "label": "Matchup Edge",
        "category": "How the Computer Thinks (No Jargon)",
        "tooltip": "Hitter vulnerability bonus/penalty in RV/100 (+ = hitter struggles vs. this pitch; - = hitter crushes it). Combines pitch-type history + chase/whiff fit.",
        "dugout_read": "Translates the hitter's Statcast scouting report into the pitcher's point of view. Note that 'Hitter vs Pitch (RV/100)' is from the *hitter's* side (+ crushes it, - struggles), while 'Matchup Edge' flips it to the *pitcher's* side (+ helps pitcher, - hurts pitcher) and adds chase/whiff context.",
        "scale": "Pitcher Advantage: +0.5+ | Neutral: ~0.0 | Danger (hitter hot zone): -0.5 or lower.",
        "aliases": ["Statcast Matchup Edge", "Hitter vs Pitch (RV/100)", "vs Fastball", "vs Breaking", "vs Offspeed", "vs FB (RV/100)", "vs Brk (RV/100)", "vs Off (RV/100)"],
    },
    {
        "key": "LightGBM / Log-Loss",
        "label": "LightGBM / Log-Loss (Coach vs. Model)",
        "category": "How the Computer Thinks (No Jargon)",
        "tooltip": "Grades how sharp the tendency model's predicted probabilities are on unseen pitches (lower Log-Loss = sharper odds; higher Top-1/Top-2 = better reads).",
        "dugout_read": "In Tab 4, the computer studies past counts, runners, TTO, and the previous pitch to predict what's coming next — tested chronologically on the newest 20% of pitches it never saw during training. Top-1 / Top-2 Accuracy tells you how often the model nailed the pitch; Log-Loss scores how honest its confidence percentages were (lower is sharper).",
        "scale": "Log-Loss: depends on arsenal size (3-pitch mix ~0.95–1.05; 5-pitch mix ~1.30–1.50; lower = sharper).",
        "aliases": ["Log-Loss", "Model Top-1 Accuracy", "Model Top-2 Accuracy", "Naive Baseline (#1 Pitch)", "Test Sample"],
    },
    {
        "key": "Catcher's View",
        "label": "Catcher's View Strike Zone",
        "category": "How the Computer Thinks (No Jargon)",
        "tooltip": "Strike zone seen from BEHIND home plate looking toward the pitcher: left (-x) = right-handed batter's box; right (+x) = left-handed batter's box.",
        "dugout_read": "Every location chart and target quadrant (`Up & In`, `Down & Away`, etc.) uses the classic Catcher's View from behind the dish. Left side of the screen is the right-handed batter's box (in to RHH, away to LHH); right side is the left-handed batter's box (away to RHH, in to LHH).",
        "scale": "Rulebook plate width = 17 inches (-0.83 ft to +0.83 ft from center).",
        "aliases": ["Best Target", "Best Historical Target"],
    },
    {
        "key": "Pitches",
        "label": "Pitches / PA / Ended PAs",
        "category": "Swings, Takes & Missing Bats",
        "tooltip": "Raw pitch or completed plate appearance count. Bigger sample = steadier read.",
        "dugout_read": "Counts of total pitches thrown or completed plate appearances (hits, outs, strikeouts, walks, HBP, sac flies/bunts). Always check volume first so a hot streak over 15 pitches doesn't overshadow 500 pitches of history.",
        "scale": "Sample guide: <15 pitches = tiny | 100+ = useful tendency | 500+ = rock solid.",
        "aliases": ["Total Pitches", "Matching Pitches", "PA", "Completed PAs", "Ended PAs", "AB", "H / AB", "Hits", "Outs", "K", "BB", "HBP", "HR", "BB+HBP", "Hitter Pitches", "Top Put-Away Pitch", "Primary Pitch"],
    },
]

STAT_TOOLTIP_CUE = "💡 Hover over any column header or ? icon for a plain-English stat definition"

# Build authoritative dictionary mapping every canonical key, label, and alias to tooltip text.
STAT_HELP: dict[str, str] = {}
for _entry in GLOSSARY_ENTRIES:
    STAT_HELP[_entry["key"]] = _entry["tooltip"]
    STAT_HELP[_entry["label"]] = _entry["tooltip"]
    for _alias in _entry["aliases"]:
        STAT_HELP[_alias] = _entry["tooltip"]

# Explicit concise dugout definitions for every metric card, table column, and alias across Tabs 1–5
STAT_HELP.update({
    # Pitch Mix & Funnel
    "Pitch Type": "Pitch classification thrown (e.g., 4-Seam Fastball, Slider, Changeup). Marked with * when sample is small.",
    "Pitch": "Pitch classification evaluated in this matchup table.",
    "Count": "Ball-strike count (balls-strikes) when the pitch was thrown or the plate appearance ended.",
    "Thrown %": "Share of all pitches in this situation that were this pitch type (Pitches ÷ Total Situation Pitches).",
    "Thrown%": "Share of all pitches in this situation that were this pitch type (Pitches ÷ Total Situation Pitches).",
    "Usage %": "Share of all pitches in this situation that were this pitch type (Pitches ÷ Total Situation Pitches).",
    "Usage%": "Share of all pitches in this situation that were this pitch type (Pitches ÷ Total Situation Pitches).",
    "Most Likely Next Pitch": "Most frequently thrown pitch in this situation and its share of matching pitches.",
    "Strike%": "Share of all pitches resulting in a strike or ball in play — (Called Strikes + Whiffs + Fouls + BIP) ÷ Total Pitches (all non-ball/non-HBP pitches).",
    "Ball%": "Share of all pitches taken outside the zone for a ball, blocked ball, pitchout, or HBP (Ball / HBP ÷ Total Pitches).",
    "Called Strike%": "Share of all pitches frozen for a called strike (Called Strikes ÷ Total Pitches). Free strikes with zero contact risk.",
    "CS%": "Share of all pitches frozen for a called strike (Called Strikes ÷ Total Pitches). Free strikes with zero contact risk.",
    "Take%": "Share of all pitches the hitter didn't swing at (Called Strikes + Balls ÷ Total Pitches).",
    "Swing%": "Share of all pitches the hitter offered at (Swings ÷ Total Pitches = Whiffs + Fouls + BIP).",
    "Whiff%": "Swings-and-misses divided by total swings (includes foul tips & missed bunts). Good: 28%+ | MLB Avg: ~24% | Danger: <19%.",
    "Whiff/Swing%": "Swings-and-misses divided by total swings (Whiffs ÷ Swings). Good: 28%+ | MLB Avg: ~24% | Danger: <19%.",
    "Whiff/Swing %": "Swings-and-misses divided by total swings (Whiffs ÷ Swings). Good: 28%+ | MLB Avg: ~24% | Danger: <19%.",
    "Whiff / Swing Rate": "Swings-and-misses divided by total swings (Whiffs ÷ Swings). Good: 28%+ | MLB Avg: ~24% | Danger: <19%.",
    "Whiff% (All)": "Share of ALL pitches thrown (including takes) that generated a swing-and-miss (Whiffs ÷ Total Pitches).",
    "Foul%": "Share of all pitches fouled off (Fouls ÷ Total Pitches). Early fouls add strikes; two-strike fouls extend at-bats.",
    "In-Play%": "Balls put in play divided by TOTAL pitches thrown (BIP ÷ Total Pitches). Read next to BA so tiny samples don't mislead.",
    "In-Play %": "Balls put in play divided by TOTAL pitches thrown (BIP ÷ Total Pitches). Read next to BA so tiny samples don't mislead.",
    "In-Play Rate (In-Play%)": "Balls put in play divided by TOTAL pitches thrown (BIP ÷ Total Pitches). Read next to BA so tiny samples don't mislead.",
    "CSW%": "Called Strikes + Whiffs divided by total pitches thrown. Best single-number pulse of command + stuff (MLB Avg ~28%).",
    # Traditional & PA Results
    "BA": "Actual Hits ÷ At-Bats. Good: <.220 | MLB Avg: ~.243 | Danger: .275+. Always check In-Play% and BIP on small samples.",
    "Overall BA": "Actual Hits ÷ At-Bats across all matching ended plate appearances (MLB Avg ~.243).",
    "Batting Average (BA)": "Actual Hits ÷ At-Bats across matching ended plate appearances (MLB Avg ~.243). Always check In-Play%.",
    "Ending BA": "Actual Batting Average allowed on plate appearances ending on this pitch (Hits ÷ At-Bats).",
    "OBP": "Actual rate batters reach base via hit, walk, or HBP. Good: <.290 | MLB Avg: ~.312 | Danger: .340+.",
    "Overall OBP": "Actual on-base rate (hits, walks, HBP) across all matching ended plate appearances (MLB Avg ~.312).",
    "SLG": "Total bases divided by at-bats (1B=1, 2B=2, 3B=3, HR=4). Good: <.360 | MLB Avg: ~.400 | Danger: .450+.",
    "Pitches": "Total pitches thrown in this situation or row. Bigger sample = steadier read.",
    "Matching Pitches": "Total pitches matching every active filter combination.",
    "PA": "Completed plate appearances (hits, outs, strikeouts, walks, HBP, sacrifices, or interference).",
    "PAs": "Completed plate appearances ending in this count (denominator for PA-Ending Pitch Mix %).",
    "Completed PAs": "Total completed plate appearances matching active filters.",
    "Ended PAs": "Total plate appearances that ended on this pitch in this count.",
    "AB": "Official At-Bats (excludes walks, HBP, sacrifices, and catcher interference). Denominator for BA and SLG.",
    "H / AB": "Raw Hits over official At-Bats in this exact situation (e.g., 1/2 = .500 BA). Check BIP and In-Play% next to it!",
    "Hits": "Total singles, doubles, triples, and home runs allowed.",
    "Outs": "Total outs recorded (strikeouts + balls-in-play outs + sacrifices).",
    "K": "Total strikeouts recorded (only possible on 2-strike counts).",
    "K%": "Strikeouts per plate appearance. Good: 26%+ | MLB Avg: ~22% | Danger: <18%.",
    "Strikeout Rate (K%)": "Strikeouts per completed plate appearance (Good: 26%+ | MLB Avg: ~22%).",
    "BB": "Total walks allowed (including intentional walks).",
    "BB%": "Walks per plate appearance. Good: <6.5% | MLB Avg: ~8.2% | Danger: 10%+.",
    "Avg BB%": "Average walk rate per plate appearance for hitters in this archetype (MLB Avg ~8.2%).",
    "HBP": "Total hit-by-pitches.",
    "HR": "Total home runs allowed.",
    "BB+HBP": "Total free passes allowed (walks + hit-by-pitches).",
    "Walk + HBP Rate": "Share of completed plate appearances ending in a free pass (walk or HBP).",
    "Top Put-Away Pitch": "Pitch that finished the most outs (K + outs in play) in this count.",
    # Contact Quality
    "BIP": "Total fair balls hit into play (hits, field outs, double plays, sac flies, errors). Check BIP before trusting contact stats.",
    "Avg EV": "Average bat-off-ball exit velocity in mph (lower = weaker contact). Good: <87 mph | MLB Avg: ~88.5 | Danger: 90+ mph.",
    "Avg EV (mph)": "Average bat-off-ball exit velocity in mph (lower = weaker contact). Good: <87 mph | MLB Avg: ~88.5 | Danger: 90+ mph.",
    "Avg Exit Velo": "Average bat-off-ball exit velocity in mph (lower = weaker contact). Good: <87 mph | MLB Avg: ~88.5 | Danger: 90+ mph.",
    "Max EV": "Hardest tracked batted ball allowed in mph.",
    "Avg LA": "Average launch angle off the bat in degrees. Negative = grounders; 10–25° = dangerous line drives/homers; 45°+ = popups.",
    "Avg Launch Angle": "Average vertical angle off the bat in degrees (negative = grounders, 10–25° = danger zone).",
    "Hard-Hit%": "Share of tracked balls in play hit 95+ mph off the bat. Good: <35% | MLB Avg: ~39% | Danger: 44%+.",
    "Hard-Hit% (95+ mph)": "Share of tracked balls in play hit 95+ mph off the bat. Good: <35% | MLB Avg: ~39% | Danger: 44%+.",
    "Barrel%": "Share of batted balls struck with the ideal speed + angle combo for HRs/doubles. Good: <6% | MLB Avg: ~8% | Danger: 10%+.",
    "BIP xBA": "Expected batting average strictly on tracked balls in play from exit speed + launch angle. Compare to actual BA.",
    "xBA": "Expected hit probability on tracked balls in play from exit speed + launch angle.",
    "GB%": "Share of classified balls in play hit on the ground (Good: 48%+ | MLB Avg: ~44%). Keeps the ball in the yard.",
    "LD%": "Share of classified balls in play hit as line drives (lower is better; MLB Avg ~20%).",
    "FB%": "Share of classified balls in play hit as fly balls or popups.",
    # Expected Damage & Run Value
    "wOBA": "Weighted on-base average of ACTUAL run damage allowed per PA (walks, hits, HRs weighted fairly; MLB Avg ~.312).",
    "xwOBA": "Statcast expected wOBA on ended PAs (K, BB, HBP + BIP exit speed/angle). Strips out luck & defense (MLB Avg ~.312).",
    "Avg xwOBA": "Average Statcast expected wOBA for hitters in this archetype (MLB Avg ~.312).",
    "xwOBAcon": "Expected wOBA strictly on BALLS IN PLAY (contact quality only; Good: <.320 | MLB Avg: ~.365 | Danger: .410+).",
    "Runs Saved / 100": "ACTUAL runs saved per 100 pitches thrown (+ = pitcher saves runs, - = allows runs; MLB Avg 0.0).",
    "Runs Saved/100": "ACTUAL runs saved per 100 pitches thrown (+ = pitcher saves runs, - = allows runs; MLB Avg 0.0).",
    "RV / 100": "ACTUAL runs saved per 100 pitches thrown (+ = pitcher saves runs, - = allows runs; MLB Avg 0.0).",
    "RV/100": "ACTUAL runs saved per 100 pitches thrown (+ = pitcher saves runs, - = allows runs; MLB Avg 0.0).",
    "xRV / 100": "LUCK-ADJUSTED expected runs saved per 100 pitches (+ = pitcher saves runs; swaps BIP luck for exit speed/angle).",
    "xRV/100": "LUCK-ADJUSTED expected runs saved per 100 pitches (+ = pitcher saves runs; swaps BIP luck for exit speed/angle).",
    "Expected Runs Saved (xRV/100)": "LUCK-ADJUSTED expected runs saved per 100 pitches (+ = pitcher saves runs; swaps BIP luck for exit speed/angle).",
    # Tab 3 Optimal Call & Archetypes
    "Actual Usage %": "Historical share of pitches actually thrown in this exact spot.",
    "Gap": "Optimal Mix % minus Actual Usage %. Positive = under-thrown pitch worth throwing more.",
    "Gap (Opt - Act)": "Optimal Mix % minus Actual Usage %. Positive = under-thrown pitch worth throwing more.",
    "Pitcher xRV/100": "Empirical Bayes-shrunk Expected Runs Saved / 100 pitches for this pitcher/staff (+ = saves runs).",
    "Pitcher RV/100": "Empirical Bayes-shrunk Actual Runs Saved / 100 pitches for this pitcher/staff (+ = saves runs).",
    "Pitcher Baseline (xRV/100)": "Empirical Bayes-shrunk Expected Runs Saved / 100 pitches (+ = saves runs, luck-adjusted).",
    "Pitcher Baseline (RV/100)": "Empirical Bayes-shrunk Actual Runs Saved / 100 pitches (+ = saves runs).",
    "Hitter vs Pitch (RV/100)": "Batter's own Run Value/100 against this pitch (+ = batter crushes it; - = batter struggles against it).",
    "vs Fastball": "Batter Run Value / 100 vs. fastballs (+ = crushes fastballs; - = struggles). Opposite sign of pitcher RV/100.",
    "vs Breaking": "Batter Run Value / 100 vs. breaking balls (+ = crushes breakers; - = struggles). Opposite sign of pitcher RV/100.",
    "vs Offspeed": "Batter Run Value / 100 vs. offspeed (+ = crushes offspeed; - = struggles). Opposite sign of pitcher RV/100.",
    "vs FB (RV/100)": "Average batter Run Value / 100 vs. fastballs in this archetype (+ = crushes fastballs).",
    "vs Brk (RV/100)": "Average batter Run Value / 100 vs. breaking balls in this archetype (+ = crushes breakers).",
    "vs Off (RV/100)": "Average batter Run Value / 100 vs. offspeed pitches in this archetype (+ = crushes offspeed).",
    "Hitter Pitches": "Number of Statcast pitches this batter (or archetype) has seen of this pitch type.",
    "Archetype": "Data-driven K-Means hitter cluster based on Chase%, Whiff%, Zone-Whiff%, BB%, Barrel%, and pitch-type RV/100.",
    "Hitters": "Number of qualified MLB hitters assigned to this archetype cluster.",
    "Example MLB Hitters": "Highest-volume MLB hitters who exemplify this archetype profile.",
    # Tab 4 Model
    "Test Sample": "Newest 20% of pitches held out strictly for honest accuracy testing (chronological 80/20 split).",
    "Naive Baseline (#1 Pitch)": "Simple guess-the-most-common-pitch score. A good model beats this baseline cleanly.",
    "Model Top-1 Accuracy": "How often the model's #1 predicted pitch matched the actual pitch thrown.",
    "Model Top-2 Accuracy": "How often the actual pitch was inside the model's top 2 picks.",
    "Log-Loss": "Multi-class probability calibration error on unseen pitches (lower = sharper, more honest probabilities).",
    # Tab 5 Leaderboard
    "Pitcher": "Pitcher name (with a pinned benchmark row at the top when comparison is active).",
    "Team": "MLB pitching club code (ATH normalized from OAK for 2024).",
    "Role": "Primary pitching role by games started/first inning entry: SP (Starter) or RP (Reliever).",
    "Throws": "Pitching handedness: R (Right-Handed Pitcher) or L (Left-Handed Pitcher).",
    "Primary Pitch": "Most frequently thrown pitch and its share of total pitches thrown.",
    # Tab 6 Command Board labels & 6-bucket outcomes
    "Weak BIP": "Balls put in play under 95 mph exit velocity (or untracked BIP) — generally favorable soft contact for the pitcher.",
    "Hard BIP": "Balls put in play struck at 95+ mph exit velocity — loud contact that drives extra-base damage.",
    "Called Strike": "Pitch taken inside the strike zone and ruled a strike by the umpire (free strike with zero contact risk).",
    "Whiff": "Swing-and-miss (includes foul tips and missed bunts) — pure bat-missing outcome.",
    "Foul": "Pitch fouled off (including foul bunts). Early fouls gain strikes; two-strike fouls extend the at-bat.",
    "Ball / HBP": "Non-strike taken pitch (ball, blocked ball, pitchout, or hit-by-pitch).",
    "Count Leverage": "Groups the 12 ball-strike counts by advantage: 0-0, Ahead (0-1, 0-2, 1-2), Even (1-1, 2-2), Behind (1-0..3-1), and 3-2.",
    "MLB Division": "MLB geographical division row grouping (AL West, AL Central, AL East, NL West, NL Central, NL East).",
    "Top Pitch": "Most frequently thrown pitch for that entity or count cell (amber pill badge on the Command Board).",
    # Funnel Matrix label variations
    "Swing %": "Share of all pitches the hitter offered at (Swings ÷ Total Pitches = Whiffs + Fouls + BIP).",
    "Strike %": "Share of all pitches resulting in a strike or ball in play — CS% + Swing% (1 − Ball% = Called Strikes + Whiffs + Fouls + BIP ÷ Total Pitches).",
    "Overall Strike%": "Share of all pitches resulting in a strike or ball in play — CS% + Swing% (1 − Ball% = Called Strikes + Whiffs + Fouls + BIP ÷ Total Pitches). MLB Avg ~64%.",
    "All Pitches Strike%": "Share of all pitches resulting in a strike or ball in play — CS% + Swing% (1 − Ball% = Called Strikes + Whiffs + Fouls + BIP ÷ Total Pitches). MLB Avg ~64%.",
    "Strike% vs. Count Avg": "Percentage-point difference between this pitch's Strike% and the pitcher/staff's own All Pitches Strike% baseline in this exact count (+ = throws more strikes than count norm; − = throws fewer strikes).",
    "All Pitches": "Internal baseline across all pitch types combined in this count (Thrown % = 100%, Overall Strike% = CS% + Swing% = 1 − Ball%).",
    "All Pitches (Baseline)": "Internal baseline across all pitch types combined in this count (Thrown % = 100%, Overall Strike% = CS% + Swing% = 1 − Ball%).",
    "⚾ All Pitches (Baseline)": "Internal baseline across all pitch types combined in this count (Thrown % = 100%, Overall Strike% = CS% + Swing% = 1 − Ball%).",
    "BA (Default)": "Actual Hits ÷ At-Bats. Good: <.220 | MLB Avg: ~.243 | Danger: .275+. Always check In-Play% and BIP on small samples.",
    "Best in Count": "Pitcher with the most pitcher-favorable value for the active metric in that count (excluding low-sample cells when a qualified arm exists).",
    "Called Strike %": "Share of all pitches frozen for a called strike (Called Strikes ÷ Total Pitches).",
    # Tab 7 Team Stats & Matchups
    "ERA": "Earned Run Average — earned runs allowed per 9 innings pitched (27 × ER ÷ Outs). Lower is better (Elite: <3.40 | MLB Avg: ~4.05 | Danger: 4.70+).",
    "WHIP": "Walks + Hits per Inning Pitched — baserunners allowed per inning (3 × (BB + H) ÷ Outs). Lower is better (Elite: <1.15 | MLB Avg: ~1.28).",
    "IP": "Innings Pitched (exact baseball outs converted: .1 = 1 out, .2 = 2 outs). Summed via outs across multi-season windows.",
    "K/9": "Strikeouts per 9 innings pitched (27 × SO ÷ Outs). Higher is better for pitching staffs.",
    "BB/9": "Walks per 9 innings pitched (27 × BB ÷ Outs). Lower is better for pitching staffs.",
    "HR/9": "Home runs allowed per 9 innings pitched (27 × HR ÷ Outs). Lower is better for pitching staffs.",
    "K-BB%": "Strikeout rate minus walk rate (K% − BB%). Strongest single-number traditional indicator of pitching dominance.",
    "SO": "Total strikeouts recorded (pitching) or struck out (hitting).",
    "G": "Games played in the active split or season window.",
    "R": "Total runs scored (hitting) or allowed (pitching). Blank on platoon splits where MLB Stats API omits runs.",
    "R/G": "Runs scored per game (R ÷ G). Core team offensive scoring benchmark.",
    "RA/G": "Runs allowed per game (R ÷ G), including unearned runs.",
    "RBI": "Total runs batted in by the offense.",
    "SB": "Total stolen bases by the offense.",
    "OPS": "On-Base Plus Slugging (OBP + SLG). Higher is better for offenses (Good: .750+ | MLB Avg: ~.712).",
    "ISO": "Isolated Power (SLG − BA) — extra-base power per at-bat (doubles, triples, homers).",
    "Opp BA": "Opposing Batting Average allowed by the pitching staff (H ÷ AB). Lower is better.",
    "Opp OBP": "Opposing On-Base Percentage allowed (hits + walks + HBP). Lower is better.",
    "Opp SLG": "Opposing Slugging Percentage allowed (total bases ÷ AB). Lower is better.",
    "Opp OPS": "Opposing On-Base Plus Slugging allowed (Opp OBP + Opp SLG). Lower is better.",
    "Opp ISO": "Opposing Isolated Power allowed (Opp SLG − Opp BA). Lower is better.",
    "xERA": "Statcast Expected ERA — 1:1 translation of team xwOBA allowed onto the ERA scale. Strips out sequencing luck & defense.",
    "ERA - xERA": "Actual ERA minus Expected ERA. Positive (+) = Unlucky / Defense Tax (stronger underlying contact than ERA shows); Negative (−) = Overperforming / Lucky.",
    "ERA-xERA": "Actual ERA minus Expected ERA. Positive (+) = Unlucky / Defense Tax (stronger underlying contact than ERA shows); Negative (−) = Overperforming / Lucky.",
    "xSLG": "Statcast Expected Slugging Percentage based on exit velocity, launch angle, and strikeouts.",
    "wOBA - xwOBA": "Actual wOBA minus Expected wOBA. For hitting, negative (−) = Unlucky / BABIP Tax; positive (+) = Overperforming / Lucky.",
    "wOBA-xwOBA": "Actual wOBA minus Expected wOBA. For hitting, negative (−) = Unlucky / BABIP Tax; positive (+) = Overperforming / Lucky.",
    "Sweet-Spot%": "Share of tracked batted balls launched at the ideal 8°–32° angle for line drives and deep flies.",
    "xwOBA Allowed": "Statcast Expected wOBA allowed on ended plate appearances. Lower is better for pitching staffs.",
    "Rank": "MLB rank from 1st (best) to 30th (worst) in the active split and directionality.",
    "MLB Rank": "MLB rank from 1st (best) to 30th (worst) across all 30 clubs.",
    "Style Badge": "Dugout identity archetype clustered from standardized Statcast process metrics (e.g., Strike-Zone Dominators, Patient Power).",
    "Style Twins": "Two MLB clubs with the closest standardized Statcast process profile (smallest Euclidean distance, excluding self).",
    "Pitcher Usage%": "Share of the pitching staff's total arsenal thrown as this pitch type.",
    "Pitcher Whiff%": "Swings-and-misses per swing generated by the pitching staff with this pitch type.",
    "Hitter RV/100": "Hitting team's Run Value per 100 pitches against this pitch type (+ = lineup crushes it; − = lineup struggles).",
    "Hitter Whiff%": "Swings-and-misses per swing by the hitting team against this pitch type.",
    "Hitter wOBA": "Actual wOBA produced by the hitting team against this pitch type.",
    "Call / Verdict": "Game-plan tag for the pitch-type clash: Best Attack, Pitcher Edge, Neutral, Danger Pitch, or Small Sample (*).",
    "Matchup Edge": "Net pitch-type edge from the pitching staff's view (+ = Attack Pitch / Pitcher Edge; − = Danger Pitch / Hitter Edge).",
})

# Backward-compatible alias for existing imports
TOOLTIPS: dict[str, str] = STAT_HELP

_STAT_HELP_NORM: dict[str, str] = {
    " ".join(k.lower().split()): v for k, v in STAT_HELP.items()
}


def col_tip(col_name: str) -> str | None:
    """Resolve a plain-English hover tooltip for any metric, table header, pitch column, or benchmark/diff column."""
    if not col_name:
        return None
    name = str(col_name).strip()
    if name in STAT_HELP:
        return STAT_HELP[name]

    norm = " ".join(name.lower().split())
    if norm in _STAT_HELP_NORM:
        return _STAT_HELP_NORM[norm]

    # Canonical pitch columns (used in Tab 2 Count x Pitch Funnel Matrix)
    from src.constants import CANONICAL_PITCH_COLS

    if name in CANONICAL_PITCH_COLS:
        return f"Selected funnel metric value for {name} in each count (or difference vs. benchmark when Diff is active)."

    # Dynamic benchmark diff columns (e.g. "xRV/100 vs. MLB Avg", "BA vs. LAD Staff", "xRV/100 Edge vs. MLB Avg")
    low = norm
    if "vs." in low or "edge vs." in low:
        if "count avg" in low:
            return STAT_HELP["Strike% vs. Count Avg"]
        prefix = low.split("edge vs.")[0].split("vs.")[0].strip()
        diff_rules = (
            ("bip xba", "BIP xBA difference vs. benchmark (negative = weaker expected contact allowed, better for pitcher)."),
            ("xba", "Expected BA difference vs. benchmark (negative = lower expected hits allowed)."),
            ("xwobacon", "xwOBAcon difference vs. benchmark (negative = softer contact damage allowed)."),
            ("xwoba", "xwOBA difference vs. benchmark (negative = lower expected damage allowed)."),
            ("woba", "wOBA difference vs. benchmark (negative = lower actual run damage allowed)."),
            ("xrv", f"Difference in Expected Runs Saved/100 vs. benchmark (+ = pitcher better). {STAT_HELP['xRV/100']}"),
            ("runs saved", f"Difference in Actual Runs Saved/100 vs. benchmark (+ = pitcher better). {STAT_HELP['RV/100']}"),
            ("rv", f"Difference in Actual Runs Saved/100 vs. benchmark (+ = pitcher better). {STAT_HELP['RV/100']}"),
            ("whiff% (all)", "Difference in Whiff% of all pitches vs. benchmark in percentage points (+ = more misses)."),
            ("whiff", "Whiff% difference vs. benchmark in percentage points (+ = misses more bats)."),
            ("called strike", "Called Strike% difference vs. benchmark in percentage points (+ = more called strikes)."),
            ("csw", "CSW% difference vs. benchmark in percentage points (+ = better command + stuff)."),
            ("cs%", "Called Strike% difference vs. benchmark in percentage points (+ = more called strikes)."),
            ("strike", "Strike% difference vs. benchmark in percentage points (+ = more non-ball pitches)."),
            ("swing", "Swing% difference vs. benchmark in percentage points."),
            ("foul", "Foul% difference vs. benchmark in percentage points."),
            ("ball", "Ball% difference vs. benchmark in percentage points (negative = fewer balls/HBPs)."),
            ("in-play", "In-Play% difference vs. benchmark in percentage points."),
            ("usage", "Usage difference vs. benchmark in percentage points (+ = thrown more often than benchmark)."),
            ("thrown", "Usage difference vs. benchmark in percentage points (+ = thrown more often than benchmark)."),
            ("barrel", "Barrel% difference vs. benchmark in percentage points (negative = fewer barrels allowed)."),
            ("hard", "Hard-Hit% difference vs. benchmark in percentage points (negative = fewer 95+ mph hits allowed)."),
            ("hh", "Hard-Hit% difference vs. benchmark in percentage points (negative = fewer 95+ mph hits allowed)."),
            ("ev", "Exit Velocity difference vs. benchmark in mph (negative = softer contact allowed, better for pitcher)."),
            ("gb", "Ground-Ball% difference vs. benchmark in percentage points (+ = more grounders)."),
            ("obp", "OBP difference vs. benchmark (negative = fewer runners reaching base)."),
            ("slg", "SLG difference vs. benchmark (negative = less extra-base damage allowed)."),
            ("ba", "Batting Average difference vs. benchmark (negative = lower BA allowed, better for pitcher)."),
        )
        for tok, msg in diff_rules:
            if tok in prefix:
                return msg
        return "Difference vs. comparison benchmark for this metric."

    # Dynamic benchmark value headers (e.g. "LAD Staff xRV/100", "MLB Avg In-Play%")
    bench_rules = (
        ("overall strike%", STAT_HELP["Overall Strike%"]),
        ("whiff% (all)", STAT_HELP["Whiff% (All)"]),
        ("whiff/swing%", STAT_HELP["Whiff/Swing%"]),
        ("whiff%", STAT_HELP["Whiff%"]),
        ("called strike%", STAT_HELP["Called Strike%"]),
        ("xwobacon", STAT_HELP["xwOBAcon"]),
        ("xwoba", STAT_HELP["xwOBA"]),
        ("woba", STAT_HELP["wOBA"]),
        ("xrv / 100", STAT_HELP["xRV / 100"]),
        ("xrv/100", STAT_HELP["xRV/100"]),
        ("runs saved / 100", STAT_HELP["Runs Saved / 100"]),
        ("rv / 100", STAT_HELP["RV / 100"]),
        ("rv/100", STAT_HELP["RV/100"]),
        ("in-play%", STAT_HELP["In-Play%"]),
        ("thrown %", STAT_HELP["Thrown %"]),
        ("csw%", STAT_HELP["CSW%"]),
        ("bip xba", STAT_HELP["BIP xBA"]),
        ("xba", STAT_HELP["xBA"]),
        ("strike%", STAT_HELP["Strike%"]),
        ("swing%", STAT_HELP["Swing%"]),
        ("ball%", STAT_HELP["Ball%"]),
        ("foul%", STAT_HELP["Foul%"]),
        ("hard-hit%", STAT_HELP["Hard-Hit%"]),
        ("barrel%", STAT_HELP["Barrel%"]),
        ("avg ev", STAT_HELP["Avg EV"]),
        ("gb%", STAT_HELP["GB%"]),
    )
    for key, tip in bench_rules:
        if key in low:
            return f"Benchmark / split reference — {tip}"

    return None


def build_column_config(
    columns: Iterable[str],
    overrides: dict | None = None,
) -> dict:
    """Build Streamlit column_config mapping EVERY column name to a hover tooltip without clobbering overrides."""
    cfg: dict = {}
    for col in columns:
        col_str = str(col)
        tip = col_tip(col_str)
        if overrides and col_str in overrides:
            ov = overrides[col_str]
            if isinstance(ov, dict):
                ov_copy = dict(ov)
                if not ov_copy.get("help") and tip:
                    ov_copy["help"] = tip
                cfg[col_str] = ov_copy
            else:
                cfg[col_str] = ov
            continue
        if tip:
            cfg[col_str] = st.column_config.Column(col_str, help=tip)
    if overrides:
        for k, v in overrides.items():
            if k not in cfg:
                cfg[k] = v
    return cfg


# Backward-compatible alias for existing callers
build_dataframe_column_config = build_column_config


def render_stat_key_popover(columns: Iterable[str], label: str = "📖 Stat Key") -> None:
    """Render a compact 1-click popover explaining every stat shown in the adjacent table (iPad/mobile backup)."""
    with st.popover(label):
        st.caption("Plain-English definitions for the columns in this table:")
        lines = []
        for col in columns:
            col_str = str(col)
            tip = col_tip(col_str)
            if tip:
                lines.append(f"- **{col_str}** — {tip}")
        if lines:
            st.markdown("\n".join(lines))
        else:
            st.write("No stat definitions registered for these columns.")
        st.caption("For full pitching scales & examples, open **📖 Dugout Stat Translator** in the left sidebar.")


def render_glossary_content(key_prefix: str = "dlg") -> None:
    """Render searchable, pitching-coach-friendly Dugout Stat Translator content."""
    st.caption(
        "Plain-English dugout guide written for pitching coaches — zero spreadsheets required. "
        "Every column header and metric card in the app also has a quick hover tooltip."
    )

    f1, f2 = st.columns([1.4, 1.2])
    query = f1.text_input(
        "Search any stat or concept:",
        placeholder="e.g., xRV, bloop, barrel, chase, TTO, BA...",
        key=f"{key_prefix}_glossary_search",
    ).strip().lower()
    cat_filter = f2.selectbox(
        "Filter by category:",
        ["All Categories"] + GLOSSARY_CATEGORIES,
        key=f"{key_prefix}_glossary_cat",
    )

    if cat_filter in ("All Categories", "The All-Pitch Verdict") and (
        not query or any(tok in query for tok in ("trap", "500", "90", "bloop", "ba", "take", "xrv", "in-play"))
    ):
        st.warning(TAKE_TRAP_CALLOUT_MD)

    shown_any = False
    for cat in GLOSSARY_CATEGORIES:
        if cat_filter != "All Categories" and cat != cat_filter:
            continue
        entries = [
            e for e in GLOSSARY_ENTRIES
            if e["category"] == cat and (
                not query
                or query in e["label"].lower()
                or query in e["key"].lower()
                or query in e["dugout_read"].lower()
                or query in e["tooltip"].lower()
                or any(query in a.lower() for a in e["aliases"])
            )
        ]
        if not entries:
            continue
        shown_any = True
        st.markdown(f"#### {cat}")
        for e in entries:
            st.markdown(
                f"**{e['label']}**  \n"
                f"{e['dugout_read']}  \n"
                f"*Pitching Scale:* `{e['scale']}`"
            )
        st.divider()

    if not shown_any:
        st.info("No glossary entries matched that search. Try clearing the search box or switching categories.")

    st.caption(
        "Optional math footnote: `xwOBA` uses Statcast expected wOBA on balls in play and actual `woba_value` on K/BB/HBP. "
        "`xRV/100` starts from `-delta_run_exp` and swaps each tracked ball in play's wOBA luck gap divided by `1.22` "
        "(MLB's wOBA-to-runs scale), averaged across every pitch × 100."
    )


@st.dialog("📖 Dugout Stat Translator", width="large")
def open_dugout_translator_dialog() -> None:
    """Open the searchable Dugout Stat Translator modal without losing active tab filters."""
    render_glossary_content(key_prefix="modal")
