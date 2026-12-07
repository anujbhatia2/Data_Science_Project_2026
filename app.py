"""Blue Jays 2025 Postseason Pitching Dashboard (MATH6650 final project).

Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st

from prep import (COUNT_ORDER, FAMILIES, GROUP_LABELS, JAYS_OPPONENTS,
                  prepare)

DATA_FILE = "Data_MLB_2025_StatcastPostseason_PitchByPitch_20251102a.csv"

# ---------------------------------------------------------------- styling
FAM_COLORS = {"fastball": "#f47230", "breaking": "#00b894", "offspeed": "#6a4ce2"}
GROUP_COLORS = {"blue_jays": "#134A8E", "same_lineups": "#8f8f8f",
                "other": "#c9c9c9"}
GROUPS = list(GROUP_LABELS)
TEXT = "#191919"
MUTED = "#666666"
GRID = "#ececec"

st.set_page_config(page_title="Blue Jays 2025 Postseason Pitching",
                   page_icon="⚾", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  .takeaway {background:#eef3fa; border-left:4px solid #134A8E;
             padding:0.75rem 1rem; border-radius:4px; margin:0.25rem 0 1rem;
             color:#191919;}
  .caption {color:#666; font-size:0.85rem;}
  div[data-testid="stMetricValue"] {font-size: 2rem;}
</style>""", unsafe_allow_html=True)


def takeaway(text: str):
    st.markdown(f'<div class="takeaway">{text}</div>', unsafe_allow_html=True)


def base_layout(fig, height=420, yfmt=".0%", ytitle=None, xtitle=None,
                legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=TEXT, size=13),
        legend=dict(orientation="h", y=1.08, x=0, title=None) if legend else None,
        showlegend=legend, bargap=0.25, bargroupgap=0.06,
        hoverlabel=dict(bgcolor="white", font_color=TEXT),
    )
    fig.update_yaxes(tickformat=yfmt, gridcolor=GRID, zeroline=False,
                     title=ytitle)
    fig.update_xaxes(showgrid=False, title=xtitle)
    return fig


# ---------------------------------------------------------------- data
@st.cache_data
def load() -> pd.DataFrame:
    return prepare(pd.read_csv(DATA_FILE))


def team_avg_mix(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pitch-family shares, computed per team then averaged within group
    (equal weight per staff, as in the notebook)."""
    team = (pd.crosstab([d[c] for c in ["group", "pitching_team"] + by],
                        d["family"], normalize="index")
              .reindex(columns=FAMILIES, fill_value=0))
    return team.groupby(level=["group"] + by).mean()


@st.cache_resource
def fit_model(d: pd.DataFrame):
    m = d[d["group"].isin(["blue_jays", "same_lineups"])]
    model = smf.logit("is_fastball ~ C(group) * C(count_category)",
                      data=m).fit(disp=0)
    wald = model.wald_test_terms(scalar=True).summary_frame()
    grid = pd.DataFrame([{"group": g, "count_category": c}
                         for g in ["blue_jays", "same_lineups"]
                         for c in COUNT_ORDER])
    grid["p"] = model.predict(grid)
    return model, wald, grid, len(m)


df_all = load()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Filters")
    rounds = [r for r in ["Wild Card", "Division Series", "LCS", "World Series"]
              if r in df_all["series"].unique()]
    sel_rounds = st.multiselect("Postseason round", rounds, default=rounds,
                                help="The Blue Jays had a Wild Card bye, so "
                                     "they have no Wild Card pitches.")
    st.markdown("---")
    st.markdown("**Comparison groups**")
    st.markdown(
        f"- **Blue Jays** – every pitch thrown by Toronto\n"
        f"- **{GROUP_LABELS['same_lineups']}** – other teams pitching to the "
        f"same three lineups Toronto faced ({', '.join(JAYS_OPPONENTS)})\n"
        f"- **{GROUP_LABELS['other']}** – all remaining postseason pitches")
    st.markdown("---")
    st.markdown("**Pitch families**")
    st.markdown("- **Fastball**: four-seam, sinker, cutter\n"
                "- **Breaking**: slider, sweeper, curveball, knuckle-curve, "
                "slurve\n- **Offspeed**: changeup, splitter")

if not sel_rounds:
    st.warning("Select at least one postseason round.")
    st.stop()
df = df_all[df_all["series"].isin(sel_rounds)]
jays = df[df["group"] == "blue_jays"]

# ---------------------------------------------------------------- header
st.title("How the Blue Jays pitched in the 2025 postseason")
st.markdown(
    "Toronto's staff threw **far fewer fastballs** than other postseason teams, "
    "especially when ahead in the count, and leaned on breaking and offspeed "
    "pitches instead. This dashboard shows where that approach differed, where "
    "it made the staff predictable, and whether it worked.")

mix_g = team_avg_mix(df, []).reindex(GROUPS)
mix_gc = team_avg_mix(df, ["count_category"])


def share(g, fam, count=None):
    try:
        return (mix_gc.loc[(g, count), fam] if count else mix_g.loc[g, fam])
    except KeyError:
        return np.nan


def whiff(d):
    s = d["is_swing"].sum()
    return d["is_whiff"].sum() / s if s else np.nan


others = df[df["group"] != "blue_jays"]
c1, c2, c3, c4 = st.columns(4)
jf, of = share("blue_jays", "fastball"), mix_g.loc[["same_lineups", "other"], "fastball"].mean()
c1.metric("Blue Jays fastball share", f"{jf:.0%}",
          f"{(jf - of) * 100:+.0f} pts vs. other staffs", delta_color="off", delta_arrow="off")
ja = share("blue_jays", "fastball", "Pitcher ahead")
oa = np.nanmean([share(g, "fastball", "Pitcher ahead") for g in ["same_lineups", "other"]])
c2.metric("Fastballs when ahead", f"{ja:.0%}",
          f"{(ja - oa) * 100:+.0f} pts vs. other staffs", delta_color="off", delta_arrow="off")
jw = whiff(jays[jays["family"] == "offspeed"])
ow = whiff(others[others["family"] == "offspeed"])
c3.metric("Offspeed whiff rate", f"{jw:.0%}",
          f"{(jw - ow) * 100:+.0f} pts vs. other staffs", delta_color="off", delta_arrow="off")
c4.metric("Blue Jays pitches analysed", f"{len(jays):,}",
          f"{jays['game_pk'].nunique()} games", delta_color="off", delta_arrow="off")
st.markdown('<p class="caption">"Other staffs" = the average of the two '
            'comparison groups. Whiff rate = swinging strikes ÷ swings.</p>',
            unsafe_allow_html=True)

tabs = st.tabs(["1 · Pitch mix", "2 · By count", "3 · Matchups & sequencing",
                "4 · Did it work?", "5 · Pitcher explorer", "About the data"])

# ================================================================ 1. MIX
with tabs[0]:
    st.subheader("Toronto threw fewer fastballs than almost every postseason staff")
    team = (pd.crosstab(df["pitching_team"], df["family"], normalize="index")
              .reindex(columns=FAMILIES, fill_value=0))
    n_team = df["pitching_team"].value_counts()
    team = team.sort_values("fastball", ascending=True)  # TOR ends up on top
    labels = [f"<b>{t}</b>" if t == "TOR" else t for t in team.index]
    fig = go.Figure()
    for fam in FAMILIES:
        fig.add_bar(
            y=labels, x=team[fam], orientation="h", name=fam.title(),
            marker=dict(color=FAM_COLORS[fam], line=dict(color="white", width=2)),
            text=[f"{v:.0%}" if v >= 0.08 else "" for v in team[fam]],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white"),
            customdata=np.c_[team.index, n_team.reindex(team.index)],
            hovertemplate="%{customdata[0]} · " + fam +
                          ": %{x:.1%}<br>%{customdata[1]:,} pitches<extra></extra>")
    fig.update_layout(barmode="stack")
    base_layout(fig, height=520, yfmt=None)
    fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=True,
                     gridcolor=GRID, title="Share of pitches thrown")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", autorange="reversed")
    fig.update_layout(legend_traceorder="normal")
    st.plotly_chart(fig, use_container_width=True)
    rank = team["fastball"].rank().get("TOR")
    takeaway(f"Toronto's fastball share ({team.loc['TOR', 'fastball']:.0%}) "
             f"ranks <b>#{int(rank)} lowest of {len(team)}</b> postseason "
             f"staffs in the selected rounds. The difference went mostly to "
             f"offspeed pitches (changeups and splitters), which Toronto threw "
             f"about {team.loc['TOR', 'offspeed']:.0%} of the time.")

    st.markdown("##### Against the same lineups")
    st.caption("Compares Toronto with every other staff that faced the same "
               "opponent, so lineup differences don't explain the gap.")
    opp = st.radio("Opponent lineup", JAYS_OPPONENTS, horizontal=True,
                   format_func={"NYY": "Yankees (ALDS)", "SEA": "Mariners (ALCS)",
                                "LAD": "Dodgers (World Series)"}.get)
    sub = df[df["batting_team"] == opp]
    m = (pd.crosstab(sub["pitching_team"], sub["family"], normalize="index")
           .reindex(columns=FAMILIES, fill_value=0))
    nsub = sub["pitching_team"].value_counts()
    order = ["TOR"] + sorted(t for t in m.index if t != "TOR")
    m = m.reindex([t for t in order if t in m.index])
    if "TOR" not in m.index:
        st.info("Toronto did not face this lineup in the selected rounds.")
    else:
        fig = go.Figure()
        for t in m.index:
            fig.add_bar(
                x=[f.title() for f in FAMILIES], y=m.loc[t], name=f"{t} (n={nsub[t]:,})",
                marker_color="#134A8E" if t == "TOR" else None,
                text=[f"{v:.0%}" for v in m.loc[t]], textposition="outside",
                hovertemplate=f"{t}: " + "%{x} %{y:.1%}<extra></extra>")
        others_n = len(m) - 1
        grays = ["#8f8f8f", "#b0b0b0", "#c9c9c9", "#dcdcdc"][:others_n]
        for tr, c in zip(fig.data[1:], grays):
            tr.marker.color = c
        fig.update_layout(barmode="group")
        base_layout(fig, height=380, ytitle="Share of pitches")
        fig.update_yaxes(range=[0, 0.85])
        st.plotly_chart(fig, use_container_width=True)

# ================================================================ 2. COUNT
with tabs[1]:
    st.subheader("When ahead in the count, Toronto went to breaking and offspeed pitches")
    fam = st.radio("Pitch family", FAMILIES, horizontal=True,
                   format_func=str.title, key="count_fam")
    fig = go.Figure()
    n_gc = pd.crosstab(df["group"], df["count_category"])
    for g in GROUPS:
        vals = [mix_gc[fam].get((g, c), np.nan) for c in COUNT_ORDER]
        fig.add_bar(
            x=COUNT_ORDER, y=vals, name=GROUP_LABELS[g],
            marker_color=GROUP_COLORS[g],
            text=[f"{v:.0%}" for v in vals], textposition="outside",
            customdata=[n_gc.loc[g].get(c, 0) if g in n_gc.index else 0
                        for c in COUNT_ORDER],
            hovertemplate=GROUP_LABELS[g] + "<br>%{x}: %{y:.1%}"
                          "<br>%{customdata:,} pitches<extra></extra>")
    fig.update_layout(barmode="group")
    base_layout(fig, height=400, ytitle=f"{fam.title()} share (team average)")
    fig.update_yaxes(range=[0, 0.8])
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Pitcher ahead = 0-1, 0-2, 1-2 · Batter ahead = 1-0, 2-0, 3-0, "
               "2-1, 3-1 · Even = 0-0, 1-1, 2-2 · Full = 3-2. Shares are "
               "averaged across staffs so large staffs don't dominate.")

    st.markdown("##### Is the difference real? Logistic regression")
    model, wald, grid, nobs = fit_model(df)
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for g, dash in [("blue_jays", "solid"), ("same_lineups", "dash")]:
            s = grid[grid["group"] == g]
            fig.add_scatter(
                x=s["count_category"], y=s["p"], mode="lines+markers+text",
                name=GROUP_LABELS[g], line=dict(color=GROUP_COLORS[g], width=2,
                                                dash=dash),
                marker=dict(size=9, line=dict(color="white", width=2)),
                text=[f"{v:.0%}" for v in s["p"]],
                textposition="bottom center" if g == "blue_jays" else "top center",
                hovertemplate=GROUP_LABELS[g] +
                              "<br>%{x}: %{y:.1%} chance of a fastball<extra></extra>")
        base_layout(fig, height=360, ytitle="Predicted probability of a fastball")
        fig.update_yaxes(range=[0, 0.85])
        st.plotly_chart(fig, use_container_width=True)
    with right:
        p_team = wald.loc["C(group)", "P>chi2"]
        p_count = wald.loc["C(count_category)", "P>chi2"]
        p_int = wald.loc["C(group):C(count_category)", "P>chi2"]
        fmt = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
        st.markdown(f"""
| Effect | p-value | Meaning |
|---|---|---|
| Team | {fmt(p_team)} | Toronto throws fewer fastballs |
| Count | {fmt(p_count)} | Everyone adjusts to the count |
| Team × count | {fmt(p_int)} | {"Toronto adjusts differently" if p_int < 0.05 else "No evidence Toronto adjusts differently"} |
""")
        st.caption(f"Model: fastball (yes/no) ~ team × count category, "
                   f"{nobs:,} pitches; Toronto vs. other staffs facing the same "
                   f"lineups. Wald tests.")
    takeaway("Toronto threw <b>fewer fastballs in every count</b>, and the team "
             "effect is statistically significant. The count × team interaction "
             "is not, so the evidence supports a <b>staff-wide philosophy</b> "
             "rather than a count-specific strategy. The gap just looks largest "
             "when ahead, where everyone throws the most non-fastballs.")

# ================================================================ 3. SEQUENCE
with tabs[2]:
    st.subheader("Where Toronto was predictable: same-handed matchups and repeat breaking balls")
    a, b = st.columns(2)
    hand = a.radio("Pitcher–batter handedness", ["All", "Same hand", "Opposite hand"],
                   horizontal=True,
                   help="Same hand = righty vs. righty or lefty vs. lefty.")
    prev = b.radio("Previous pitch in the at-bat", ["any", "none", "fastball",
                                                     "breaking", "offspeed"],
                   horizontal=True,
                   format_func={"any": "Any", "none": "First pitch",
                                "fastball": "Fastball", "breaking": "Breaking",
                                "offspeed": "Offspeed"}.get)
    sub = df
    if hand != "All":
        sub = sub[sub["hand_matchup"] == hand]
    if prev != "any":
        sub = sub[sub["prev_family"] == prev]
    m = (pd.crosstab(sub["group"], sub["family"], normalize="index")
           .reindex(index=GROUPS, columns=FAMILIES, fill_value=0))
    nn = sub["group"].value_counts()
    fig = go.Figure()
    for g in GROUPS:
        fig.add_bar(
            x=[f.title() for f in FAMILIES], y=m.loc[g],
            name=f"{GROUP_LABELS[g]} (n={nn.get(g, 0):,})",
            marker_color=GROUP_COLORS[g],
            text=[f"{v:.0%}" for v in m.loc[g]], textposition="outside",
            hovertemplate=GROUP_LABELS[g] + "<br>Next pitch %{x}: %{y:.1%}<extra></extra>")
    fig.update_layout(barmode="group")
    base_layout(fig, height=400, ytitle="Share of next pitch",
                xtitle="Pitch thrown")
    fig.update_yaxes(range=[0, 0.85])
    st.plotly_chart(fig, use_container_width=True)
    if nn.get("blue_jays", 0) < 100:
        st.warning(f"Only {nn.get('blue_jays', 0)} Blue Jays pitches match these "
                   "filters, so treat the percentages with caution.")

    # fixed headline numbers (computed on the filtered rounds)
    def pct(g, h, p, fam):
        s = df[(df["group"] == g) & (df["prev_family"] == p)]
        if h:
            s = s[s["hand_matchup"] == h]
        return (s["family"] == fam).mean() if len(s) else np.nan

    takeaway(
        f"Against <b>same-handed hitters</b>, Toronto threw a breaking ball "
        f"{(jays[jays['hand_matchup'] == 'Same hand']['family'] == 'breaking').mean():.0%} "
        f"of the time. After a breaking ball to a same-handed hitter, the next "
        f"pitch was <b>another breaking ball {pct('blue_jays', 'Same hand', 'breaking', 'breaking'):.0%}</b> "
        f"of the time, vs. {pct('same_lineups', 'Same hand', 'breaking', 'breaking'):.0%} "
        f"for other staffs facing the same lineups. Against opposite-handed "
        f"hitters, offspeed pitches took that role. These are the patterns an "
        f"opposing advance scout could exploit.")

# ================================================================ 4. RESULTS
with tabs[3]:
    st.subheader("Did it work? Offspeed pitches paid off; breaking balls were mixed")
    res = (df.groupby(["group", "family"])
             .agg(pitches=("runs_saved", "size"), swings=("is_swing", "sum"),
                  whiffs=("is_whiff", "sum"), rs=("runs_saved", "mean"))
             .reindex(pd.MultiIndex.from_product([GROUPS, FAMILIES])))
    res["whiff_rate"] = res["whiffs"] / res["swings"]
    res["rs100"] = res["rs"] * 100
    left, right = st.columns(2)
    with left:
        st.markdown("**Whiff rate** (swinging strikes ÷ swings)")
        fig = go.Figure()
        for g in GROUPS:
            r = res.loc[g]
            fig.add_bar(x=[f.title() for f in FAMILIES], y=r["whiff_rate"],
                        name=GROUP_LABELS[g], marker_color=GROUP_COLORS[g],
                        text=[f"{v:.0%}" for v in r["whiff_rate"]],
                        textposition="outside", customdata=r["swings"],
                        hovertemplate=GROUP_LABELS[g] + "<br>%{x}: %{y:.1%} whiff"
                                      "<br>%{customdata:,} swings<extra></extra>")
        fig.update_layout(barmode="group")
        base_layout(fig, height=380, xtitle="Pitch family")
        fig.update_yaxes(range=[0, 0.55])
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("**Runs saved per 100 pitches** (higher is better for the pitcher)")
        fig = go.Figure()
        for g in GROUPS:
            r = res.loc[g]
            fig.add_bar(x=[f.title() for f in FAMILIES], y=r["rs100"],
                        name=GROUP_LABELS[g], marker_color=GROUP_COLORS[g],
                        text=[f"{v:+.1f}" for v in r["rs100"]],
                        textposition="outside", customdata=r["pitches"],
                        hovertemplate=GROUP_LABELS[g] + "<br>%{x}: %{y:+.2f} runs / 100"
                                      "<br>%{customdata:,} pitches<extra></extra>")
        fig.update_layout(barmode="group")
        base_layout(fig, height=380, yfmt="+.1f", xtitle="Pitch family")
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        st.plotly_chart(fig, use_container_width=True)
    jr = res.loc["blue_jays"]
    takeaway(
        f"Toronto's <b>offspeed</b> pitches got whiffs on {jr.loc['offspeed', 'whiff_rate']:.0%} "
        f"of swings, the best of any group, and saved "
        f"{jr.loc['offspeed', 'rs100']:+.1f} runs per 100 pitches. Their "
        f"<b>breaking balls</b> missed bats ({jr.loc['breaking', 'whiff_rate']:.0%}) "
        f"but still {'cost' if jr.loc['breaking', 'rs100'] < 0 else 'saved'} "
        f"{abs(jr.loc['breaking', 'rs100']):.1f} runs per 100 pitches, which "
        f"fits the predictability shown in tab 3. <b>Recommendation:</b> keep "
        f"the offspeed-heavy approach, but vary what follows a breaking ball "
        f"against same-handed hitters.")
    st.caption("Runs saved = −1 × Statcast delta_run_exp (change in the batting "
               "team's run expectancy on each pitch). Postseason samples are "
               "small: a few hundred pitches per cell, so differences of 1 run "
               "per 100 pitches are within normal noise.")

# ================================================================ 5. PITCHERS
with tabs[4]:
    st.subheader("Pitcher explorer")
    order = jays["pitcher_name"].value_counts()
    if order.empty:
        st.info("No Blue Jays pitches in the selected rounds.")
    else:
        who = st.selectbox("Blue Jays pitcher", order.index,
                           format_func=lambda p: f"{p} ({order[p]:,} pitches)")
        p = jays[jays["pitcher_name"] == who]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Pitches", f"{len(p):,}", f"{p['game_pk'].nunique()} games",
                  delta_color="off", delta_arrow="off")
        k2.metric("Fastball share", f"{(p['family'] == 'fastball').mean():.0%}",
                  f"staff {(jays['family'] == 'fastball').mean():.0%}",
                  delta_color="off", delta_arrow="off")
        k3.metric("Whiff rate", f"{whiff(p):.0%}" if p['is_swing'].sum() else "–",
                  f"staff {whiff(jays):.0%}", delta_color="off", delta_arrow="off")
        k4.metric("Runs saved / 100 pitches", f"{p['runs_saved'].mean() * 100:+.1f}",
                  f"staff {jays['runs_saved'].mean() * 100:+.1f}", delta_color="off", delta_arrow="off")

        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Pitch mix by count**")
            m = (pd.crosstab(p["count_category"], p["family"], normalize="index")
                   .reindex(index=COUNT_ORDER, columns=FAMILIES, fill_value=0))
            nc = p["count_category"].value_counts().reindex(COUNT_ORDER, fill_value=0)
            fig = go.Figure()
            for fam in FAMILIES:
                fig.add_bar(
                    y=[f"{c} (n={nc[c]})" for c in COUNT_ORDER], x=m[fam],
                    orientation="h", name=fam.title(),
                    marker=dict(color=FAM_COLORS[fam], line=dict(color="white", width=2)),
                    text=[f"{v:.0%}" if v >= 0.08 else "" for v in m[fam]],
                    textposition="inside", textfont=dict(color="white"),
                    hovertemplate="%{y}<br>" + fam + ": %{x:.1%}<extra></extra>")
            fig.update_layout(barmode="stack")
            base_layout(fig, height=320, yfmt=None)
            fig.update_xaxes(tickformat=".0%", range=[0, 1])
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(legend_traceorder="normal")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("**By pitch type**")
            t = (p.groupby("pitch_name")
                   .agg(Pitches=("pitch_name", "size"),
                        Velo=("release_speed", "mean"),
                        Swings=("is_swing", "sum"), Whiffs=("is_whiff", "sum"),
                        RS=("runs_saved", "mean"))
                   .sort_values("Pitches", ascending=False))
            t["Usage"] = 100 * t["Pitches"] / t["Pitches"].sum()
            t["Whiff"] = 100 * t["Whiffs"] / t["Swings"].replace(0, np.nan)
            t["RS100"] = t["RS"] * 100
            t.index.name = "Pitch"
            st.dataframe(
                t[["Pitches", "Usage", "Velo", "Whiff", "RS100"]],
                column_config={
                    "Usage": st.column_config.NumberColumn("Usage", format="%.0f%%"),
                    "Velo": st.column_config.NumberColumn("mph", format="%.1f"),
                    "Whiff": st.column_config.NumberColumn("Whiff", format="%.0f%%"),
                    "RS100": st.column_config.NumberColumn(
                        "RS/100", format="%+.1f",
                        help="Runs saved per 100 pitches"),
                }, use_container_width=True)
        if len(p) < 150:
            st.caption(f"{who} threw only {len(p)} pitches in the selected rounds, "
                       "so these numbers are noisy.")

# ================================================================ ABOUT
with tabs[5]:
    st.subheader("About the data and methods")
    st.markdown(f"""
**Source.** MLB 2025 postseason pitch-by-pitch Statcast data, via Kaggle:
[janus137/mlb-postseason-2025-pitch-by-pitch-data](https://www.kaggle.com/datasets/janus137/mlb-postseason-2025-pitch-by-pitch-data)
({len(df_all):,} pitches, {df_all['game_pk'].nunique()} games,
{df_all['game_date'].min()} to {df_all['game_date'].max()}).

**Feature engineering.**
- Pitch types grouped into three families (fastball / breaking / offspeed). Cutters count as fastballs.
- Pitching and batting team derived from home/away team and inning half.
- Previous pitch family within the same plate appearance, used for sequencing.
- Count category: pitcher ahead, even, batter ahead, full (3-2).
- Handedness matchup: same hand vs. opposite hand.

**Comparison groups.** Toronto's staff is compared with (a) other staffs pitching to the
lineups Toronto faced (NYY, SEA, LAD), which controls for opponent, and (b) the rest of the postseason.

**Statistics.**
- Group pitch-mix shares are averaged across staffs (equal weight per team).
- Fastball selection is modelled with logistic regression (`is_fastball ~ team × count`) and tested with Wald tests.
- Whiff rate = swinging strikes ÷ swings (swings include fouls, foul tips and balls in play).
- Runs saved = −`delta_run_exp`.

**Limitations.** Postseason samples are small (Toronto: {len(df_all[df_all['group'] == 'blue_jays']):,} pitches),
results by pitcher or by count are noisy, and pitch mix depends on which relievers were used.
""")
    st.download_button("Download the processed Blue Jays pitches (CSV)",
                       jays.drop(columns=["des"], errors="ignore").to_csv(index=False),
                       "bluejays_postseason_pitches.csv", "text/csv")
