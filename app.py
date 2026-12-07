"""Blue Jays 2025 Postseason Pitching Dashboard (MATH6650 final project).

Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st

from prep import COUNT_ORDER, FAMILIES, GROUP_LABELS, JAYS_OPPONENTS, prepare

DATA_FILE = "Data_MLB_2025_StatcastPostseason_PitchByPitch_20251102a.csv"
SOURCE_URL = ("https://www.kaggle.com/datasets/janus137/"
              "mlb-postseason-2025-pitch-by-pitch-data")

# ------------------------------------------------------------------ colours
# Blue Jays brand colours. The chart blue is a slightly lighter royal blue so
# it stays distinguishable from the red for colour-blind readers.
NAVY, ROYAL, RED, SKY = "#1D2D5C", "#134A8E", "#E8291C", "#6CACE4"
JAYS_BLUE = "#1A55A3"
TINT = "#EEF4FB"
TEXT, MUTED, GRID = "#1B2333", "#5B6577", "#E6EBF2"

FAM_COLORS = {"fastball": JAYS_BLUE, "breaking": RED, "offspeed": SKY}
FAM_TEXT = {"fastball": "white", "breaking": "white", "offspeed": NAVY}
GROUP_COLORS = {"blue_jays": JAYS_BLUE, "same_lineups": "#8E96A3",
                "other": "#C9CED6"}
GROUPS = list(GROUP_LABELS)
TEAM_NAMES = {"NYY": "Yankees", "SEA": "Mariners", "LAD": "Dodgers"}

# ------------------------------------------------------------------ rounds
ROUNDS = {
    "All": ("All rounds", None),
    "D": ("ALDS · vs Yankees", "Division Series"),
    "L": ("ALCS · vs Mariners", "LCS"),
    "W": ("World Series · vs Dodgers", "World Series"),
}

# ------------------------------------------------------------------ sections
SECTIONS = {
    "start": "Start here",
    "mix": "1 · Pitch mix",
    "count": "2 · Counts",
    "predict": "3 · Predictability",
    "results": "4 · Results",
    "pitchers": "5 · Pitchers",
    "about": "About the data",
}
KEYS = list(SECTIONS)

st.set_page_config(page_title="Blue Jays 2025 Postseason Pitching",
                   page_icon="⚾", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(f"""
<style>
  .block-container {{padding-top: 1.5rem; max-width: 1180px;}}
  .banner {{background: linear-gradient(120deg, {NAVY} 0%, {ROYAL} 100%);
            border-bottom: 6px solid {RED}; border-radius: 10px;
            padding: 1.4rem 1.8rem 1.2rem; margin-bottom: 1rem;}}
  .banner .kicker {{color: {SKY}; font-size: .8rem; letter-spacing: .08em;
                    text-transform: uppercase; font-weight: 600;}}
  .banner h1 {{color: white !important; margin: .2rem 0 .4rem;
               font-size: 2.1rem; line-height: 1.2; padding: 0;}}
  .banner p {{color: #DCE7F5; margin: 0; font-size: 1rem;}}
  .question {{color: {RED}; font-weight: 700; font-size: .8rem;
              letter-spacing: .08em; text-transform: uppercase;
              margin-bottom: -.4rem;}}
  .answer {{background: {TINT}; border-left: 5px solid {ROYAL};
            padding: .8rem 1.1rem; border-radius: 6px; margin: .4rem 0 1rem;
            color: {TEXT}; font-size: 1.02rem;}}
  .answer b {{color: {NAVY};}}
  .reco {{background: #FDEEEC; border-left: 5px solid {RED};
          padding: .8rem 1.1rem; border-radius: 6px; margin: .4rem 0 1rem;
          color: {TEXT};}}
  .card {{background: white; border: 1px solid #DCE3EC;
          border-top: 5px solid {ROYAL}; border-radius: 8px;
          padding: 1rem 1.1rem .6rem; height: 100%;}}
  .card .num {{color: {RED}; font-weight: 700; font-size: .8rem;
               letter-spacing: .06em;}}
  .card h4 {{color: {NAVY}; margin: .2rem 0 .4rem; padding: 0;
             font-size: 1.05rem;}}
  .card p {{color: {TEXT}; margin: 0 0 .6rem; font-size: .95rem;}}
  .step {{background: {TINT}; border-radius: 8px; padding: .8rem 1rem;
          color: {TEXT}; height: 100%;}}
  .step b {{color: {NAVY};}}
  .context {{color: {MUTED}; font-size: .9rem; padding-top: 1.9rem;}}
  .footer {{color: {MUTED}; font-size: .8rem; border-top: 1px solid {GRID};
            padding-top: .6rem; margin-top: 1.5rem;}}
  div[data-testid="stMetric"] {{background: white; border: 1px solid #DCE3EC;
          border-radius: 8px; padding: .6rem .9rem;}}
  div[data-testid="stMetricValue"] {{color: {NAVY}; font-size: 1.9rem;}}
  h2, h3 {{color: {NAVY} !important;}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def pct(x, signed=False, pts=False):
    if x is None or pd.isna(x):
        return "–"
    if pts:
        return f"{x * 100:+.0f} pts"
    return f"{x:+.0%}" if signed else f"{x:.0%}"


def answer(html):
    st.markdown(f'<div class="answer">{html}</div>', unsafe_allow_html=True)


def reco(html):
    st.markdown(f'<div class="reco"><b>Recommendation.</b> {html}</div>',
                unsafe_allow_html=True)


def question(q):
    st.markdown(f'<div class="question">The question</div>',
                unsafe_allow_html=True)
    st.subheader(q)


def try_this(text):
    st.caption(f"👉 **Try this:** {text}")


def style(fig, height=420, yfmt=".0%", ytitle=None, xtitle=None):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=TEXT, size=13, family="sans-serif"),
        legend=dict(orientation="h", y=1.1, x=0, title=None,
                    traceorder="normal"),
        bargap=0.25, bargroupgap=0.06,
        hoverlabel=dict(bgcolor="white", font_color=TEXT,
                        bordercolor=ROYAL))
    fig.update_yaxes(tickformat=yfmt, gridcolor=GRID, zeroline=False,
                     title=ytitle)
    fig.update_xaxes(showgrid=False, title=xtitle)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch",
                    config={"displaylogo": False,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def whiff(d):
    s = d["is_swing"].sum()
    return d["is_whiff"].sum() / s if s else np.nan


def present_groups(d, min_n=50):
    """Comparison groups with enough pitches to show in the selected round."""
    n = d["group"].value_counts()
    return [g for g in GROUPS if n.get(g, 0) >= min_n]


def team_avg_mix(d, by):
    """Pitch-family shares per staff, averaged within group (equal weight
    per staff, as in the notebook)."""
    if d.empty:
        return pd.DataFrame(columns=FAMILIES)
    team = (pd.crosstab([d[c] for c in ["group", "pitching_team"] + by],
                        d["family"], normalize="index")
              .reindex(columns=FAMILIES, fill_value=0))
    return team.groupby(level=["group"] + by).mean()


def lookup(frame, key, col):
    try:
        return frame.loc[key, col]
    except KeyError:
        return np.nan


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    return prepare(pd.read_csv(DATA_FILE))


@st.cache_resource
def fit_model():
    """Fitted once on the full postseason so the result matches the report."""
    d = load()
    m = d[d["group"].isin(["blue_jays", "same_lineups"])]
    model = smf.logit("is_fastball ~ C(group) * C(count_category)",
                      data=m).fit(disp=0)
    wald = model.wald_test_terms(scalar=True).summary_frame()
    grid = pd.DataFrame([{"group": g, "count_category": c}
                         for g in ["blue_jays", "same_lineups"]
                         for c in COUNT_ORDER])
    grid["p"] = model.predict(grid)
    return wald, grid, len(m)


df_all = load()

# ------------------------------------------------------------------ state
st.session_state.setdefault("section", "start")
st.session_state.setdefault("round", "All")


def go_to(key):
    st.session_state.section = key


def reset():
    st.session_state["round"] = "All"


# ------------------------------------------------------------------ banner
st.markdown("""
<div class="banner">
  <div class="kicker">MATH6650 final project · Toronto Blue Jays pitching</div>
  <h1>How the Blue Jays pitched in the 2025 postseason</h1>
  <p>Toronto's staff threw far fewer fastballs than other playoff teams. Where
  did that approach differ, did it make them predictable, and did it work?</p>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ controls
st.segmented_control("Section", KEYS, key="section", required=True,
                     format_func=SECTIONS.get, label_visibility="collapsed",
                     width="stretch")

c_round, c_ctx, c_terms, c_reset = st.columns([2.2, 3, 1, 1],
                                              vertical_alignment="bottom")
c_round.selectbox("Postseason round", list(ROUNDS), key="round",
                  format_func=lambda k: ROUNDS[k][0],
                  help="Focus on one of Toronto's three series. 'All rounds' "
                       "also includes Wild Card games for the comparison teams "
                       "(Toronto had a bye).")
rnd_label, rnd_series = ROUNDS[st.session_state["round"]]
df = df_all if rnd_series is None else df_all[df_all["series"] == rnd_series]
jays = df[df["group"] == "blue_jays"]
c_ctx.markdown(
    f'<div class="context" style="padding-top:0">Showing <b>{rnd_label}</b> · '
    f'{len(jays):,} Blue Jays pitches in {jays["game_pk"].nunique()} games · '
    f'{len(df):,} pitches in total</div>', unsafe_allow_html=True)
with c_terms.popover("Key terms", width="stretch"):
    st.markdown(
        "**Fastball**: four-seam, sinker, cutter  \n"
        "**Breaking ball**: slider, sweeper, curveball, knuckle-curve, slurve  \n"
        "**Offspeed**: changeup, splitter  \n"
        "**Pitcher ahead**: more strikes than balls (0-1, 0-2, 1-2)  \n"
        "**Batter ahead**: more balls than strikes (1-0, 2-0, 3-0, 2-1, 3-1)  \n"
        "**Same hand**: righty vs. righty, or lefty vs. lefty  \n"
        "**Whiff rate**: swings that miss ÷ all swings  \n"
        "**Runs saved**: how much each pitch lowered the other team's "
        "expected runs (higher is better for the pitcher)  \n"
        f"**{GROUP_LABELS['same_lineups']}**: other teams pitching to the "
        "Yankees, Mariners or Dodgers, the same lineups Toronto faced  \n"
        f"**{GROUP_LABELS['other']}**: every other postseason pitch")
c_reset.button("Reset filters", on_click=reset, width="stretch")

# ------------------------------------------------------------------ KPIs
mix_g = team_avg_mix(df, [])
mix_gc = team_avg_mix(df, ["count_category"])
comp = [g for g in present_groups(df) if g != "blue_jays"]
others = df[df["group"].isin(comp)]


def comp_mean(values):
    v = [x for x in values if not pd.isna(x)]
    return np.mean(v) if v else np.nan


jf = lookup(mix_g, "blue_jays", "fastball")
of = comp_mean([lookup(mix_g, g, "fastball") for g in comp])
ja = lookup(mix_gc, ("blue_jays", "Pitcher ahead"), "fastball")
oa = comp_mean([lookup(mix_gc, (g, "Pitcher ahead"), "fastball") for g in comp])
jw = whiff(jays[jays["family"] == "offspeed"])
ow = whiff(others[others["family"] == "offspeed"])
vs = "vs. other teams"
k1, k2, k3, k4 = st.columns(4)
k1.metric("Fastball share", pct(jf), f"{pct(jf - of, pts=True)} {vs}",
          delta_color="off", delta_arrow="off",
          help="Share of Toronto's pitches that were fastballs. 'Other teams' "
               "is the average of the comparison groups.")
k2.metric("Fastballs when ahead in the count", pct(ja),
          f"{pct(ja - oa, pts=True)} {vs}", delta_color="off",
          delta_arrow="off")
k3.metric("Offspeed whiff rate", pct(jw), f"{pct(jw - ow, pts=True)} {vs}",
          delta_color="off", delta_arrow="off",
          help="How often hitters swung and missed at Toronto's changeups "
               "and splitters.")
k4.metric("Blue Jays pitches analysed", f"{len(jays):,}",
          f"{jays['game_pk'].nunique()} games", delta_color="off",
          delta_arrow="off")
st.write("")


# ================================================================== SECTIONS
def section_start():
    st.markdown("### How to use this dashboard")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="step"><b>1. Follow the story.</b> Each numbered '
                'section answers one question. Use the bar above or the '
                '<b>Next</b> button at the bottom of each page.</div>',
                unsafe_allow_html=True)
    s2.markdown('<div class="step"><b>2. Pick a series.</b> Use the '
                '<b>Postseason round</b> filter to focus on the Yankees, '
                'Mariners or Dodgers series. Every chart updates.</div>',
                unsafe_allow_html=True)
    s3.markdown('<div class="step"><b>3. Hover for detail.</b> Point at any '
                'bar or dot to see the exact value and how many pitches it is '
                'based on. Unsure of a term? Open <b>Key terms</b>.</div>',
                unsafe_allow_html=True)

    st.markdown("### The four main findings")
    st.caption("Based on the full postseason. Click a card to see the evidence.")
    a = df_all
    full_mix = team_avg_mix(a, [])
    j = a[a["group"] == "blue_jays"]
    same_brk = j[(j["hand_matchup"] == "Same hand") &
                 (j["prev_family"] == "breaking")]
    off = j[j["family"] == "offspeed"]
    cards = [
        ("mix", "Finding 1",
         "Toronto threw the fewest fastballs of any playoff staff",
         f"Only {pct(lookup(full_mix, 'blue_jays', 'fastball'))} of pitches "
         f"were fastballs, compared with about "
         f"{pct(full_mix.loc[['same_lineups', 'other'], 'fastball'].mean())} "
         f"for other teams."),
        ("count", "Finding 2",
         "It was a staff-wide approach, not a count-by-count tactic",
         "Toronto threw fewer fastballs in every count. A statistical model "
         "confirms the team difference is real (p < 0.001)."),
        ("predict", "Finding 3",
         "It made some pitches predictable",
         f"After a breaking ball to a same-handed hitter, the next pitch was "
         f"another breaking ball {pct((same_brk['family'] == 'breaking').mean())} "
         f"of the time."),
        ("results", "Finding 4",
         "Changeups and splitters were the big win",
         f"Hitters missed on {pct(whiff(off))} of swings at Toronto's offspeed "
         f"pitches, the best rate of any group."),
    ]
    for row in (cards[:2], cards[2:]):
        cols = st.columns(2)
        for col, (key, num, title, body) in zip(cols, row):
            with col:
                st.markdown(f'<div class="card"><div class="num">{num.upper()}'
                            f'</div><h4>{title}</h4><p>{body}</p></div>',
                            unsafe_allow_html=True)
                st.button("See the evidence →", key=f"card_{key}",
                          on_click=go_to, args=(key,))
        st.write("")


def section_mix():
    question("Did the Blue Jays pitch differently from other playoff teams?")
    team = (pd.crosstab(df["pitching_team"], df["family"], normalize="index")
              .reindex(columns=FAMILIES, fill_value=0)
              .sort_values("fastball"))
    n_team = df["pitching_team"].value_counts()
    if "TOR" not in team.index:
        st.info("Toronto didn't pitch in this round.")
        return
    rank = int(team["fastball"].rank(method="min").loc["TOR"])
    place = ("the lowest" if rank == 1 else f"the #{rank} lowest")
    answer(f"<b>Yes.</b> Toronto threw fastballs on "
           f"<b>{pct(team.loc['TOR', 'fastball'])}</b> of pitches, {place} of "
           f"the {len(team)} staffs in {rnd_label.lower()}. It used more "
           f"changeups and splitters ({pct(team.loc['TOR', 'offspeed'])} "
           f"offspeed) instead.")

    labels = [f"<b>TOR ◀</b>" if t == "TOR" else t for t in team.index]
    fig = go.Figure()
    for fam in FAMILIES:
        fig.add_bar(
            y=labels, x=team[fam], orientation="h", name=fam.title(),
            marker=dict(color=FAM_COLORS[fam], line=dict(color="white", width=2)),
            text=[pct(v) if v >= 0.08 else "" for v in team[fam]],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color=FAM_TEXT[fam]),
            customdata=np.c_[team.index, n_team.reindex(team.index)],
            hovertemplate="<b>%{customdata[0]}</b><br>" + fam.title() +
                          ": %{x:.1%}<br>Based on %{customdata[1]:,} pitches"
                          "<extra></extra>")
    st.markdown("**Pitch mix of every postseason staff** (fewest fastballs at top)")
    fig.update_layout(barmode="stack")
    style(fig, height=max(300, 34 * len(team) + 110), yfmt=None)
    fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=True,
                     gridcolor=GRID, title="Share of pitches thrown")
    fig.update_yaxes(autorange="reversed")
    show(fig)

    st.markdown("#### Same lineup, different approach")
    st.caption("Compares Toronto with the other teams that pitched to the same "
               "opponent, so the type of lineup can't explain the difference.")
    opps = [o for o in JAYS_OPPONENTS
            if ((df["batting_team"] == o) & (df["pitching_team"] == "TOR")).any()]
    opp = st.radio("Opponent lineup", opps, horizontal=True,
                   key=f"opp_{st.session_state['round']}",
                   format_func=lambda o: f"vs. {TEAM_NAMES[o]}")
    sub = df[df["batting_team"] == opp]
    m = (pd.crosstab(sub["pitching_team"], sub["family"], normalize="index")
           .reindex(columns=FAMILIES, fill_value=0))
    nsub = sub["pitching_team"].value_counts()
    order = ["TOR"] + sorted(t for t in m.index if t != "TOR")
    grays = iter(["#8E96A3", "#B3B9C3", "#CDD2D9", "#DDE1E6"])
    fig = go.Figure()
    for t in order:
        fig.add_bar(
            x=[f.title() for f in FAMILIES], y=m.loc[t],
            name=f"{t} ({nsub[t]:,} pitches)",
            marker_color=JAYS_BLUE if t == "TOR" else next(grays, "#DDE1E6"),
            text=[pct(v) for v in m.loc[t]], textposition="outside",
            hovertemplate=f"<b>{t}</b> vs. {opp}<br>" +
                          "%{x}: %{y:.1%}<extra></extra>")
    fig.update_layout(barmode="group")
    style(fig, height=380, ytitle="Share of pitches")
    fig.update_yaxes(range=[0, 0.85])
    show(fig)
    if len(order) == 1:
        st.caption(f"No other team faced the {TEAM_NAMES[opp]} in this round. "
                   "Choose 'All rounds' to compare.")
    try_this("Switch between opponents. Toronto stays the lowest on fastballs "
             "against every lineup it faced.")


def section_count():
    question("Did the ball-strike count change how Toronto pitched?")
    wald, grid, nobs = fit_model()
    p_team = wald.loc["C(group)", "P>chi2"]
    p_int = wald.loc["C(group):C(count_category)", "P>chi2"]
    answer("<b>Toronto threw fewer fastballs in every count.</b> All teams throw "
           "more breaking and offspeed pitches when ahead, and Toronto did too. "
           "But its fastball rate was lower across the board, so this was a "
           "<b>staff-wide philosophy</b> rather than a tactic for particular "
           "counts.")

    groups = present_groups(df)
    fam = st.radio("Show the share of…", FAMILIES, horizontal=True,
                   format_func=lambda f: f"{f.title()}s", key="count_fam")
    n_gc = pd.crosstab(df["group"], df["count_category"])
    fig = go.Figure()
    for g in groups:
        vals = [lookup(mix_gc, (g, c), fam) for c in COUNT_ORDER]
        ns = [int(n_gc.loc[g].get(c, 0)) if g in n_gc.index else 0
              for c in COUNT_ORDER]
        fig.add_bar(
            x=COUNT_ORDER, y=vals, name=GROUP_LABELS[g],
            marker_color=GROUP_COLORS[g],
            text=[pct(v) for v in vals], textposition="outside",
            customdata=ns,
            hovertemplate="<b>" + GROUP_LABELS[g] + "</b><br>%{x}: %{y:.1%}"
                          "<br>Based on %{customdata:,} pitches<extra></extra>")
    fig.update_layout(barmode="group")
    style(fig, height=400, ytitle=f"Share of pitches that were {fam}s")
    fig.update_yaxes(range=[0, 0.8])
    show(fig)
    st.caption("Pitcher ahead = 0-1, 0-2, 1-2 · Even = 0-0, 1-1, 2-2 · Batter "
               "ahead = 1-0, 2-0, 3-0, 2-1, 3-1 · Full = 3-2. Shares are "
               "averaged across teams so bigger staffs don't count more.")
    try_this("Switch to Offspeeds. When ahead in the count, Toronto threw "
             "changeups and splitters far more often than anyone else.")

    st.markdown("#### Is the difference real, or just chance?")
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for g, dash in [("blue_jays", "solid"), ("same_lineups", "dash")]:
            s = grid[grid["group"] == g]
            fig.add_scatter(
                x=s["count_category"], y=s["p"], mode="lines+markers+text",
                name=GROUP_LABELS[g],
                line=dict(color=GROUP_COLORS[g], width=2, dash=dash),
                marker=dict(size=10, line=dict(color="white", width=2)),
                text=[pct(v) for v in s["p"]],
                textposition="bottom center" if g == "blue_jays" else "top center",
                hovertemplate="<b>" + GROUP_LABELS[g] + "</b><br>%{x}: "
                              "%{y:.1%} chance of a fastball<extra></extra>")
        style(fig, height=360, ytitle="Predicted chance of a fastball")
        fig.update_yaxes(range=[0, 0.85])
        show(fig)
    with right:
        fmt = lambda p: "< 0.001" if p < 0.001 else f"{p:.2f}"
        st.markdown(f"""
| Does it matter? | p-value | In plain English |
|---|---|---|
| Team | {fmt(p_team)} | **Yes.** Toronto throws fewer fastballs |
| Count | {fmt(wald.loc['C(count_category)', 'P>chi2'])} | **Yes.** Every team adjusts to the count |
| Team × count | {fmt(p_int)} | **No evidence** Toronto adjusts differently |
""")
        st.caption(f"Logistic regression of fastball (yes/no) on team × count "
                   f"category, {nobs:,} pitches: Toronto vs. other teams facing "
                   f"the same lineups, full postseason. A p-value below 0.05 "
                   f"means the pattern is unlikely to be chance.")


def section_predict():
    question("Were Toronto's pitch choices predictable?")
    j = jays
    same = j[j["hand_matchup"] == "Same hand"]
    sb = same[same["prev_family"] == "breaking"]
    o = df[(df["group"] == "same_lineups") & (df["hand_matchup"] == "Same hand")
           & (df["prev_family"] == "breaking")]
    o_txt = (f", compared with {pct((o['family'] == 'breaking').mean())} for "
             f"other teams facing the same lineups" if len(o) >= 30 else "")
    answer(f"<b>In some situations, yes.</b> Against same-handed hitters, "
           f"Toronto threw a breaking ball "
           f"<b>{pct((same['family'] == 'breaking').mean())}</b> of the time. "
           f"After one breaking ball, the next pitch was another breaking ball "
           f"<b>{pct((sb['family'] == 'breaking').mean())}</b> of the "
           f"time{o_txt}. Against opposite-handed hitters, changeups and "
           f"splitters played that role. An opposing scout could pick up on "
           f"these patterns.")

    a, b = st.columns(2)
    hand = a.radio("Hitter faced", ["All", "Same hand", "Opposite hand"],
                   horizontal=True, key="hand",
                   format_func={"All": "All hitters",
                                "Same hand": "Same-handed",
                                "Opposite hand": "Opposite-handed"}.get)
    prev = b.radio("Previous pitch in the at-bat",
                   ["any", "none", "fastball", "breaking", "offspeed"],
                   horizontal=True, key="prev",
                   format_func={"any": "Any", "none": "None (first pitch)",
                                "fastball": "Fastball",
                                "breaking": "Breaking ball",
                                "offspeed": "Offspeed"}.get)
    sub = df
    if hand != "All":
        sub = sub[sub["hand_matchup"] == hand]
    if prev != "any":
        sub = sub[sub["prev_family"] == prev]
    groups = present_groups(sub, min_n=20)
    if "blue_jays" not in groups:
        st.info("Too few Blue Jays pitches match these choices to show "
                "reliable percentages. Try a different combination or "
                "'All rounds'.")
        return
    m = (pd.crosstab(sub["group"], sub["family"], normalize="index")
           .reindex(index=groups, columns=FAMILIES, fill_value=0))
    nn = sub["group"].value_counts()
    fig = go.Figure()
    for g in groups:
        fig.add_bar(
            x=[f.title() for f in FAMILIES], y=m.loc[g],
            name=f"{GROUP_LABELS[g]} ({nn.get(g, 0):,} pitches)",
            marker_color=GROUP_COLORS[g],
            text=[pct(v) for v in m.loc[g]], textposition="outside",
            hovertemplate="<b>" + GROUP_LABELS[g] + "</b><br>Pitch thrown: "
                          "%{x} %{y:.1%}<extra></extra>")
    fig.update_layout(barmode="group")
    style(fig, height=400, ytitle="Share of pitches", xtitle="Pitch thrown")
    fig.update_yaxes(range=[0, 0.85])
    show(fig)
    if nn.get("blue_jays", 0) < 100:
        st.warning(f"Only {nn.get('blue_jays', 0)} Blue Jays pitches match "
                   "these choices, so treat the percentages with caution.")
    try_this("Pick **Same-handed** and **Breaking ball**. Toronto's blue "
             "breaking-ball bar jumps well above the other teams'.")


def section_results():
    question("Did Toronto's approach work?")
    groups = present_groups(df)
    res = (df.groupby(["group", "family"])
             .agg(pitches=("runs_saved", "size"), swings=("is_swing", "sum"),
                  whiffs=("is_whiff", "sum"), rs=("runs_saved", "mean"))
             .reindex(pd.MultiIndex.from_product([groups, FAMILIES])))
    res["whiff_rate"] = res["whiffs"] / res["swings"].replace(0, np.nan)
    res["rs100"] = res["rs"] * 100
    jr = res.loc["blue_jays"]
    brk = jr.loc["breaking", "rs100"]
    off_best = all(jr.loc["offspeed", "whiff_rate"] >= res.loc[g].loc["offspeed", "whiff_rate"]
                   for g in groups if g != "blue_jays")
    answer(f"<b>Mostly.</b> Toronto's changeups and splitters got swings and "
           f"misses on <b>{pct(jr.loc['offspeed', 'whiff_rate'])}</b> of swings"
           f"{', the best of any group,' if off_best and len(groups) > 1 else ''} "
           f"and saved <b>{jr.loc['offspeed', 'rs100']:+.1f}</b> runs per 100 "
           f"pitches. Breaking balls missed bats "
           f"({pct(jr.loc['breaking', 'whiff_rate'])}) but "
           f"{'still cost' if brk < 0 else 'saved'} {abs(brk):.1f} runs per 100 "
           f"pitches, which fits the predictability seen in section 3.")

    metric = st.radio("Measure", ["whiff", "runs"], horizontal=True, key="measure",
                      format_func={"whiff": "Swing-and-miss rate",
                                   "runs": "Runs saved per 100 pitches"}.get)
    fig = go.Figure()
    for g in groups:
        r = res.loc[g]
        if metric == "whiff":
            y, txt = r["whiff_rate"], [pct(v) for v in r["whiff_rate"]]
            hov = "%{x}: %{y:.1%} of swings missed<br>%{customdata:,} swings"
            cd = r["swings"]
        else:
            y = r["rs100"]
            txt = ["–" if pd.isna(v) else f"{v:+.1f}" for v in y]
            hov = "%{x}: %{y:+.2f} runs saved per 100<br>%{customdata:,} pitches"
            cd = r["pitches"]
        fig.add_bar(x=[f.title() for f in FAMILIES], y=y, name=GROUP_LABELS[g],
                    marker_color=GROUP_COLORS[g], text=txt,
                    textposition="outside", customdata=cd,
                    hovertemplate="<b>" + GROUP_LABELS[g] + "</b><br>" + hov +
                                  "<extra></extra>")
    fig.update_layout(barmode="group")
    if metric == "whiff":
        style(fig, height=400, xtitle="Pitch family",
              ytitle="Swings that missed")
        fig.update_yaxes(range=[0, 0.6])
    else:
        style(fig, height=400, yfmt="+.1f", xtitle="Pitch family",
              ytitle="Runs saved per 100 pitches")
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        lim = np.nanmax(np.abs(res["rs100"].to_numpy(dtype=float)))
        lim = 1.5 if pd.isna(lim) else max(1.5, lim * 1.3)
        fig.update_yaxes(range=[-lim, lim])
    show(fig)
    st.caption("Runs saved = −1 × Statcast's change in run expectancy on each "
               "pitch. Above zero is good for the pitcher. Postseason samples "
               "are small, so gaps under about 1 run per 100 pitches can be "
               "noise.")
    reco("Keep the offspeed-heavy plan; it was Toronto's best weapon. Mix up "
         "what follows a breaking ball against same-handed hitters, so hitters "
         "can't sit on a second one.")
    try_this("Switch to **Runs saved** to see which pitches actually kept runs "
             "off the board.")


def section_pitchers():
    question("Which pitchers drove these results?")
    order = jays["pitcher_name"].value_counts()
    if order.empty:
        st.info("Toronto didn't pitch in this round.")
        return
    answer("The team pattern isn't one pitcher. Pick anyone on the staff to "
           "see their mix by count and how each of their pitches performed. "
           "The grey numbers under each figure show the staff average.")
    who = st.selectbox("Choose a Blue Jays pitcher", order.index,
                       key=f"pitcher_{st.session_state['round']}",
                       format_func=lambda p: f"{p}  ({order[p]:,} pitches)")
    p = jays[jays["pitcher_name"] == who]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pitches", f"{len(p):,}", f"{p['game_pk'].nunique()} games",
              delta_color="off", delta_arrow="off")
    k2.metric("Fastball share", pct((p["family"] == "fastball").mean()),
              f"staff {pct((jays['family'] == 'fastball').mean())}",
              delta_color="off", delta_arrow="off")
    k3.metric("Whiff rate", pct(whiff(p)), f"staff {pct(whiff(jays))}",
              delta_color="off", delta_arrow="off")
    k4.metric("Runs saved / 100 pitches", f"{p['runs_saved'].mean() * 100:+.1f}",
              f"staff {jays['runs_saved'].mean() * 100:+.1f}",
              delta_color="off", delta_arrow="off")

    left, right = st.columns(2)
    with left:
        st.markdown("**Pitch mix by count**")
        m = (pd.crosstab(p["count_category"], p["family"], normalize="index")
               .reindex(index=COUNT_ORDER, columns=FAMILIES, fill_value=0))
        nc = p["count_category"].value_counts().reindex(COUNT_ORDER, fill_value=0)
        fig = go.Figure()
        for fam in FAMILIES:
            fig.add_bar(
                y=[f"{c} ({nc[c]})" for c in COUNT_ORDER], x=m[fam],
                orientation="h", name=fam.title(),
                marker=dict(color=FAM_COLORS[fam],
                            line=dict(color="white", width=2)),
                text=[pct(v) if v >= 0.08 else "" for v in m[fam]],
                textposition="inside", textfont=dict(color=FAM_TEXT[fam]),
                hovertemplate="%{y}<br>" + fam.title() + ": %{x:.1%}"
                              "<extra></extra>")
        fig.update_layout(barmode="stack")
        style(fig, height=320, yfmt=None)
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        fig.update_yaxes(autorange="reversed")
        show(fig)
    with right:
        st.markdown("**Each pitch type**")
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
                    "Runs saved", format="%+.1f",
                    help="Runs saved per 100 pitches"),
            }, width="stretch")
    if len(p) < 150:
        st.caption(f"{who} threw only {len(p)} pitches here, so these numbers "
                   "are noisy.")
    try_this("Compare Kevin Gausman (splitter-heavy) with Chris Bassitt "
             "(fastball-heavy).")


def section_about():
    question("Where does the data come from, and how was it analysed?")
    st.markdown(f"""
**Source.** MLB 2025 postseason pitch-by-pitch Statcast data, published on
Kaggle: [janus137/mlb-postseason-2025-pitch-by-pitch-data]({SOURCE_URL})
({len(df_all):,} pitches, {df_all['game_pk'].nunique()} games,
{df_all['game_date'].min()} to {df_all['game_date'].max()}).

**Preparing the data**
- Pitch types grouped into three families (fastball / breaking / offspeed). Cutters count as fastballs.
- Pitching and batting team worked out from home/away team and inning half.
- For sequencing: the previous pitch in the same at-bat.
- Count category: pitcher ahead, even, batter ahead, full (3-2).
- Handedness matchup: same hand vs. opposite hand.

**Comparison groups.** Toronto is compared with (a) other teams pitching to the
lineups Toronto faced (Yankees, Mariners, Dodgers), which controls for opponent
quality, and (b) the rest of the postseason.

**Statistics**
- Group pitch-mix shares are averaged across teams (equal weight per staff).
- Fastball choice is modelled with logistic regression (`is_fastball ~ team × count`) and tested with Wald tests, using the full postseason.
- Whiff rate = swinging strikes ÷ swings (swings include fouls, foul tips and balls in play).
- Runs saved = −`delta_run_exp`.

**Limitations.** Postseason samples are small (Toronto:
{len(df_all[df_all['group'] == 'blue_jays']):,} pitches). Results by pitcher,
by count or by round are noisy, and the pitch mix depends on which relievers
were used.
""")
    st.download_button("Download the Blue Jays pitch data (CSV)",
                       jays.drop(columns=["des"], errors="ignore")
                           .to_csv(index=False),
                       "bluejays_postseason_pitches.csv", "text/csv")


RENDER = {"start": section_start, "mix": section_mix, "count": section_count,
          "predict": section_predict, "results": section_results,
          "pitchers": section_pitchers, "about": section_about}

current = st.session_state.section
try:
    RENDER[current]()
except Exception:  # last-resort guard so a viewer never sees a traceback
    st.info("There isn't enough data to draw this view for the current "
            "filter. Choose **All rounds** or press **Reset filters**.")

# ------------------------------------------------------------------ nav + footer
i = KEYS.index(current)
st.write("")
nav_l, _, nav_r = st.columns([1, 3, 1])
if i > 0:
    nav_l.button(f"← {SECTIONS[KEYS[i - 1]]}", on_click=go_to,
                 args=(KEYS[i - 1],), width="stretch")
if i < len(KEYS) - 1:
    nav_r.button(f"Next: {SECTIONS[KEYS[i + 1]]} →", on_click=go_to,
                 args=(KEYS[i + 1],), type="primary", width="stretch")
st.markdown(
    f'<div class="footer">Data: MLB Statcast 2025 postseason pitch-by-pitch, '
    f'via <a href="{SOURCE_URL}">Kaggle</a>. MATH6650 final project: Toronto '
    f'Blue Jays pitching analysis. Not affiliated with MLB or the Toronto Blue '
    f'Jays.</div>', unsafe_allow_html=True)
