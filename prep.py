"""Feature engineering, ported from BlueJaysAnalysis.ipynb."""
import numpy as np
import pandas as pd

FAMILY = {
    "FF": "fastball", "SI": "fastball", "FC": "fastball",
    "SL": "breaking", "ST": "breaking", "CU": "breaking",
    "KC": "breaking", "SV": "breaking", "CS": "breaking",
    "CH": "offspeed", "FS": "offspeed", "FO": "offspeed", "SC": "offspeed",
}
FAMILIES = ["fastball", "breaking", "offspeed"]
JAYS = "TOR"
JAYS_OPPONENTS = ["NYY", "SEA", "LAD"]  # ALDS, ALCS, World Series
GROUP_LABELS = {"blue_jays": "Blue Jays",
                "same_lineups": "Other staffs vs. NYY/SEA/LAD",
                "other": "Rest of postseason"}
COUNT_ORDER = ["Pitcher ahead", "Even count", "Batter ahead", "Full count"]
SERIES = {"F": "Wild Card", "D": "Division Series", "L": "LCS", "W": "World Series"}
SWINGS = ["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"]
WHIFFS = ["swinging_strike", "swinging_strike_blocked"]


def count_category(b, s):
    if (b, s) == (3, 2):
        return "Full count"
    if b < s:
        return "Pitcher ahead"
    if b > s:
        return "Batter ahead"
    return "Even count"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["game_type"].isin(list(SERIES))].copy()
    df["family"] = df["pitch_type"].map(FAMILY).fillna("other")
    top = df["inning_topbot"] == "Top"
    df["pitching_team"] = np.where(top, df["home_team"], df["away_team"])
    df["batting_team"] = np.where(top, df["away_team"], df["home_team"])
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    df["prev_family"] = (df.groupby(["game_pk", "at_bat_number"])["family"]
                           .shift(1).fillna("none"))
    df["group"] = np.select(
        [df["pitching_team"] == JAYS,
         df["batting_team"].isin(JAYS_OPPONENTS) & (df["pitching_team"] != JAYS)],
        ["blue_jays", "same_lineups"], default="other")
    df["count"] = df["balls"].astype(str) + "-" + df["strikes"].astype(str)
    df["count_category"] = [count_category(b, s) for b, s in zip(df["balls"], df["strikes"])]
    df["same_hand"] = (df["stand"] == df["p_throws"]).astype(int)
    df["hand_matchup"] = df["same_hand"].map({1: "Same hand", 0: "Opposite hand"})
    df["series"] = df["game_type"].map(SERIES)
    df["is_swing"] = df["description"].isin(SWINGS)
    df["is_whiff"] = df["description"].isin(WHIFFS)
    df["is_fastball"] = (df["family"] == "fastball").astype(int)
    # Statcast delta_run_exp is from the batting side; flip so + = good for pitcher
    df["runs_saved"] = -df["delta_run_exp"]
    # "Last, First" -> "First Last"
    df["pitcher_name"] = df["player_name"].str.split(", ").str[::-1].str.join(" ")
    return df
