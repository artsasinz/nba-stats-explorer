"""
NBA Stats Explorer (Streamlit app)
====================================================================
How this file is organized:
    1. SETTINGS     page setup, team names, colors
    2. DATABASE     functions that ask DuckDB for data
    3. HELPERS      small tools (logo link, player headshot picture, etc.)
    4. CHARTS       functions that build ONE chart each
    5. PAGE PARTS   functions that draw ONE section of a page
    6. MAIN         the sidebar, and deciding which page to show
"""

import html
import math
import os
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from nba_api.stats.static import teams as nba_teams

from ml import (
    TWIN_SHOT_COLS,
    TWIN_ZONE_FEATURES,
    find_player_twins,
    get_league_archetypes,
    get_matchup_prediction,
    get_player_archetype,
    get_team_weakness_and_targets,
    get_team_wins_forecast,
)


# =====================================================================
# 1. SETTINGS
# =====================================================================

# Database Path (we'll use .duckdb)
DB_PATH = "./nba_analytics.duckdb"

# This must be the first Streamlit command in the file.
st.set_page_config(page_title="NBA Stats Explorer", 
                   layout="wide",
                   initial_sidebar_state="expanded",
                   )

# Load global & responsive CSS
def load_css(filename="styles.css"):
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            st.html(f"<style>{f.read()}</style>")
load_css()

# Team abbreviation -> full name
TEAM_NAMES = {
    "ATL": "Atlanta Hawks",
    "BOS": "Boston Celtics",
    "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers",
    "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",
    "WAS": "Washington Wizards",
}

# Colors (change them here and every chart updates)
GREEN = "#27D547"        # made shots
GRAY = "#A9A5A49D"       # missed shots
BLUE = "#75AAE3"         # steals
GOLD = "#EDBF53"         # blocks
RED = "#FF4B4B"          # the selected team
LINE_RED = "#E714147C"   # rolling-average line (attempts)
LINE_GREEN = "#27D54776" # rolling-average line (makes)

# Text for the four corners of the quadrant chart
MVP_CHART_LABELS = {
    "top_right": "EFFICIENT SCORER",
    "top_left": "Efficient, Less points",
    "bottom_right": "Scoring Machine but less efficient",
    "bottom_left": "Lower Volume",
}

DPOY_CHART_LABELS = {
    "top_right": "STRONG DEFENSE",
    "top_left": "Low STOCKS but strong defense",
    "bottom_right": "High STOCKS with weaker D",
    "bottom_left": "Maybe not ready for the DPOY yet",
}

# The radar chart axes: (column in the profile table, label on the chart, is a higher number better?)
TEAM_RADAR = [
    ("PPG",     "Points",        True),
    ("FG_PCT",  "FG%",           True),
    ("FG3_PCT", "3P%",           True),
    ("REB_PG",  "Rebounds",      True),
    ("STL_PG",  "Steals",        True),
    ("BLK_PG",  "Blocks",        True),
    ("TOV_PG",  "Ball security", False),    # fewer turnovers is better
    ("WIN_PCT", "Win %",         True),
]

# Choices for 'player_stats_explorer'.
PLAYER_STAT_CHOICES = {
    "Points per game":      ("PPG",       True),
    "Rebounds per game":    ("REB_PG",    True),
    "Assists per game":     ("AST_PG",    True),
    "Steals per game":      ("STL_PG",    True),
    "Blocks per game":      ("BLK_PG",    True),
    "FG%":                  ("FG_PCT",    True),
    "FGA per game":         ("FGA_PG",    True),
    "FGM per game":         ("FGM_PG",    True),
    "3P%":                  ("FG3_PCT",   True),
    "3PA per game":         ("FG3A_PG",   True),
    "3PM per game":         ("FG3M_PG",   True),
    "FT%":                  ("FT_PCT",    True),
    "FTM per game":         ("FTM_PG",    True),
    "FTA per game":         ("FTA_PG",    True),
    "Turnovers per Game":   ("TOV_PG",    False), # fewer turnovers is better
    "True shooting %":      ("TS_PCT",    True),
    "eFG%":                 ("EFG_PCT",   True),
    "STOCKS per game":      ("STOCKS_PG", True),
    "Defensive Rating":     ("DEF_RAT",   False), # fewer Def. Rat. is better
    "PTS+REB+AST per game": ("PRA_PG",    True),
    "Minutes per game":     ("MPG",       True),
    "Double-Doubles":       ("DD",        True),
    "Triple-Doubles":       ("TD",        True),
    "Total Points":         ("PTS",       True),
    "Total Rebounds":       ("REB",       True),
    "Total Assists":        ("AST",       True),
    "Total Steals":         ("STL",       True),
    "Total Blocks":         ("BLK",       True),
    "Total STOCKS":         ("STOCKS",    True),
    "Total FGM":            ("FGM",       True),
    "Total FGA":            ("FGA",       True),
    "Total 3PM":            ("FG3M",      True),
    "Total 3PA":            ("FG3A",      True),
    "Total FTM":            ("FTM",       True),
    "Total FTA":            ("FTA",       True),
    "Total Turnovers":      ("TOV",       False),
    "Total PTS+REB+AST":    ("PRA",       True),
    "Games Played":         ("Games",     True),
}


# Choices for 'team_stats_explorer'.
TEAM_STAT_CHOICES = {
    "Points per game":     ("PPG",       True),
    "Points allowed":      ("OPP_PPG",   False),  # lower is better
    "Net Margin per game": ("NET_PPG",   True),
    "Win%":                ("WIN_PCT",   True),
    "Rebounds per game":   ("REB_PG",    True),
    "Assists per game":    ("AST_PG",    True),
    "Steals per game":     ("STL_PG",    True),
    "Blocks per game":     ("BLK_PG",    True),
    "FG%":                 ("FG_PCT",    True),
    "FGA per game":        ("FGA_PG",    True),
    "FGM per game":        ("FGM_PG",    True),
    "3P%":                 ("FG3_PCT",   True),
    "3PA per game":        ("FG3A_PG",   True),
    "3PM per game":        ("FG3M_PG",   True),
    "FT%":                 ("FT_PCT",    True),
    "FTM per game":        ("FTM_PG",    True),
    "FTA per game":        ("FTA_PG",    True),
    "Turnovers per Game":  ("TOV_PG",    False),  # fewer turnovers is better
    "True shooting %":     ("TS_PCT",    True),
    "eFG%":                ("EFG_PCT",   True),
    "STOCKS per game":     ("STOCKS_PG", True),
    "Wins":                ("WINS",      True),
    "Losses":              ("LOSSES",    False),
    "Total Points":        ("PTS",       True),
    "Total Rebounds":      ("REB",       True),
    "Total Assists":       ("AST",       True),
    "Total Steals":        ("STL",       True),
    "Total Blocks":        ("BLK",       True),
    "Total STOCKS":        ("STOCKS",    True),
    "Total FGM":           ("FGM",       True),
    "Total FGA":           ("FGA",       True),
    "Total 3PM":           ("FG3M",      True),
    "Total 3PA":           ("FG3A",      True),
    "Total FTM":           ("FTM",       True),
    "Total FTA":           ("FTA",       True),
    "Total Turnovers":     ("TOV",       False),
    "Games Played":        ("Games",     True),
}

# Shot Types
SHOT_TYPES = ["Rim", "Paint (non-rim)", "Mid-range", "Corner 3", "Above-the-break 3"]
SHOT_COLORS = ["#E14245D1", "#EED47D", "#42874B", "#B388FF", "#4B7CD8"]


# =====================================================================
# 2. DATABASE
# Every function below asks DuckDB one question and returns a table.
# =====================================================================

def query(sql, params=None):
    """Runs a query. The database file's modified time is part of the cache key."""
    return run_query(sql, params, os.path.getmtime(DB_PATH))


@st.cache_data
def run_query(sql, params, db_modified):    # 'db_modified' only for change cache
    """Run one SQL query and return the result as a pandas table."""
    
    connection = duckdb.connect(DB_PATH, read_only=True)
    try:
        return connection.execute(sql, params or []).df()
    finally:
        connection.close()


def get_season_list():
    table = query("""
        SELECT DISTINCT SEASON FROM player_games
        ORDER BY SEASON DESC
    """)
    return table["SEASON"].tolist()


def get_team_list():
    table = query("""
                  SELECT DISTINCT TEAM_ABBREVIATION 
                  FROM player_games
                  WHERE SEASON = ?
                  ORDER BY 1
                  """,
                  [selected_szn],
                  )
    return table["TEAM_ABBREVIATION"].tolist()


def get_player_list(team=None):
    if team is None:
        table = query("""
                      SELECT DISTINCT PLAYER_NAME FROM player_games
                      WHERE SEASON = ?
                      ORDER BY 1
                      """,
                      [selected_szn],
                      )
    else:
        table = query("""
                      SELECT DISTINCT PLAYER_NAME FROM player_games
                      WHERE SEASON = ? AND TEAM_ABBREVIATION = ? 
                      ORDER BY 1
                      """,
                      [selected_szn, team],
                      )
    return table["PLAYER_NAME"].tolist()


def get_player_id(player):
    result = query(
        """
        SELECT PLAYER_ID
        FROM player_games
        WHERE SEASON = ? AND PLAYER_NAME = ?
        LIMIT 1
        """,
        [selected_szn, player],
    )

    if result.empty:
        return None

    return int(result["PLAYER_ID"].iloc[0])


def get_player_games(player):
    games = query(
            """
            SELECT GAME_DATE,
                   TEAM_ABBREVIATION,
                   MAX(WL)         AS WL,
                   SUM("MIN")      AS MIN,
                   SUM(PTS)        AS PTS,
                   SUM(REB)        AS REB,
                   SUM(AST)        AS AST,
                   SUM(STL)        AS STL,
                   SUM(BLK)        AS BLK,
                   SUM(TOV)        AS TOV,
                   SUM(PLUS_MINUS) AS PLUS_MINUS,
                   SUM(FGM)        AS FGM,
                   SUM(FGA)        AS FGA,
                   SUM(FG3M)       AS FG3M,
                   SUM(FG3A)       AS FG3A,
                   SUM(FTM)        AS FTM,
                   SUM(FTA)        AS FTA
            FROM player_games
            WHERE SEASON = ? AND PLAYER_NAME = ?
            GROUP BY GAME_ID, GAME_DATE, TEAM_ABBREVIATION
            ORDER BY GAME_DATE
            """,
            [selected_szn, player],
        )
    
    # Extra columns we need for the charts (easy to read in pandas)
    games["FGMissed"] = games["FGA"] - games["FGM"]
    games["FG3Missed"] = games["FG3A"] - games["FG3M"]
    games["STL_BLK"] = games["STL"] + games["BLK"]

    # 5-game rolling averages -> columns named ROLLING_5G_FGA, ROLLING_5G_FGM, ...
    return add_rolling_average(games, ["FGA", "FGM", "FG3A", "FG3M", "STL_BLK"])


def get_player_ts_by_szn(player):
    player_id = get_player_id(player)
    
    league = query(
             """
             SELECT SEASON,
                    SUM(PTS) * 100.0 / NULLIF(2 * (SUM(FGA) + 0.44 * SUM(FTA)), 0) AS LEAGUE_TS
             FROM player_games
             WHERE SEASON <= ?
             GROUP BY SEASON
             ORDER BY SEASON
             """,
             [selected_szn],
             ).tail(10)

    mine = query(
             """
             SELECT SEASON,
                    COUNT(DISTINCT GAME_ID) AS Games,
                    SUM(PTS) * 100.0 / NULLIF(2 * (SUM(FGA) + 0.44 * SUM(FTA)), 0) AS PLAYER_TS
             FROM player_games
             WHERE PLAYER_ID = ? AND SEASON <= ?
             GROUP BY SEASON
             """,
            [player_id, selected_szn],
            )
    return league.merge(mine, on="SEASON", how="left")


def get_team_games(team):
    """One row per game for one team (the players' numbers added together)."""
    games = query("""
                  SELECT GAME_DATE,
                    MAX(WL)      AS WL,
                    SUM(PTS)     AS PTS,
                    SUM(FGM)     AS FGM,
                    SUM(FGA)     AS FGA,
                    SUM(FG3M)    AS FG3M,
                    SUM(FTM)     AS FTM,
                    SUM(FTA)     AS FTA,
                    SUM(FG3A)    AS FG3A,
                    SUM(STL)     AS STL,
                    SUM(BLK)     AS BLK
                  FROM player_games
                  WHERE SEASON = ? AND TEAM_ABBREVIATION = ?
                  GROUP BY GAME_ID, GAME_DATE
                  ORDER BY GAME_DATE
                  """,
                  [selected_szn, team],
                 )

    # Extra columns we need for the charts (easy to read in pandas)
    games["FGMissed"] = games["FGA"] - games["FGM"]
    games["FG3Missed"] = games["FG3A"] - games["FG3M"]
    games["STL_BLK"] = games["STL"] + games["BLK"]

    # 5-game rolling averages -> columns named ROLLING_5G_FGA, ROLLING_5G_FGM, ...
    return add_rolling_average(games, ["FGA", "FGM", "FG3A", "FG3M", "STL_BLK"])


def get_team_three_point_shooters(team):
    return query(
        """
        SELECT PLAYER_NAME AS Player,
               ROUND(AVG(FG3M), 1)              AS "3PM per game",
               ROUND(AVG(FG3A), 1)              AS "3PA per game",
               ROUND(AVG(FG3A) - AVG(FG3M), 1)  AS Missed
        FROM player_games
        WHERE SEASON = ? AND TEAM_ABBREVIATION = ?
        GROUP BY PLAYER_NAME
        HAVING COUNT(*) >= 10
        ORDER BY AVG(FG3M) DESC
        LIMIT 5
        """,
        [selected_szn, team],
    )


def get_team_defenders(team):
    return query(
        """
        SELECT PLAYER_NAME AS Player,
               ROUND(AVG(STL), 1)       AS Steals,
               ROUND(AVG(BLK), 1)       AS Blocks,
               ROUND(AVG(STL + BLK), 1) AS "Steals + Blocks"
        FROM player_games
        WHERE SEASON = ? AND TEAM_ABBREVIATION = ?
        GROUP BY PLAYER_NAME
        HAVING COUNT(*) >= 10
        ORDER BY AVG(STL + BLK) DESC
        LIMIT 5
        """,
        [selected_szn, team],
    )


def get_league_profile():
    profile = query(
        """
        SELECT t.*, o.OPP_PPG
        FROM team_season AS t
        LEFT JOIN team_opponent_points AS o
            ON t.SEASON = o.SEASON
            AND t.Team = o.Team
        WHERE t.SEASON = ?
        """,
        [selected_szn],
    )
    if not profile.empty:
        profile["NET_PPG"] = profile["PPG"] - profile["OPP_PPG"]
        profile["STOCKS"] = profile["STL"] + profile["BLK"]
    return profile


def get_league_summary(season):
    """League-wide numbers for ONE season. 
    Per team per game = total / (games x 2),
    because every game has two teams."""
    return query(
        """
        SELECT *
        FROM league_season
        WHERE SEASON = ?
        """,
        [season],
    )


def get_player_profile(season, min_games=8):
    profile = query(
        """
        SELECT p.*, d.DEF_RAT
        FROM player_season AS p
        LEFT JOIN player_def_rating AS d
            ON p.SEASON = d.SEASON
            AND p.PLAYER_ID = d.PLAYER_ID
        WHERE p.SEASON = ? AND p.Games >= ?
        """,
        [season, min_games],
    )
    if not profile.empty:
        profile["PRA"] = profile["PTS"] + profile["REB"] + profile["AST"]
        profile["STOCKS"] = profile["STL"] + profile["BLK"]
        doubles = get_player_double_stats_counts(season)
        profile = profile.merge(doubles, on="PLAYER_ID", how="left")
        profile[["DD", "TD"]] = profile[["DD", "TD"]].fillna(0).astype(int)

    profile.loc[profile["FGA"] < 30, "FG_PCT"] = None
    profile.loc[profile["FG3A"] < 30, "FG3_PCT"] = None
    profile.loc[profile["FTA"] < 15, "FT_PCT"] = None
    return profile


def get_player_double_stats_counts(season):
    """Count Double-Doubles (DD) and Triple-Doubles (TD) per player in one season."""
    return query(
        """
        WITH game_counts AS (
            SELECT PLAYER_ID,
                   (CASE WHEN PTS >= 10 THEN 1 ELSE 0 END
                  + CASE WHEN REB >= 10 THEN 1 ELSE 0 END
                  + CASE WHEN AST >= 10 THEN 1 ELSE 0 END
                  + CASE WHEN STL >= 10 THEN 1 ELSE 0 END
                  + CASE WHEN BLK >= 10 THEN 1 ELSE 0 END) AS tens
            FROM player_games
            WHERE SEASON = ?
        )
        SELECT PLAYER_ID,
               SUM(CASE WHEN tens >= 2 THEN 1 ELSE 0 END) AS DD,
               SUM(CASE WHEN tens >= 3 THEN 1 ELSE 0 END) AS TD
        FROM game_counts
        GROUP BY PLAYER_ID
        """,
        [season],
    )


def get_league_shot_types():
    return query("""
                SELECT SHOT_TYPE, SUM(FGA) AS FGA
                FROM team_shot_zones
                WHERE SEASON = ?
                GROUP BY SHOT_TYPE
                """,
                [selected_szn],
                )
    
    
def get_all_team_shot_types():
    return query("""
                SELECT TEAM_ABBREVIATION AS Team, SHOT_TYPE, SUM(FGA) AS FGA
                FROM team_shot_zones
                WHERE SEASON = ?
                GROUP BY TEAM_ABBREVIATION, SHOT_TYPE
                """,
                [selected_szn],
                )


def get_team_shot_types(team):
    return query("""
                SELECT SHOT_TYPE, SUM(FGA) AS FGA
                FROM team_shot_zones
                WHERE SEASON = ? AND TEAM_ABBREVIATION = ?
                GROUP BY SHOT_TYPE
                """,
                [selected_szn, team],
                )


def get_player_shot_types(player):
    return query("""
                 SELECT SHOT_TYPE, SUM(FGM) AS FGM, SUM(FGA) AS FGA
                 FROM player_shot_zones
                 WHERE SEASON = ? AND PLAYER_ID = ?
                 GROUP BY SHOT_TYPE
                 """,
                 [selected_szn, get_player_id(player)],
                )


# =====================================================================
# 3. HELPERS
# =====================================================================

def is_compact_layout():
    """True on phones, or when the link ends with ?compact=1 in pc testing."""
    if st.query_params.get("compact") == "1":
        return True
    try:
        agent = st.context.headers.get("User-Agent", "")
    except Exception:
        return False
    
    is_iphone = "iPhone" in agent
    is_android_phone = ("Android" in agent) and ("Mobile" in agent)

    return is_iphone or is_android_phone


def as_list(value):
    """None -> [],  "abc" -> ["abc"],  ["a", "b"] -> ["a", "b"]"""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def add_rolling_average(table, columns, window=5):
    """For each column, add a 5-game rolling average column named ROLLING_5G_<column>."""
    for column in columns:
        average = table[column].astype(float).rolling(window, min_periods=1).mean()
        table["ROLLING_5G_" + column] = average.round(2)
    return table


def team_logo_url(team):
    team_id = nba_teams.find_team_by_abbreviation(team)["id"]
    try:
        variant = "D" if st.context.theme.type == "dark" else "L"
    except Exception:
        variant = "D"
    return f"https://cdn.nba.com/logos/nba/{team_id}/global/{variant}/logo.svg"


def player_headshot_url(player=None, player_id=None):
    pid = player_id if player_id is not None else get_player_id(player)
    if pid is None or pd.isna(pid):
        return None
    return f"https://cdn.nba.com/headshots/nba/latest/260x190/{int(pid)}.png"


def nba_logo_url():
    return f"https://cdn.nba.com/logos/leagues/logo-nba.svg"


def team_rank(profile, column, team, higher_is_better=True):
    """Rank the team's stats compare with others, taken from the profile table."""
    
    ranks = profile[column].rank(ascending=not higher_is_better, method="min")
    return int(ranks[profile["Team"] == team].iloc[0])


def player_rank(profile, column, player, higher_is_better=True):
    """Rank the player's stats compare with others, taken from the profile table."""
    
    ranked = profile.dropna(subset=[column]).copy()
    ranked["rank"] = ranked[column].rank(ascending=not higher_is_better, method="min")
    row = ranked[ranked["Player"] == player]
    if row.empty:
        return None, len(ranked)
    return int(row["rank"].iloc[0]), len(ranked)


def profile_value(profile, team, column):
    """The value of one stat for one team, taken from the profile table."""
    
    return profile.loc[profile["Team"] == team, column].iloc[0]


def _card_key(prefix, text):
    slug = "".join(ch if ch.isalnum() else "_" for ch in str(text))
    return f"kpi_card_{prefix}_{slug}"


def team_metric_rank(box, label, value, rank_column, profile, team, higher_is_better=True):
    """A Streamlit metric card with 'Rank X of 30' written under it."""
    rank = team_rank(profile, rank_column, team, higher_is_better)
    with box.container(key=_card_key(f"team_{rank_column}", label)):
        st.metric(label, value)
        st.caption(f"Rank {rank} of {len(profile)}")
    
    
def player_metric_rank(box, label, value, rank_column, profile, player, higher_is_better=True):
    """A Streamlit metric card with 'Rank X of N' written under it."""
    rank, total = player_rank(profile, rank_column, player, higher_is_better)
    with box.container(key=_card_key(f"player_{rank_column}", label)):
        st.metric(label, value)
        if rank is not None:
            st.caption(f"Rank {rank} of {total}")
        elif player not in profile["Player"].values:
            st.caption(f"Rank unavailable (>=8 game required)")
        else:
            st.caption(f"Not enough attempts")


def shot_shares(table):
    """Turns a table (SHOT_TYPE, FGA) into {shot type: % of all shots}."""
    
    total = table["FGA"].sum()
    shares = {shot_type: 0.0 for shot_type in SHOT_TYPES}
    for _, row in table.iterrows():
        shares[row["SHOT_TYPE"]] = row["FGA"] / total * 100 if total else 0.0
    return shares


def get_previous_season():
    """The season before the selected one, or None for the oldest season."""
    
    seasons = get_season_list()
    position = seasons.index(selected_szn)
    return seasons[position + 1] if position + 1 < len(seasons) else None


def award_players(min_mpg=15):
    """All players who play enough minutes per game to be on an award chart."""
    
    players = get_player_profile(selected_szn)
    return players[players["MPG"] >= min_mpg]


def qualified_players(table):
    """Players with enough games and minutes in one season."""
    
    if table.empty:
        return table
    min_games = max(5, int(0.5 * table["Games"].max()))
    # min_games = 5
    return table[(table["Games"] >= min_games) & (table["MPG"] >= 12)]


def get_movers(previous_season):
    now = qualified_players(get_player_profile(selected_szn)).copy()
    before = qualified_players(get_player_profile(previous_season))
 
    last_season = before.drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")["PRA_PG"]
    now["Before"] = now["PLAYER_ID"].map(last_season)
 
    now = now.dropna(subset=["PRA_PG", "Before"])     # players with no number last season are left out
    now["Change"] = now["PRA_PG"] - now["Before"]
    return now


def add_quadrant_background(
    fig, df, x_col, y_col, invert_x=False, invert_y=False, show=True,
    pad=0.08, x_mid=None, y_mid=None, x_bounds=None, y_bounds=None,
):
    """Colors the four corners by position: right = higher X, top = higher Y.
    The colors are drawn in data coordinates, so they stay correct when an axis is flipped."""
    
    if not show or df.empty:
        return

    x_med = df[x_col].median() if x_mid is None else x_mid
    y_med = df[y_col].median() if y_mid is None else y_mid
    if x_bounds is not None:
        x_lo, x_hi = x_bounds
    else:
        x_min, x_max = df[x_col].min(), df[x_col].max()
        x_pad = (x_max - x_min) * pad if x_max != x_min else 1.0
        x_lo, x_hi = x_min - x_pad, x_max + x_pad

    if y_bounds is not None:
        y_lo, y_hi = y_bounds
    else:
        y_min, y_max = df[y_col].min(), df[y_col].max()
        y_pad = (y_max - y_min) * pad if y_max != y_min else 1.0
        y_lo, y_hi = y_min - y_pad, y_max + y_pad

    x_right  = (x_lo, x_med) if invert_x else (x_med, x_hi)
    x_left   = (x_med, x_hi) if invert_x else (x_lo, x_med)
    y_top    = (y_lo, y_med) if invert_y else (y_med, y_hi)
    y_bottom = (y_med, y_hi) if invert_y else (y_lo, y_med)

    corners = [
        (*x_left,  *y_top,    "rgba(255, 193, 7, 0.10)"),  # topleft 
        (*x_right, *y_top,    "rgba(46, 160, 67, 0.10)"),  # top right
        (*x_left,  *y_bottom, "rgba(220, 53, 69, 0.10)"),  # bottom left
        (*x_right, *y_bottom, "rgba(13, 110, 253, 0.10)"), # bottom right
    ]
    for x0, x1, y0, y1, color in corners:
        fig.add_shape(type="rect", xref="x", yref="y",
                      x0=x0, x1=x1, y0=y0, y1=y1,
                      fillcolor=color, line_width=0, layer="below")

    fig.add_vline(x=x_med, line_dash="dash", line_color="#e0606e", line_width=1.5)
    fig.add_hline(y=y_med, line_dash="dash", line_color="#8b7fd6", line_width=1.5)


def quadrant_labels(x_label, y_label, x_higher, y_higher):
    """Build corner text dict for quadrant_chart from axis labels and direction."""
    x_top, x_bot = ("Higher", "Lower") if x_higher else ("Lower", "Higher")
    y_top, y_bot = ("higher", "lower") if y_higher else ("lower", "higher")
    return {
        "top_right":    f"{x_top} {x_label}, {y_top} {y_label}",
        "top_left":     f"{x_bot} {x_label}, {y_top} {y_label}",
        "bottom_right": f"{x_top} {x_label}, {y_bot} {y_label}",
        "bottom_left":  f"{x_bot} {x_label}, {y_bot} {y_label}",
    }


# =====================================================================
# 4. CHARTS
# Each function receives data and returns a plotly figure.
# =====================================================================

def stack_chart(df, x_col, stack_cols, names=None, colors=None,
                line_col=None, line_name=None, line_colors=None,
                y_title=None, barmode="stack", height=550):
    """
    Stacked bars (one segment per column) with optional lines on top.

    x_col        column for the x axis, e.g. "GAME_DATE"
    stack_cols   columns to stack, bottom to top, e.g. ["FGM", "FGMissed"]
    names        legend names for the bars (same order as stack_cols)
    colors       colors for the bars
    line_col     columns drawn as lines, e.g. ["ROLLING_5G_FGA"]
    line_name    legend names for the lines (same order as line_col)
    line_colors  colors for the lines
    """
    
    stack_cols = as_list(stack_cols)
    line_cols = as_list(line_col)
    names = as_list(names) or stack_cols
    line_names = as_list(line_name) or line_cols
    colors = colors or [GREEN, GRAY, BLUE, GOLD]
    line_colors = line_colors or [LINE_RED, LINE_GREEN, "#B388FF"]

    # Rename the columns to the legend names, so plotly uses them as the legend text
    data = df[[x_col] + stack_cols].rename(columns=dict(zip(stack_cols, names)))

    fig = px.bar(data, x=x_col, y=names, color_discrete_sequence=colors,
                 labels={"value": y_title or "", "variable": "", x_col: ""})
    fig.update_traces(opacity=0.75)   # do this BEFORE adding lines, so lines stay solid

    for i, (column, label) in enumerate(zip(line_cols, line_names)):
        fig.add_scatter(x=df[x_col], y=df[column], mode="lines", name=label,
                        line=dict(width=3, color=line_colors[i % len(line_colors)]))

    fig.update_layout(barmode=barmode, height=height, hovermode="x unified",
                      legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"))
    return fig



def ts_chart(df, name, height=450):
    fig = go.Figure()

    fig.add_scatter(x=df["SEASON"], y=df["LEAGUE_TS"], mode="lines",
                    name="League average",
                    line=dict(width=2, color="#9AA0A6", dash="dash"),
                    hovertemplate="League: %{y:.1f}%<extra></extra>")

    fig.add_scatter(x=df["SEASON"], y=df["PLAYER_TS"], mode="lines+markers",
                    name=name, line=dict(width=2.5, color=RED), marker=dict(size=10),
                    customdata=df["Games"],
                    hovertemplate="%{fullData.name}: %{y:.1f}% (%{customdata} games)<extra></extra>")

    fig.update_xaxes(type="category")       # make the season year as 'text' not 'date'
    fig.update_layout(height=height, yaxis_title="True shooting %",
                      hovermode="x unified",
                      legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"))
    return fig



def quadrant_chart(df, x_col, y_col, 
                   label_col, 
                   kind="team", 
                   id_col="PLAYER_ID",
                   highlight=None, 
                   show_images=None, 
                   show_labels=True,
                   x_title=None, y_title=None, quadrant_labels=None,
                   split="mean", 
                   invert_x=False, invert_y=False,
                   hover_cols=None, hover_others=True,
                   show_trendline=False,
                   height=500):
    """
    Scatter plot split into 4 quadrants by two dashed lines. One dot = one team or one player.

    kind          "team" or "player"
    label_col     column with the names (shown on hover and next to the dots)
    id_col        player only: column with PLAYER_ID. If the table has it, the headshot link is
                  built from it (fast). If not, the headshot is looked up from the player's name.
    highlight     name (or list of names) shown in red; the other dots fade
    show_images   True/False. Default True: team logos for kind="team", player headshots
                  for kind="player". Use False when there are many dots (headshots overlap).
    show_labels   write the names next to the dots (ignored while every dot is an image)
    quadrant_labels  dict with keys top_right, top_left, bottom_right, bottom_left
    split         "mean" or "median": where the dashed lines go
    invert_x/y    True if a LOWER number is better on that axis
    hover_cols    extra columns to show on hover, e.g. ["Team", "Games"]
    """
    if kind not in ("team", "player"):
        raise ValueError("kind must be 'team' or 'player'")

    highlight = as_list(highlight)
    hover_cols = as_list(hover_cols)
    x_title = x_title or x_col
    y_title = y_title or y_col

    # ---- 1. Should images (logos / headshots) be drawn? -------------
    if show_images is None:
        show_images = True                      # team -> logos, player -> headshots
    has_id_column = id_col is not None and id_col in df.columns

    has_highlight = len(highlight) > 0
    images_for_all = show_images and not has_highlight    # e.g. league page: every dot is a logo

    # ---- 2. Where do the dashed lines go? ---------------------------
    if split == "median":
        x_line, y_line = df[x_col].median(), df[y_col].median()
    else:
        x_line, y_line = df[x_col].mean(), df[y_col].mean()

    # ---- 3. Split the rows: highlighted vs the others ---------------
    is_highlighted = df[label_col].isin(highlight)
    others = df[~is_highlighted]
    picked = df[is_highlighted]

    # Text shown when you hover: name, x, y, and the extra columns
    hover = (df[label_col].astype(str)
             + "<br>" + x_title + ": " + df[x_col].map("{:.1f}".format)
             + "<br>" + y_title + ": " + df[y_col].map("{:.1f}".format))
    for column in hover_cols:
        if df[column].dtype.kind == "f":
            values = df[column].map("{:.1f}".format)
        else:
            values = df[column].astype(str)
        hover = hover + "<br>" + column + ": " + values

    fig = go.Figure()

    # ---- 4. Draw the dots -------------------------------------------
    # The other dots. When every dot is an image they are invisible
    # (they only make hovering work). Otherwise they are gray, and faded
    # when something is highlighted.
    write_names = show_labels and not images_for_all
    if images_for_all:
        dot_size, dot_opacity = 28, 0
    elif has_highlight:
        dot_size, dot_opacity = 10, 0.25
    else:
        dot_size, dot_opacity = 10, 0.95

    fig.add_scatter(
        x=others[x_col], y=others[y_col],
        mode="markers+text" if write_names else "markers",
        text=others[label_col] if write_names else None,
        textposition="top center",
        textfont=dict(color="rgba(250,250,250,0.35)" if has_highlight else "rgba(250,250,250,0.95)"),
        hovertext=hover[~is_highlighted], hoverinfo="text" if hover_others else "skip",
        marker=dict(size=dot_size, color="#9AA0A6", opacity=dot_opacity),
        showlegend=has_highlight,
        name="Others",
    )

    # The highlighted dot(s): a red dot with the name, or invisible when an image replaces it
    if not picked.empty:
        fig.add_scatter(
            x=picked[x_col], y=picked[y_col],
            mode="markers" if show_images else "markers+text",
            text=None if show_images else picked[label_col],
            textposition="top center",
            hovertext=hover[is_highlighted], hoverinfo="text",
            marker=dict(size=35 if show_images else 20, color=RED,
                        opacity=0 if show_images else 0.95),
            name=", ".join(highlight),
        )

    # ---- 5. Draw the images, and set the axis limits ----------------
    x_min, x_max = df[x_col].min(), df[x_col].max()
    y_min, y_max = df[y_col].min(), df[y_col].max()
    axis_pad = 0.10 if write_names else 0.08
    x_pad = (x_max - x_min) * axis_pad if x_max != x_min else 1.0
    y_pad = (y_max - y_min) * axis_pad if y_max != y_min else 1.0
    x_limits = [x_min - x_pad, x_max + x_pad]
    y_limits = [y_min - y_pad, y_max + y_pad]
    if invert_x:
        x_limits.reverse()                  # reversed axis = lower is better
    if invert_y:
        y_limits.reverse()
    fig.update_xaxes(range=x_limits)
    fig.update_yaxes(range=y_limits)

    view_x_span = abs(x_limits[1] - x_limits[0])
    view_y_span = abs(y_limits[1] - y_limits[0])
    view_scale = 1.0 + 2 * axis_pad

    if show_images:

        size = 0.11 if has_highlight else 0.075     # bigger image for a single highlighted item
        image_rows = picked if has_highlight else df
        no_image_x, no_image_y = [], []             # dots without a picture

        for _, row in image_rows.iterrows():
            if kind == "team":
                url = team_logo_url(row[label_col])
            elif has_id_column:                     # player, PLAYER_ID is in the table
                url = player_headshot_url(player_id=row[id_col])
            else:                                   # player, look the ID up from the name
                url = player_headshot_url(row[label_col])

            if url is None:                         # no picture found: keep a visible dot
                no_image_x.append(row[x_col])
                no_image_y.append(row[y_col])
                continue
            fig.add_layout_image(dict(
                source=url, xref="x", yref="y",
                x=row[x_col], y=row[y_col],
                sizex=(view_x_span / view_scale) * size,
                sizey=(view_y_span / view_scale) * size,
                xanchor="center", yanchor="middle",
                opacity=1.0, layer="above",
            ))

        if no_image_x:
            fig.add_scatter(x=no_image_x, y=no_image_y, mode="markers",
                            marker=dict(size=10, color="#9AA0A6"),
                            showlegend=False, hoverinfo="skip")

    # ---- 6. Dividing lines and corner texts -------------------------
    fig.add_vline(x=x_line, line_dash="dash", line_color=RED, opacity=0.35)
    fig.add_hline(y=y_line, line_dash="dash", line_color=RED, opacity=0.35)

    # Where each corner text goes: (x, y, horizontal anchor, vertical anchor)
    corners = {
        "top_right":    (0.99, 0.99, "right", "top"),
        "top_left":     (0.01, 0.99, "left",  "top"),
        "bottom_right": (0.99, 0.01, "right", "bottom"),
        "bottom_left":  (0.01, 0.01, "left",  "bottom"),
    }
    for key, text in (quadrant_labels or {}).items():
        x, y, x_anchor, y_anchor = corners[key]
        fig.add_annotation(xref="paper", yref="paper", x=x, y=y, text=text,
                           showarrow=False, xanchor=x_anchor, yanchor=y_anchor,
                           opacity=0.6)

    # ---- 7. Layout --------------------------------------------------
    if show_trendline and len(df) >= 3:
        xv = df[x_col].astype(float).to_numpy()
        yv = df[y_col].astype(float).to_numpy()
        if np.std(xv) > 0 and np.std(yv) > 0:
            slope, intercept = np.polyfit(xv, yv, 1)
            r = float(np.corrcoef(xv, yv)[0, 1])
            x_pts = np.array([xv.min(), xv.max()])
            fig.add_scatter(
                x=x_pts,
                y=slope * x_pts + intercept,
                mode="lines",
                name=f"Trendline (r = {r:+.2f}, R² = {r ** 2:.2f})",
                line=dict(color="rgba(237, 191, 83, 0.5)", width=2.5, dash="dot"),
                hoverinfo="skip",
            )

    fig.update_layout(height=height,
                      margin=dict(l=5, r=5, t=20, b=40),
                      xaxis_title=x_title, 
                      yaxis_title=y_title,
                      legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"))
    
    add_quadrant_background(
        fig, df, x_col, y_col,
        invert_x=invert_x, invert_y=invert_y,
        pad=axis_pad, x_mid=x_line, y_mid=y_line,
        x_bounds=(min(x_limits), max(x_limits)),
        y_bounds=(min(y_limits), max(y_limits)),
    )
    
    return fig



def get_trendline_summary(df, x_col, y_col, label_col, invert_y=False, top_n=3):
    """Return correlation (r, r2) and top_n overperformers relative to the linear trendline."""
    if len(df) < 3:
        return None
    xv = df[x_col].astype(float).to_numpy()
    yv = df[y_col].astype(float).to_numpy()
    if np.std(xv) == 0 or np.std(yv) == 0:
        return None

    slope, intercept = np.polyfit(xv, yv, 1)
    r = float(np.corrcoef(xv, yv)[0, 1])
    pred = slope * xv + intercept
    residual = (pred - yv) if invert_y else (yv - pred)

    out = df[[label_col]].copy()
    out["RESIDUAL"] = residual
    top = out.nlargest(top_n, "RESIDUAL")
    outliers = [f"{row[label_col]} ({row['RESIDUAL']:+.1f})" for _, row in top.iterrows()]
    return r, r ** 2, outliers


def radar_chart(df, metrics, label_col, team, height=450):
    is_selected = df[label_col] == team
    n_teams = len(df)

    labels, scores, values, ranks = [], [], [], []
    for column, label, higher_is_better in metrics:
        score = df[column].rank(pct=True, ascending=higher_is_better) * 100     # league score
        rank = df[column].rank(ascending=not higher_is_better, method="min")

        labels.append(label)
        scores.append(score[is_selected].iloc[0])
        values.append(df.loc[is_selected, column].iloc[0])
        ranks.append(int(rank[is_selected].iloc[0]))

    labels = labels + labels[:1]
    scores = scores + scores[:1]
    details = list(zip(values + values[:1], ranks + ranks[:1]))

    fig = go.Figure()
    fig.add_scatterpolar(r=[50] * len(labels), theta=labels, mode="lines",
                         name="League median", hoverinfo="skip",
                         line=dict(color="#9AA0A6", dash="dash"))
    fig.add_scatterpolar(r=scores, theta=labels, fill="toself", name=team,
                         line=dict(color="rgba(255,75,75,0.9)"),
                         fillcolor="rgba(255,75,75,0.3)",
                         customdata=details,
                         hovertemplate="%{theta}<br>Value: %{customdata[0]:.1f}"
                                       "<br>Rank: %{customdata[1]} of " + str(n_teams)
                                       + "<extra></extra>")
    fig.update_layout(
        height=height,
        margin=dict(l=40, r=40, t=20, b=20),    # room so the labels are not cut off
        polar=dict(bgcolor="rgba(0,0,0,0)",
                   radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100],
                                   showticklabels=False)),
        legend=dict(orientation="h", y=-0.1, bgcolor="rgba(0,0,0,0)"),
    )
    return fig



def player_bar_chart(df, x_cols, colors=None, total_col=None, total_label="",
                     height=350):
    """
    Horizontal stacked bars, one bar per player.

    x_cols       columns to stack, e.g. ["3PM per game", "Missed"]
    total_col    optional column written as text at the end of each bar
    total_label  text after that number, e.g. "3PA"
    """
    
    colors = colors or [GREEN, GRAY]

    fig = go.Figure()
    for i, column in enumerate(x_cols):
        fig.add_bar(y=df["Player"], x=df[column], name=column, orientation="h",
                    marker_color=colors[i % len(colors)])

    if total_col:
        fig.add_scatter(x=df[total_col], y=df["Player"], mode="text",
                        text=[f"{value:.1f} {total_label}" for value in df[total_col]],
                        textposition="middle right", showlegend=False, hoverinfo="skip")
        fig.update_xaxes(range=[0, df[total_col].max() * 1.45])     # room for the text

    fig.update_layout(barmode="stack", height=height,
                      yaxis=dict(autorange="reversed"),         # best player on the top
                      legend=dict(orientation="h", y=1.2, bgcolor="rgba(0,0,0,0)"),
                      margin=dict(t=10, b=10, l=10, r=10))
    return fig



def shot_type_chart(rows, use_logos, row_height=60):
    """100% horizontal stacked bar. rows = {row label: {shot type: percent}}."""
    
    labels = list(rows.keys())
    n = len(labels)
    def row_logo(label): 
        if label in TEAM_NAMES:
            return team_logo_url(label)
        if label == "League":
            return nba_logo_url()
        return None

    has_logos = [use_logos and row_logo(label) is not None for label in labels]
    
    fig = go.Figure()
    for shot_type, color in zip(SHOT_TYPES, SHOT_COLORS):
        values = [rows[label][shot_type] for label in labels]
        fig.add_bar(y=labels, x=values, 
                    name=shot_type, 
                    orientation="h",
                    marker_color=color,
                    text=[f"{v:.0f}%" if v >= 4 else "" for v in values],
                    textposition="inside", 
                    insidetextanchor="middle",
                    hovertemplate="%{y}<br>" + shot_type + ": %{x:.1f}%<extra></extra>"
                    )
        
    total_height = 90 + row_height * len(labels)
    top_margin, bottom_margin = 45, 30
    plot_height = max(1, total_height - top_margin - bottom_margin)
    legend_y = 1.0 + 6 / plot_height

    fig.update_layout(barmode="stack", 
                      height=total_height,
                      bargap=0.15,
                      xaxis=dict(range=[0, 100], ticksuffix="%"),
                      yaxis=dict(type="category", range=[n - 0.5, -0.5],
                                 showticklabels= not any(has_logos)),
                      legend=dict(orientation="h",
                                  xanchor="left", x=0,
                                  yanchor="bottom", y=legend_y,
                                  bgcolor="rgba(0,0,0,0)"),
                      margin=dict(t=top_margin, b=bottom_margin, l=60, r=10),
                      )   
    
    for i, label in enumerate(labels):
        if has_logos[i]:
            fig.add_layout_image(dict(
                source=row_logo(label),
                xref="paper", yref="paper",
                x=-0.005, xanchor="right",
                y=1 - (i + 0.5) / n, yanchor="middle",
                sizex=0.035, sizey=0.85 / n,
                layer="above",
            ))
            
    return fig


def render_player_shot_dots(table):
    """Render a 5-zone vertical dot counting chart"""
    zone_stats = {z: (0, 0) for z in SHOT_TYPES}
    for _, row in table.iterrows():
        shot_type = row["SHOT_TYPE"]
        if shot_type in zone_stats:
            zone_stats[shot_type] = (
                int(round(row["FGM"] or 0)),
                int(round(row["FGA"] or 0)),
            )

    max_fgm = max((fgm for fgm, _ in zone_stats.values()), default=0)
    # dots_per_col = 10
    if max_fgm <= 60:
        dots_per_col = 10
    elif max_fgm <= 150:
        dots_per_col = 15
    else:
        dots_per_col = 20

    max_cols = max(1, max(math.ceil(fgm / dots_per_col) for fgm, _ in zone_stats.values()))
    if max_cols <= 5:
        dot_px, gap_px = 11, 3
    elif max_cols <= 8:
        dot_px, gap_px = 9, 3
    elif max_cols <= 12:
        dot_px, gap_px = 7, 2
    elif max_cols <= 18:
        dot_px, gap_px = 6, 2
    else:
        dot_px, gap_px = 5, 2

    bottom_pad = 3
    plot_h = dots_per_col * dot_px + (dots_per_col - 1) * gap_px + bottom_pad + 8
    zone_min_w = max(115, max_cols * (dot_px + gap_px) + 22)

    ticks = list(range(0, dots_per_col + 1, 5))
    tick_positions = []
    for t in ticks:
        if t == 0:
            y_px = float(bottom_pad)
        else:
            y_px = bottom_pad + t * dot_px + (t - 1) * gap_px + gap_px / 2.0
        tick_positions.append((t, y_px))

    axis_labels_html = "".join(
        f'<span class="zdc-tick-label" style="bottom:{y_px:.1f}px;">{t}</span>'
        for t, y_px in tick_positions
    )
    guide_lines_html = "".join(
        f'<div class="zdc-guide" style="bottom:{y_px:.1f}px;"></div>'
        for t, y_px in tick_positions if t > 0
    )

    zone_cols_html = []
    footer_cols_html = ['<div class="zdc-axis-footer"></div>']

    for idx, (shot_type, color) in enumerate(zip(SHOT_TYPES, SHOT_COLORS)):
        fgm, fga = zone_stats[shot_type]
        fg_pct = f"{(fgm / fga * 100):.1f}%" if fga > 0 else "—"
        tooltip = html.escape(f"{shot_type}: {fgm} FGM / {fga} FGA ({fg_pct})")

        lines_html = []
        remaining = fgm
        while remaining > 0:
            cnt = min(dots_per_col, remaining)
            dots_html = f'<span class="zdc-dot" style="background:{color};"></span>' * cnt
            lines_html.append(f'<div class="zdc-line">{dots_html}</div>')
            remaining -= cnt

        stack_inner = "".join(lines_html)
        divider_cls = "" if idx == len(SHOT_TYPES) - 1 else " zdc-sep"

        zone_cols_html.append(
            f'<div class="zdc-zone-plot{divider_cls}" title="{tooltip}">'
            f'{guide_lines_html}'
            f'<div class="zdc-lines">{stack_inner}</div>'
            f'</div>'
        )
        attempt_txt = f"{fgm}/{fga} · {fg_pct}" if fga > 0 else "0 attempts"
        footer_cols_html.append(
            f'<div class="zdc-zone-footer{divider_cls}">'
            f'<div class="zdc-zone-name"><span class="zdc-swatch" style="background:{color};"></span>{html.escape(shot_type)}</div>'
            f'<div class="zdc-zone-count">{fgm}</div>'
            f'<div class="zdc-zone-sub">{attempt_txt}</div>'
            f'</div>'
        )

    chart_html = f"""
    <style>
    .zdc-wrap {{
        overflow-x: auto;
        padding: 12px 14px 10px 8px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        background: rgba(128, 128, 128, 0.04);
    }}
    .zdc-grid {{
        display: grid;
        grid-template-columns: 30px repeat(5, minmax({zone_min_w}px, 1fr));
        align-items: end;
    }}
    .zdc-axis-plot {{
        position: relative;
        height: {plot_h}px;
        box-sizing: border-box;
        border-bottom: 1px solid rgba(128, 128, 128, 0.38);
        border-right: 1px solid rgba(128, 128, 128, 0.28);
    }}
    .zdc-tick-label {{
        position: absolute;
        right: 6px;
        transform: translateY(50%);
        font-size: 0.70rem;
        opacity: 0.60;
        font-variant-numeric: tabular-nums;
        line-height: 1;
    }}
    .zdc-zone-plot {{
        position: relative;
        height: {plot_h}px;
        display: flex;
        justify-content: center;
        align-items: flex-end;
        padding: 0 8px {bottom_pad}px 8px;
        box-sizing: border-box;
        border-bottom: 1px solid rgba(128, 128, 128, 0.38);
    }}
    .zdc-sep {{
        border-right: 1px solid rgba(128, 128, 128, 0.22);
    }}
    .zdc-guide {{
        position: absolute;
        left: 0;
        right: 0;
        border-top: 1px dashed rgba(128, 128, 128, 0.20);
        pointer-events: none;
    }}
    .zdc-lines {{
        display: flex;
        flex-direction: row;
        align-items: flex-end;
        gap: {gap_px}px;
        position: relative;
        z-index: 2;
    }}
    .zdc-line {{
        display: flex;
        flex-direction: column-reverse;
        gap: {gap_px}px;
    }}
    .zdc-dot {{
        width: {dot_px}px;
        height: {dot_px}px;
        border-radius: 50%;
        display: block;
    }}
    .zdc-zone-footer {{
        text-align: center;
        padding: 8px 6px 2px 6px;
    }}
    .zdc-zone-name {{
        font-size: 0.78rem;
        opacity: 0.85;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 5px;
        white-space: nowrap;
    }}
    .zdc-swatch {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }}
    .zdc-zone-count {{
        font-size: 1.25rem;
        font-weight: 700;
        line-height: 1.2;
        margin-top: 2px;
        font-variant-numeric: tabular-nums;
    }}
    .zdc-zone-sub {{
        font-size: 0.72rem;
        opacity: 0.60;
        font-variant-numeric: tabular-nums;
    }}
    </style>
    <div class="zdc-wrap">
        <div class="zdc-grid">
            <div class="zdc-axis-plot">{axis_labels_html}</div>
            {"".join(zone_cols_html)}
            {"".join(footer_cols_html)}
        </div>
    </div>
    """
    st.html(chart_html)


def archetype_map_chart(df, pc1_title, pc2_title, highlight_team="All teams", show_names=False, height=550):
    """2D PCA scatter plot colored by K-Means playstyle archetype."""
    hover = (
        df["Player"].astype(str) + " (" + df["Team"].astype(str) + ")"
        + "<br>Archetype: " + df["Archetype"].astype(str)
        + "<br>PPG: " + df["PPG"].map("{:.1f}".format)
        + " | RPG: " + df["REB_PG"].map("{:.1f}".format)
        + " | APG: " + df["AST_PG"].map("{:.1f}".format)
        + "<br>TS%: " + df["TS_PCT"].map("{:.1f}%".format)
        + " | 3PA%: " + df["FG3A_RATE"].map("{:.1f}%".format)
    )
    if "RIM_SHARE" in df.columns and df["RIM_SHARE"].notna().all():
        hover = hover + " | Rim%: " + df["RIM_SHARE"].map("{:.1f}%".format)

    palette = ["#27D547", "#75AAE3", "#EDBF53", "#FF4B4B", "#B388FF", "#FF8A65", "#4DD0E1", "#AED581"]
    fig = go.Figure()

    has_team_filter = highlight_team and highlight_team != "All teams"
    if has_team_filter:
        others = df[df["Team"] != highlight_team]
        fig.add_scatter(
            x=others["PC1"], y=others["PC2"],
            mode="markers",
            name="Other teams",
            hovertext=hover[df["Team"] != highlight_team],
            hoverinfo="text",
            marker=dict(size=8, color="#9AA0A6", opacity=0.2),
        )
        plot_df = df[df["Team"] == highlight_team]
        plot_hover = hover[df["Team"] == highlight_team]
        marker_size = 13
        show_text = True
    else:
        plot_df = df
        plot_hover = hover
        marker_size = 10
        show_text = show_names

    for i, archetype in enumerate(sorted(df["Archetype"].unique())):
        sub = plot_df[plot_df["Archetype"] == archetype]
        if sub.empty:
            continue
        fig.add_scatter(
            x=sub["PC1"], y=sub["PC2"],
            mode="markers+text" if show_text else "markers",
            text=sub["Player"] if show_text else None,
            textposition="top center",
            name=archetype,
            hovertext=plot_hover.loc[sub.index],
            hoverinfo="text",
            marker=dict(size=marker_size, color=palette[i % len(palette)], opacity=0.9),
        )

    fig.update_layout(
        height=height,
        xaxis_title=pc1_title,
        yaxis_title=pc2_title,
        legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=30, b=30),
    )
    return fig



def kalshi_wins_chart(team_df, target_total_games, is_completed, is_up, height=380):
    """Kalshi-style step-line forecast chart of projected season total wins."""
    line_color = GREEN if is_up else RED
    fill_color = "rgba(39, 213, 71, 0.12)" if is_up else "rgba(255, 75, 75, 0.12)"

    hover = (
        pd.to_datetime(team_df["GAME_DATE"]).dt.strftime("%Y-%m-%d")
        + " (Game " + team_df["GAME_NUM"].astype(str) + ")"
        + "<br><b>Forecast: " + team_df["FORECAST_WINS"].map("{:.1f}".format) + " wins</b>"
        + "<br>Record: " + team_df["WINS_SO_FAR"].astype(str) + "-" + team_df["LOSSES_SO_FAR"].astype(str)
        + "<br>Result: " + team_df["WL"].astype(str) + " vs " + team_df["OPP_TEAM"].astype(str)
        + " (" + team_df["MARGIN"].map("{:+.0f}".format) + ")"
    )

    fig = go.Figure()
    fig.add_scatter(
        x=team_df["GAME_DATE"],
        y=team_df["FORECAST_WINS"],
        mode="lines",
        line=dict(width=2.5, color=line_color, shape="hv"),
        fill="tozeroy",
        fillcolor=fill_color,
        hovertext=hover,
        hovertemplate="%{hovertext}<extra></extra>",
        name="Forecast wins",
        showlegend=False,
    )

    last_row = team_df.iloc[-1:]
    fig.add_scatter(
        x=last_row["GAME_DATE"],
        y=last_row["FORECAST_WINS"],
        mode="markers",
        marker=dict(size=9, color=line_color, line=dict(width=2, color="white")),
        hoverinfo="skip",
        showlegend=False,
    )

    mid_line = target_total_games / 2.0
    fig.add_hline(
        y=mid_line,
        line_dash="dot",
        line_color="#9AA0A6",
        opacity=0.45,
        annotation_text=f".500 ({mid_line:.0f} W)",
        annotation_position="top left",
    )

    y_vals = [team_df["FORECAST_WINS"].min(), team_df["FORECAST_WINS"].max(), mid_line]
    if is_completed:
        actual_wins = int(team_df["TOTAL_WINS"].iloc[0])
        y_vals.append(actual_wins)
        fig.add_hline(
            y=actual_wins,
            line_dash="dash",
            line_color="#E8EAED",
            opacity=0.65,
            annotation_text=f"Actual: {actual_wins} W",
            annotation_position="bottom right",
        )

    y_lo = max(0, min(y_vals) - 4)
    y_hi = min(target_total_games, max(y_vals) + 4)

    fig.update_layout(
        height=height,
        yaxis_title="Projected Total Wins",
        yaxis=dict(range=[y_lo, y_hi]),
        hovermode="x",
        margin=dict(l=10, r=10, t=20, b=20),
    )
    return fig



def matchup_probability_bar(team, opponent, prob_team, height=95):
    """Horizontal 100% split bar showing predicted win probability for Team vs Opponent."""
    pct_a = prob_team * 100.0
    pct_b = (1.0 - prob_team) * 100.0
    team_color = GREEN if prob_team >= 0.5 else RED
    opp_color = "#495057"

    fig = go.Figure()
    fig.add_bar(
        y=["Win Odds"], x=[pct_a], name=team, orientation="h",
        marker_color=team_color,
        text=[f"{team} {pct_a:.0f}%"] if pct_a >= 15 else [""],
        textposition="inside", insidetextanchor="middle",
        hovertemplate=f"{team}: {pct_a:.1f}%<extra></extra>",
    )
    fig.add_bar(
        y=["Win Odds"], x=[pct_b], name=opponent, orientation="h",
        marker_color=opp_color,
        text=[f"{opponent} {pct_b:.0f}%"] if pct_b >= 15 else [""],
        textposition="inside", insidetextanchor="middle",
        hovertemplate=f"{opponent}: {pct_b:.1f}%<extra></extra>",
    )
    fig.update_layout(
        barmode="stack",
        height=height,
        xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False),
        showlegend=False,
        margin=dict(l=5, r=5, t=10, b=10),
    )
    return fig



def show_chart(fig, shrink=True):
    """Draw a plotly chart at the full width of its column."""
    
    config = {"responsive": True,}
    if COMPACT:
        fig.update_xaxes(fixedrange=True)
        fig.update_yaxes(fixedrange=True)
        fig.update_layout(font=dict(size=11), 
                          legend=dict(font=dict(size=9),
                          orientation="h",
                          yanchor="bottom",
                          y=1.04,
                          xanchor="center",
                          x=0.5,
                          bgcolor="rgba(0,0,0,0)",
                        ),
                        margin=dict(l=15, r=15, t=45, b=25))
        if shrink:
            fig.update_layout(height=min(fig.layout.height or 450, 420))
        config = {"displayModeBar": False} 
    st.plotly_chart(fig, width= 'stretch', config=config)


# =====================================================================
# 5. PAGE PARTS
# Each function draws one part of a page.
# =====================================================================

# =================================
# ---------- League page ----------
# =================================

def apply_leader_qualifiers(df):
    """Apply official NBA shooting minimums scaled by games played this season."""
    if df.empty:
        return df
    df = df.copy()
    team_games = df["Games"].max()
    scale = team_games / 82.0
    df.loc[df["FGM"] < 300 * scale, ["FG_PCT", "EFG_PCT", "TS_PCT"]] = None
    df.loc[df["FG3M"] < team_games, "FG3_PCT"] = None
    df.loc[df["FTM"] < 125 * scale, "FT_PCT"] = None
    return df


def show_league_header():
    summary = get_league_summary(selected_szn).iloc[0]
    previous_season = get_previous_season()
    previous = get_league_summary(previous_season).iloc[0] if previous_season else None

    logo_box, title_box = st.columns([1, 3.5], gap="small", vertical_alignment="center")
    with logo_box:
        st.image(nba_logo_url(), width=100 if COMPACT else 200)      
    with title_box:
        st.header(f"{selected_szn} Season League overview")
        st.caption(f"See who's the leader of this season")
    
    # League average  
    averages = [
        ("Points per Team", "PPG",     "{:.1f}"),
        ("3PA per Team",    "FG3A_PG", "{:.1f}"),
        ("3P%",             "FG3_PCT", "{:.1f}%"),
        ("eFG%",            "EFG_PCT", "{:.1f}%"),
        ("TS%",             "TS_PCT",  "{:.1f}%"),
    ]
    for box, (label, column, fmt) in zip(st.columns(len(averages)), averages):
        delta = None
        if previous is not None:
            delta = f"{summary[column] - previous[column]:+.1f} vs {previous_season}"
        box.metric(label, fmt.format(summary[column]), delta=delta, delta_color="normal")

    st.caption(" ")    
    
    # Team Leader
    l_profile = get_league_profile()
    l_leaders = [
        ("Best Record",  "WINS",    True,  "{:.0f} Games Win"),
        ("Best Offense", "PPG",     True,  "{:.1f} PPG"),
        ("Best Defense", "OPP_PPG", False, "{:.1f} PTS Allowed"),
        ("Most 3PA",     "FG3A_PG", True,  "{:.1f} per game"),
        ("Best 3P%",     "FG3_PCT", True,  "{:.1f}%"),
    ]
    for box, (label, column, highest, fmt) in zip(st.columns(len(l_leaders)), l_leaders):
        valid_teams = l_profile.dropna(subset=[column])
        if valid_teams.empty:
            with box.container(key=_card_key("league_team", column)):
                st.metric(label, "N/A")
            continue
        
        # 'WINS' matter in only tie-breaker sitaution
        best = valid_teams.sort_values([column, "WINS"], ascending=[not highest, False]).iloc[0]
        leader_abbr = best["Team"]
        
        with box.container(key=_card_key("league_team", column)):
            text_col, logo_col = st.columns([2, 1.5], gap="small", vertical_alignment="center")
            text_col.metric(label, leader_abbr)
            logo_col.image(team_logo_url(leader_abbr), width=60)
            st.caption(fmt.format(best[column]))   
    
    # Player Leader
    st.divider()
    st.subheader(f"{selected_szn} Season Player Leaders", help="at least 8 games played")
    
    p_profile = apply_leader_qualifiers(get_player_profile(selected_szn))
    row1 = [
        ("Scoring Leader",  "PPG",     True, "{:.1f} PPG"),
        ("Rebounds Leader", "REB_PG",  True, "{:.1f} RPG"),
        ("Assists Leader",  "AST_PG",  True, "{:.1f} APG"),
        ("Best FG%",        "FG_PCT",  True, "{:.1f}%"),
        ("Best 3P%",        "FG3_PCT", True, "{:.1f}%"),
    ]
    row2 = [
        ("BPG Leader",      "BLK_PG",  True, "{:.1f} BPG"),
        ("SPG Leader",      "STL_PG",  True, "{:.1f} SPG"),
        ("Best FT%",        "FT_PCT",  True, "{:.1f}%"),
        ("Total FGM",       "FGM",     True, "{:,.0f} FGM"),
        ("Total 3FGM",      "FG3M",    True, "{:,.0f} 3FGM"),
    ]

    def draw_leader_row(leaders):
        for box, (label, column, highest, fmt) in zip(st.columns(len(leaders)), leaders):
            valid_players = p_profile.dropna(subset=[column])
            if valid_players.empty:
                with box:
                    st.badge(label)
                    st.markdown("**Too few games**")
                    st.caption("Season just started")
                continue

            # 'Games' matter in only tie-breaker sitaution
            best = valid_players.sort_values([column, "Games"], ascending=[not highest, False]).iloc[0]
            leader = best["Player"]
            team_abbr = best["Team"]

            with box:
                st.badge(label)
                st.markdown(f"**{leader}**")
                st.caption(f"{fmt.format(best[column])} | ({team_abbr})")
                if player_headshot_url(leader):
                    st.image(player_headshot_url(leader), width=190)

    draw_leader_row(row1)
    st.space("small")
    draw_leader_row(row2)


def _render_top5_cards(
    top5, col, fmt, label_fn, image_fn, help_fn,
    img_sizes=(180, 120), delta_fn=None, add_space=True, key_prefix="top5",
):
    """Render a 5-card #1..#5 leaderboard row with a larger #1 image."""
    
    if add_space:
        st.space("small")
    widths = [1.15] + [1] * (len(top5) - 1)
    for place, (box, (_, row)) in enumerate(zip(st.columns(widths), top5.iterrows()), start=1):
        container = box.container(key=f"top1_card_{key_prefix}") if place == 1 else box
        with container:
            img_url = image_fn(row)
            if img_url:
                st.image(img_url, width=img_sizes[0] if place == 1 else img_sizes[1])
            st.metric(
                f"#{place} {label_fn(row)}",
                fmt.format(row[col]),
                delta=delta_fn(row) if delta_fn else None,
                delta_color="normal",
                help=help_fn(row),
            )


def show_league_top5_players():
    per_game_choices = {
        "Points per game":      ("PPG",       "{:.1f}"),
        "Rebounds per game":    ("REB_PG",    "{:.1f}"),
        "Assists per game":     ("AST_PG",    "{:.1f}"),
        "Steals per game":      ("STL_PG",    "{:.1f}"),
        "Blocks per game":      ("BLK_PG",    "{:.1f}"),
        "STOCKS per game":      ("STOCKS_PG", "{:.1f}"),
        "3PM per game":         ("FG3M_PG",   "{:.1f}"),
        "3PA per game":         ("FG3A_PG",   "{:.1f}"),
        "FGM per game":         ("FGM_PG",    "{:.1f}"),
        "FGA per game":         ("FGA_PG",    "{:.1f}"),
        "FTM per game":         ("FTM_PG",    "{:.1f}"),
        "FTA per game":         ("FTA_PG",    "{:.1f}"),
        "PTS+REB+AST per game": ("PRA_PG",    "{:.1f}"),
        "Minutes per game":     ("MPG",       "{:.1f}"),
        "FG%":                  ("FG_PCT",    "{:.1f}%"),
        "3P%":                  ("FG3_PCT",   "{:.1f}%"),
        "FT%":                  ("FT_PCT",    "{:.1f}%"),
        "eFG%":                 ("EFG_PCT",   "{:.1f}%"),
        "True shooting %":      ("TS_PCT",    "{:.1f}%"),
    }
    season_total_choices = {
        "Total Points":      ("PTS",    "{:,.0f}"),
        "Total Rebounds":    ("REB",    "{:,.0f}"),
        "Total Assists":     ("AST",    "{:,.0f}"),
        "Total Steals":      ("STL",    "{:,.0f}"),
        "Total Blocks":      ("BLK",    "{:,.0f}"),
        "Total STOCKS":      ("STOCKS", "{:,.0f}"),
        "Total 3PM":         ("FG3M",   "{:,.0f}"),
        "Total 3PA":         ("FG3A",   "{:,.0f}"),
        "Total FGM":         ("FGM",    "{:,.0f}"),
        "Total FGA":         ("FGA",    "{:,.0f}"),
        "Total FTM":         ("FTM",    "{:,.0f}"),
        "Total FTA":         ("FTA",    "{:,.0f}"),
        "Total PTS+REB+AST": ("PRA",    "{:,.0f}"),
        "Double-Doubles":    ("DD",     "{:,.0f}"),
        "Triple-Doubles":    ("TD",     "{:,.0f}"),
        "Games Played":      ("Games",  "{:,.0f}"),
    }

    title_col, mode_col, stat_col = st.columns([2.8, 1, 1], vertical_alignment="center")
    with mode_col:
        mode = st.selectbox(
            "Stats type",
            ["Per game stats", "This season stats"],
            index=0,
            key="top5_mode",
        )
    stat_map = per_game_choices if mode == "Per game stats" else season_total_choices
    with stat_col:
        stat_label = st.selectbox("Stat", list(stat_map.keys()), index=0, key="top5_stat")
    with title_col:
        if mode == "Per game stats":
            help = f"{selected_szn}: per-game leaders | at least 8 games played"
        else:
            help = f"{selected_szn}: total in season leaders | at least 8 games played"
        st.subheader(f"Top 5 Players · {stat_label}", help= help)

    col, fmt = stat_map[stat_label]
    if mode == "Per game stats":
        df = apply_leader_qualifiers(get_player_profile(selected_szn, min_games=8))
    else:
        df = get_player_profile(selected_szn, min_games=0).copy()
        if not df.empty and col in ("DD", "TD"):
            df.loc[df[col] <= 0, col] = None

    valid = df.dropna(subset=[col]) if not df.empty else df
    if valid.empty:
        st.info("No qualified players for this stat yet.")
        return

    top5 = valid.sort_values([col, "Games", "PTS"], ascending=[False, False, False]).head(5)
    _render_top5_cards(
        top5,
        col=col,
        fmt=fmt,
        label_fn=lambda r: r["Player"],
        image_fn=lambda r: player_headshot_url(player=r["Player"], player_id=r["PLAYER_ID"]),
        help_fn=lambda r: f"{r['Team']} · {int(r['Games'])} games played",
        img_sizes=(180, 120),
        key_prefix="players",
    )


def show_league_top5_teams():
    per_game_choices = {
        "Points per game":             ("PPG",       "{:.1f}",  True),
        "Points allowed (Defense)":    ("OPP_PPG",   "{:.1f}",  False),
        "Win%":                        ("WIN_PCT",   "{:.1f}%", True),
        "+/- per game":                ("NET_PPG",   "{:+.1f}", True),
        "Rebounds per game":           ("REB_PG",    "{:.1f}",  True),
        "Assists per game":            ("AST_PG",    "{:.1f}",  True),
        "Steals per game":             ("STL_PG",    "{:.1f}",  True),
        "Blocks per game":             ("BLK_PG",    "{:.1f}",  True),
        "STOCKS per game":             ("STOCKS_PG", "{:.1f}",  True),
        "3PM per game":                ("FG3M_PG",   "{:.1f}",  True),
        "3PA per game":                ("FG3A_PG",   "{:.1f}",  True),
        "FGM per game":                ("FGM_PG",    "{:.1f}",  True),
        "FGA per game":                ("FGA_PG",    "{:.1f}",  True),
        "Turnovers per game (Fewest)": ("TOV_PG",    "{:.1f}",  False),
        "FG%":                         ("FG_PCT",    "{:.1f}%", True),
        "3P%":                         ("FG3_PCT",   "{:.1f}%", True),
        "FT%":                         ("FT_PCT",    "{:.1f}%", True),
        "eFG%":                        ("EFG_PCT",   "{:.1f}%", True),
        "True shooting %":             ("TS_PCT",    "{:.1f}%", True),
    }
    season_total_choices = {
        "Wins":                     ("WINS",   "{:,.0f}", True),
        "Losses":                   ("LOSSES", "{:,.0f}", True),
        "Total Points":             ("PTS",    "{:,.0f}", True),
        "Total Rebounds":           ("REB",    "{:,.0f}", True),
        "Total Assists":            ("AST",    "{:,.0f}", True),
        "Total Steals":             ("STL",    "{:,.0f}", True),
        "Total Blocks":             ("BLK",    "{:,.0f}", True),
        "Total STOCKS":             ("STOCKS", "{:,.0f}", True),
        "Total 3PM":                ("FG3M",   "{:,.0f}", True),
        "Total 3PA":                ("FG3A",   "{:,.0f}", True),
        "Total FGM":                ("FGM",    "{:,.0f}", True),
        "Total FGA":                ("FGA",    "{:,.0f}", True),
        "Total Turnovers (Fewest)": ("TOV",    "{:,.0f}", False),
        "Games Played":             ("Games",  "{:,.0f}", True),
    }

    title_col, mode_col, stat_col = st.columns([2.8, 1, 1], vertical_alignment="center")
    with mode_col:
        mode = st.selectbox(
            "Stats type",
            ["Per game stats", "This season stats"],
            index=0,
            key="top5_team_mode",
        )
    stat_map = per_game_choices if mode == "Per game stats" else season_total_choices
    with stat_col:
        stat_label = st.selectbox("Stat", list(stat_map.keys()), index=0, key="top5_team_stat")
    with title_col:
        if mode == "Per game stats":
            help_txt = f"{selected_szn}: team per-game leaders across all 30 teams"
        else:
            help_txt = f"{selected_szn}: team season totals across all games played"
        st.subheader(f"Top 5 Teams · {stat_label}", help=help_txt)

    col, fmt, higher_is_better = stat_map[stat_label]
    df = get_league_profile().copy()

    valid = df.dropna(subset=[col]) if not df.empty else df
    if valid.empty:
        st.info("No team data available for this stat yet.")
        return

    top5 = valid.sort_values(
        [col, "WINS", "Games"],
        ascending=[not higher_is_better, False, False],
    ).head(5)
    _render_top5_cards(
        top5,
        col=col,
        fmt=fmt,
        label_fn=lambda r: TEAM_NAMES.get(r["Team"], r["Team"]),
        image_fn=lambda r: team_logo_url(r["Team"]),
        help_fn=lambda r: f"{r['Team']} · {int(r['WINS'])}-{int(r['LOSSES'])} ({int(r['Games'])} GP)",
        img_sizes=(130, 90),
        key_prefix="teams",
    )


def show_league_stats_explorer():
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    with left:
        st.header("League Stats Explorer")
        st.caption("Compare all 30 teams across any two stats.")
    with right:
        show_logos = st.toggle("Show team logos", value=True, key="league_explorer_logos")

    show_trendline = st.session_state.get("explorer_trend", False)
    x_label = st.session_state["explorer_x"]
    y_label = st.session_state["explorer_y"]

    x_col, x_higher = TEAM_STAT_CHOICES[x_label]
    y_col, y_higher = TEAM_STAT_CHOICES[y_label]

    table = get_league_profile().dropna(subset=[x_col, y_col])
    if table.empty:
        st.info("No team data available for these stats.")
        return

    fig = quadrant_chart(
        table,
        x_col=x_col, y_col=y_col,
        kind="team",
        label_col="Team",
        x_title=x_label,
        y_title=y_label,
        quadrant_labels=quadrant_labels(x_label, y_label, x_higher, y_higher),
        split="median",
        show_images=show_logos,
        show_labels=not show_logos,
        highlight=None,
        hover_others=True,
        invert_x=not x_higher,
        invert_y=not y_higher,
        hover_cols=["WINS"],
        show_trendline=show_trendline,
        height=600,
    )
    show_chart(fig, shrink=False)

    if show_trendline:
        summary = get_trendline_summary(table, x_col, y_col, "Team", invert_y=not y_higher)
        if summary is not None:
            r, r2, outliers = summary
            st.caption(f"Correlation: **r = {r:+.2f}** (R² = {r2:.2f}) · Best above trendline: {', '.join(outliers)}")


def show_league_shot_type():
    st.subheader("Shot Type Mix by Team")
    st.caption("Share of all field goal attempts by shot type")
    
    table = get_all_team_shot_types()
    rows = {"League": shot_shares(get_league_shot_types())}
    team_rows = {team: shot_shares(group) for team, group in table.groupby("Team")}
    for team in sorted(team_rows, key=lambda t: team_rows[t]["Rim"], reverse=True):
        rows[team] = team_rows[team]

    with st.expander("Click to Expand", expanded=False):
        show_chart(shot_type_chart(rows, use_logos=not COMPACT, 
                                   row_height=40 if COMPACT else 50), shrink=False)


def show_league_award_chase_section():
    left, right = st.columns(2, vertical_alignment="bottom", gap="medium")
    with left:
        st.subheader(f"Points vs True Shooting%",
                    help="At least 100 PTS in season.")
        st.caption(f"More points with more efficiency. More MVP chance.")
        
        table = award_players()
        table = table[table["PTS"] >= 100].nlargest(20, "PPG")
        
        fig = quadrant_chart(
                table, x_col="PPG", y_col="TS_PCT",
                kind="player", 
                label_col="Player",
                highlight=None,
                x_title="Points per game", 
                y_title="True shooting %",
                hover_cols=["Team", "Games"],
                quadrant_labels=MVP_CHART_LABELS,
                split="median", 
                show_labels=False, 
                show_images=True, 
                height=500,
            )
        show_chart(fig, shrink=False)

    with right:
        st.subheader(f"STOCKS vs Defensive Rating",
                    help=f"STOCKS = Steals + Blocks."
                          " | Ranked by stocks-per-36-minutes")
        st.caption(f"Defensive performance with good team defensive rating.")
        
        table = award_players()
        table = table.nlargest(20, "STOCKS_P36")
        
        fig = quadrant_chart(
                table, x_col="STOCKS_PG", y_col="DEF_RAT",
                kind="player", 
                label_col="Player",
                highlight=None,
                x_title="STOCKS per game", 
                y_title="Defensive Rating (lower is better)",
                quadrant_labels=DPOY_CHART_LABELS,
                split="median", 
                show_labels=False, 
                show_images=True,
                invert_y=True,      # lower Def.Rat = better Def
                height=500,
            )
        show_chart(fig, shrink=False)
        

def show_league_movers_section():
    st.header("Risers and Fallers", help="Early in a season the numbers move a lot")

    previous_season = get_previous_season()
    if previous_season is None:
        st.info("This is the oldest season in the database, so there is nothing to compare it with.")
        return

    st.caption(f"{selected_szn} compared with {previous_season} via Points + Rebounds + Assists per game")

    movers = get_movers(previous_season)
    risers = movers[movers["Change"] > 0].nlargest(5, "Change")
    fallers = movers[movers["Change"] < 0].nsmallest(5, "Change")

    for slug, heading, subset in (("risers", "#### Most Improved", risers), ("fallers", "#### Biggest Drop", fallers)):
        st.markdown(heading)
        if subset.empty:
            st.caption("No players to show.")
        else:
            _render_top5_cards(
                subset,
                col="PRA_PG",
                fmt="{:.1f}",
                label_fn=lambda r: r["Player"],
                image_fn=lambda r: player_headshot_url(r["Player"]),
                help_fn=lambda r: f"{r['Team']}  |  Last season: {r['Before']:.1f} per game",
                img_sizes=(180, 120),
                delta_fn=lambda r: f"{r['Change']:+.1f} PRA vs {previous_season}",
                add_space=False,
                key_prefix=slug,
            )


def show_league_view():
    
    show_league_header()
    st.divider()
    show_league_top5_players()
    st.divider()
    show_league_top5_teams()
    st.divider()
    show_league_stats_explorer()
    st.divider()
    st.header("Award Racing Section")
    show_league_award_chase_section()
    st.divider()
    show_league_movers_section()
    st.divider()
    show_league_shot_type()
    st.divider()
    show_league_archetype_section()


def show_league_archetype_section():
    st.subheader("Player Archetypes", help="Qualified by using K-Means and PCA.\n\n"
                                            "Unsupervised grouping of qualified players by per-36 stats, shooting profile, and shot-zone mix.")
    st.caption("Player play type via stats calculating")

    with st.expander("Click to Expand", expanded=False):
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.4, 1], vertical_alignment="bottom")
        with c1:
            k = st.slider("Archetypes (K)", 4, 8, 6, key="league_arch_k")
        with c2:
            min_mpg = st.slider("Min MPG", 8, 28, 12, key="league_arch_mpg")
        with c3:
            hl_team = st.selectbox("Highlight team", ["All teams"] + get_team_list(), key="league_arch_team")
        with c4:
            show_names = st.toggle("Show names", value=False, key="league_arch_names")

        model = get_league_archetypes(selected_szn, k=k, min_mpg=min_mpg)
        if model is None:
            st.info("Not enough qualified players for archetype clustering yet.")
            return

        df = model["qualified"]
        fig = archetype_map_chart(
            df,
            model["pc1_title"],
            model["pc2_title"],
            highlight_team=hl_team,
            show_names=show_names,
            height=550,
        )
        show_chart(fig, shrink=False)

        summary_rows = []
        for archetype, grp in df.groupby("Archetype"):
            examples = ", ".join(grp.nlargest(3, "PPG")["Player"].tolist())
            summary_rows.append({
                "Archetype": archetype,
                "Players": len(grp),
                "Key Traits": grp["Traits"].iloc[0],
                "PPG": round(grp["PPG"].mean(), 1),
                "RPG": round(grp["REB_PG"].mean(), 1),
                "APG": round(grp["AST_PG"].mean(), 1),
                "TS%": round(grp["TS_PCT"].mean(), 1),
                "3PA%": round(grp["FG3A_RATE"].mean(), 1),
                "Examples": examples,
            })
        summary_df = pd.DataFrame(summary_rows).sort_values("Players", ascending=False)
        st.dataframe(summary_df, hide_index=True, width="stretch")
    

# =================================
# ---------- Team page ----------
# =================================

def show_team_header(team, games, profile):
    wins = int((games["WL"] == "W").sum())
    losses = len(games) - wins
    fg3a_sum = games["FG3A"].sum()
    three_point_pct = f"{games['FG3M'].sum() / fg3a_sum * 100:.1f}%" if fg3a_sum else "N/A"

    left, right = st.columns([2, 1.3], gap="small", vertical_alignment="center")

    with left:
        logo_box, title_box = st.columns([1, 3], gap="small", vertical_alignment="center")
        with logo_box:
            st.image(team_logo_url(team), width=150)
        with title_box:
            st.header(f"{TEAM_NAMES[team]} ({team})")
            st.caption(f"{len(games)} games | W-L: {wins}-{losses}")

        a, b, c = st.columns(3, gap="small")
        team_metric_rank(a, "Team FGA per game", f"{games['FGA'].mean():.1f}", "FGA_PG", profile, team)
        team_metric_rank(b, "Team FGM per game", f"{games['FGM'].mean():.1f}", "FGM_PG", profile, team)
        team_metric_rank(c, "Points per game",   f"{games['PTS'].mean():.1f}", "PPG",    profile, team)
        d, e, f = st.columns(3, gap="small")
        team_metric_rank(d, "Team 3PA per game", f"{games['FG3A'].mean():.1f}", "FG3A_PG", profile, team)
        team_metric_rank(e, "Team 3PM per game", f"{games['FG3M'].mean():.1f}", "FG3M_PG", profile, team)
        team_metric_rank(f, "Team 3P%",          three_point_pct,               "FG3_PCT", profile, team)

    with right:
        show_chart(radar_chart(profile, TEAM_RADAR, "Team", team))


def show_team_stats_explorer(team):
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    with left:
            st.header(f"{TEAM_NAMES[team]} Players Stats Comparison")
            st.caption("Pick any two stats to show the relation.")
            
    with right:
        show_names = st.toggle("Show names on the dots", value=False, key="explorer_names")
        

    x_label, y_label = st.session_state["explorer_x"], st.session_state["explorer_y"]
    min_mpg = st.session_state["explorer_mpg"]
    
    x_col, x_higher = PLAYER_STAT_CHOICES[x_label]
    y_col, y_higher = PLAYER_STAT_CHOICES[y_label]

    table = get_player_profile(selected_szn)
    table = table[(table["Team"] == team) & (table["MPG"] >= min_mpg)]
    table = table.dropna(subset=[x_col, y_col])

    if table.empty:
        st.info("No players match these filters.")
        return

    fig = quadrant_chart(
        table,
        x_col=x_col, y_col=y_col,
        kind="player",
        label_col="Player",
        x_title=x_label,
        y_title=y_label,
        quadrant_labels=quadrant_labels(x_label, y_label, x_higher, y_higher),
        split="median",
        show_images=True,
        show_labels=show_names,
        highlight=None,
        hover_others=True,
        invert_x=not x_higher,
        invert_y=not y_higher,
        hover_cols=["MPG", "Games"],
        height=525,
    )
    show_chart(fig, shrink=False)
    if len(table) < 2:
        st.caption(
            f"Only 1 player matches ≥ {min_mpg} MPG — lower **Minimum minutes per game** in the sidebar to compare more teammates."
        )


def show_team_wins_forecast(team):
    forecast = get_team_wins_forecast(team, selected_szn)
    st.subheader(
        f"{TEAM_NAMES[team]} Total Wins Forecast",
        help="At each game g in the season:\n\n"
             "Forecast Wins = Wins So Far + (Total Games − Games Played) × Predicted Remaining Win%\n\n"
             "Remaining Win% is predicted using Ridge regression trained on other seasons (2014–27) "
             "from shrunk cumulative Win%, net point margin, 10-game rolling margin, eFG% diff, "
             "turnover diff, and rebounding diff up to each game date.",
    )

    if forecast is None:
        st.info("Not enough data to generate a season win forecast.")
        return

    team_df = forecast["team_df"]
    latest = team_df.iloc[-1]
    current_fc = float(latest["FORECAST_WINS"])
    prev_idx = max(0, len(team_df) - 6)
    delta_5g = current_fc - float(team_df.iloc[prev_idx]["FORECAST_WINS"])
    is_up = delta_5g >= 0

    m1, m2, m3 = st.columns([2, 1, 1], vertical_alignment="center")
    with m1:
        st.caption("Season Wins Forecast")
        delta_html = ""
        if len(team_df) > 1:
            arrow = "▲" if is_up else "▼"
            delta_color = GREEN if is_up else RED
            n_back = len(team_df) - 1 - prev_idx
            delta_html = (
                f"<span style='font-size: 0.95rem; font-weight: 600; color: {delta_color}; "
                f"margin-left: 0.5rem;'>{arrow} {delta_5g:+.1f} vs {n_back}G ago</span>"
            )
        st.markdown(
            f"<div style='line-height: 1.1; margin-top: -0.4rem; margin-bottom: 0.4rem;'>"
            f"<span style='font-size: clamp(2.1rem, 3.3vw, 3.1rem); font-weight: 700;'>{current_fc:.0f} W</span>"
            f"{delta_html}"
            f"</div>",
            unsafe_allow_html=True,
        )
    m2.metric("Current Record", f"{int(latest['WINS_SO_FAR'])}-{int(latest['LOSSES_SO_FAR'])}")
    if forecast["mae_wins"] is not None:
        m3.metric("Model Mid-Season Error", f"± {forecast['mae_wins']:.1f} W")
    else:
        m3.metric("Target Season Length", f"{forecast['target_total_games']} G")

    show_chart(
        kalshi_wins_chart(
            team_df,
            forecast["target_total_games"],
            forecast["is_completed"],
            is_up=is_up,
        ),
        shrink=False,
    )


def show_team_matchup_section(team):
    opponents = [t for t in get_team_list() if t != team]
    left_hdr, right_hdr = st.columns([3, 1.5], vertical_alignment="bottom")
    with left_hdr:
        st.subheader(
            "Head-to-Head Matchup Predictor",
            help="Predicts neutral-court win probability using symmetric L2 Logistic Regression "
                 "trained on pre-game stats across other seasons (2014–27): shrunk Win%, net point margin, "
                 "last 10-game margin, eFG% diff, turnover diff, and rebounding diff.",
        )
        st.caption(f"Pick an opponent to predict {TEAM_NAMES[team]}'s win odds and view {selected_szn} meetings.")
    with right_hdr:
        if not opponents:
            return
        opponent = st.selectbox(
            "Opponent team",
            opponents,
            format_func=lambda t: f"{TEAM_NAMES.get(t, t)} ({t})",
            key="matchup_opponent",
        )

    result = get_matchup_prediction(team, opponent, selected_szn)
    if result is None:
        st.info("Not enough data to predict this matchup yet.")
        return

    prob_a = result["prob_team"]
    prob_b = result["prob_opp"]
    snap_a = result["snap_team"]
    snap_b = result["snap_opp"]

    with st.container(key="scoreboard_matchup"):
        col_a, col_bar, col_b = st.columns([1.4, 2.2, 1.4], vertical_alignment="center")
        with col_a:
            with st.container(key="no_card_matchup_a"):
                logo_a, stat_a = st.columns([1, 1.3], vertical_alignment="center")
                logo_a.image(team_logo_url(team), width=55)
                stat_a.metric(team, f"{prob_a * 100:.1f}%", delta=f"{snap_a['WINS']}-{snap_a['LOSSES']}", delta_color="off")
        with col_bar:
            show_chart(matchup_probability_bar(team, opponent, prob_a), shrink=False)
        with col_b:
            with st.container(key="no_card_matchup_b"):
                stat_b, logo_b = st.columns([1.3, 1], vertical_alignment="center")
                stat_b.metric(opponent, f"{prob_b * 100:.1f}%", delta=f"{snap_b['WINS']}-{snap_b['LOSSES']}", delta_color="off")
                logo_b.image(team_logo_url(opponent), width=55)

        acc_note = f"Historical test accuracy: {result['accuracy_pct']:.1f}% · " if result["accuracy_pct"] is not None else ""
        st.caption(f"{acc_note}", help="Based on current team form (neutral court; injuries & Home/Away not included).")

    with st.expander("Click to Expand Information", expanded=False):
        form_col, h2h_col = st.columns([1.2, 1], gap="medium", vertical_alignment="top")
        with form_col:
            st.markdown("**Team Form Comparison**")
            comp_df = pd.DataFrame([
                {
                    "Metric": "Season Win%",
                    team: f"{snap_a['RAW_WIN_PCT']:.1f}%",
                    opponent: f"{snap_b['RAW_WIN_PCT']:.1f}%",
                },
                {
                    "Metric": "Net Margin (shrunk)",
                    team: f"{snap_a['PRE_AVG_MARGIN']:+.1f}",
                    opponent: f"{snap_b['PRE_AVG_MARGIN']:+.1f}",
                },
                {
                    "Metric": "Last 10G Margin",
                    team: f"{snap_a['PRE_ROLL10_MARGIN']:+.1f}",
                    opponent: f"{snap_b['PRE_ROLL10_MARGIN']:+.1f}",
                },
                {
                    "Metric": "eFG% Diff",
                    team: f"{snap_a['PRE_EFG_DIFF']:+.1f}%",
                    opponent: f"{snap_b['PRE_EFG_DIFF']:+.1f}%",
                },
                {
                    "Metric": "Turnover Diff",
                    team: f"{snap_a['PRE_TOV_DIFF']:+.1f}",
                    opponent: f"{snap_b['PRE_TOV_DIFF']:+.1f}",
                },
                {
                    "Metric": "Rebound Diff",
                    team: f"{snap_a['PRE_REB_DIFF']:+.1f}",
                    opponent: f"{snap_b['PRE_REB_DIFF']:+.1f}",
                },
            ])
            st.dataframe(comp_df, hide_index=True, width="stretch")

    with h2h_col:
        h2h = result["h2h"]
        if h2h.empty:
            st.markdown(f"**{selected_szn} Head-to-Head**")
            st.info(f"{team} and {opponent} have not played each other yet in {selected_szn}.")
        else:
            wins_a = int((h2h["WL"] == "W").sum())
            wins_b = len(h2h) - wins_a
            if wins_a > wins_b:
                series_txt = f"{team} leads {wins_a}-{wins_b}"
            elif wins_b > wins_a:
                series_txt = f"{opponent} leads {wins_b}-{wins_a}"
            else:
                series_txt = f"Tied {wins_a}-{wins_b}"
            st.markdown(f"**{selected_szn} Head-to-Head: {series_txt}**")

            h2h_disp = pd.DataFrame({
                "Date": pd.to_datetime(h2h["GAME_DATE"]).dt.strftime("%Y-%m-%d"),
                "Result": h2h["WL"],
                "Score": h2h["PTS"].astype(int).astype(str) + " - " + h2h["OPP_PTS"].astype(int).astype(str),
                "Margin": h2h["MARGIN"].map("{:+.0f}".format),
            })
            st.dataframe(h2h_disp, hide_index=True, width="stretch")


def show_team_trade_finder(team):
    st.subheader(
        "Team Weakness & Trade Fit Finder",
        help="Basketball fit only (salary cap not modeled).\n\n Ranks team weaknesses by "
             "league rank weighted by each stat's impact on WIN% across 2014–27 seasons, then "
             "scores players on other teams who best fill those gaps.",
    )
    st.caption(f"ML-diagnosed weaknesses for {TEAM_NAMES[team]} and best-fit trade targets (basketball fit only).")

    with st.expander("Click to Expand", expanded=False):
        tier = st.selectbox(
            "Target Tier",
            [
                "Role / Rotation (12–28 MPG)",
                "Starters (Exclude Top-10 Scorers)",
                "All Qualified Players",
            ],
            key="trade_finder_tier",
        )

        res = get_team_weakness_and_targets(team, selected_szn, tier=tier)
        if res is None:
            st.info("Not enough team data to analyze weaknesses yet.")
            return

        weak_df = res["weaknesses"]
        targets = res["targets"]

        st.markdown("**Top 3 Diagnosed Team Weaknesses**")
        top3 = weak_df.head(3)
        for idx, (box, (_, w_row)) in enumerate(zip(st.columns(3), top3.iterrows()), start=1):
            with box:
                st.metric(
                    f"#{idx} Weakness: {w_row['Metric']}",
                    w_row["Team"],
                    delta=f"Rank {int(w_row['Rank'])}/{int(w_row['N'])} · Avg {w_row['League Avg']}",
                    delta_color="off",
                )

        if res["archetype_gap"]:
            st.caption(f"Roster Archetype Gap: No **{res['archetype_gap']}** playing ≥ 12 MPG on current roster.")

        st.markdown("**Top 5 Best-Fit Trade Targets**")
        if targets.empty:
            st.info("No qualified targets match this tier filter yet.")
        else:
            top5 = targets.head(5)
            for place, (box, (_, row)) in enumerate(zip(st.columns(len(top5)), top5.iterrows()), start=1):
                with box.container(key=f"player_card_trade_{place}"):
                    st.badge(f"#{place} · {row['Fit Score']:.0f}% fit")
                    st.image(player_headshot_url(player_id=row["PLAYER_ID"]), width=140)
                    st.markdown(f"**{row['Player']}**")
                    st.caption(
                        f"{row['Team']} | {row['Archetype']}\n\n"
                        f"{row['PPG']:.1f} PPG · {row['REB_PG']:.1f} RPG · {row['AST_PG']:.1f} APG\n\n"
                        f"*{row['Fixes']}*"
                    )

    with st.expander("Full Weakness Breakdown & Top 15 Targets", expanded=False):
        w_col, t_col = st.columns([1, 1.6], gap="medium", vertical_alignment="top")
        with w_col:
            st.markdown("**All 9 Team Categories**")
            w_disp = weak_df[["Metric", "Team", "League Avg", "Rank", "Win Impact"]].copy()
            w_disp["Win Impact"] = w_disp["Win Impact"].round(2)
            st.dataframe(w_disp, hide_index=True, width="stretch")
        with t_col:
            st.markdown("**Top 15 Trade Fit Candidates**")
            if targets.empty:
                st.caption("No targets available.")
            else:
                t_disp = targets[[
                    "Player", "Team", "Archetype", "Fit Score", "MPG",
                    "PPG", "REB_PG", "AST_PG", "FG3_PCT", "TS_PCT", "DEF_RAT", "Fixes",
                ]].rename(columns={
                    "Fit Score": "Fit %",
                    "REB_PG": "RPG",
                    "AST_PG": "APG",
                    "FG3_PCT": "3P%",
                    "TS_PCT": "TS%",
                    "DEF_RAT": "DefRat",
                }).copy()
                for c in ["Fit %", "MPG", "PPG", "RPG", "APG", "3P%", "TS%", "DefRat"]:
                    t_disp[c] = t_disp[c].astype(float).round(1)
                st.dataframe(t_disp, hide_index=True, width="stretch")


def show_team_shooting_section(games):
    st.subheader("Team Shooting, game by game")
    st.caption("🟩Green for Made, ⬛Grey for Missed")

    fig = stack_chart(
        games, "GAME_DATE", ["FGM", "FGMissed"], 
        names=["Made", "Missed"],
        line_col=["ROLLING_5G_FGA", "ROLLING_5G_FGM"],
        line_name=["5-game avg attempts", "5-game avg makes"],
        y_title="Field goals",
    )
    show_chart(fig)


def show_team_shot_type(team):
    left, right = st.columns([1, 3], gap="medium", vertical_alignment="center")
    with left:
        st.subheader("Shot Types Taken")
        st.caption(f"Share of the {team} Field Goal Attempts by shot types")
    with right:
        table = get_team_shot_types(team)
        if table.empty:
            st.info("No shot-zone data for this team and season.")
            return
        
        rows = {TEAM_NAMES[team]: shot_shares(table)}
        
        show_chart(shot_type_chart(rows, use_logos=True, row_height=80))


def show_team_three_point_section(team, games, profile):
    left, right = st.columns([1.5, 1], gap="medium", vertical_alignment="center")

    with left:
        st.subheader("Team 3 Point Attempts")
        st.caption("🟩Green for 3PT Made, ⬛Grey for 3PT Missed")
        fig = stack_chart(
            games, "GAME_DATE", ["FG3M", "FG3Missed"], 
            names=["Made", "Missed"],
            line_col=["ROLLING_5G_FG3A", "ROLLING_5G_FG3M"],
            line_name=["5-game avg 3-pt attempts", "5-game avg 3-pt makes"],
            y_title="3-pointers",
        )
        show_chart(fig)

    with right:
        fga_sum = games["FGA"].sum()
        three_point_share = f"{games['FG3A'].sum() / fga_sum * 100:.1f}%" if fga_sum else "N/A"

        a, b, c = st.columns(3, gap="small")
        team_metric_rank(a, "3PM per game", f"{games['FG3M'].mean():.1f}", "FG3M_PG", profile, team)
        team_metric_rank(b, "3PA per game", f"{games['FG3A'].mean():.1f}", "FG3A_PG", profile, team)
        team_metric_rank(c, "3PT share",    three_point_share,             "FG3A_RATE", profile, team)

        st.caption(" ")
        st.caption("Top 5 3-Pointer Shooters")
        shooters = get_team_three_point_shooters(team)
        fig = player_bar_chart(shooters, ["3PM per game", "Missed"],
                               total_col="3PA per game", total_label="FG3A")
        show_chart(fig)


def show_team_defense_section(team, games, profile):
    left, right = st.columns([1.5, 1], gap="medium", vertical_alignment="center")

    with left:
        st.subheader("Team Defensive Stats")
        st.caption("🟦Steals and 🟨Blocks with 📉Averaging Line")
        fig = stack_chart(
            games, "GAME_DATE", ["STL", "BLK"], 
            names=["Steals", "Blocks"],
            colors=[BLUE, GOLD],
            line_col=["ROLLING_5G_STL_BLK"], 
            line_name=["5-game avg steals + blocks"],
            line_colors=[LINE_RED],
            y_title="Steals + blocks",
        )
        show_chart(fig)

    with right:
        points_allowed = profile_value(profile, team, "OPP_PPG")

        a, b, c = st.columns(3, gap="small")
        team_metric_rank(a, "Steals per game", f"{games['STL'].mean():.1f}", "STL_PG", profile, team)
        team_metric_rank(b, "Blocks per game", f"{games['BLK'].mean():.1f}", "BLK_PG", profile, team)
        team_metric_rank(c, "Points allowed",  f"{points_allowed:.1f}", "OPP_PPG", profile, team, higher_is_better=False)

        st.caption(" ")
        st.caption("Top 5 Defensive Playmakers")
        defenders = get_team_defenders(team)
        fig = player_bar_chart(defenders, ["Steals", "Blocks"], colors=[BLUE, GOLD],
                               total_col="Steals + Blocks", total_label="STOCKS")   
        show_chart(fig)


def show_team_view(team):
    games = get_team_games(team)
    profile = get_league_profile()

    show_team_header(team, games, profile)
    show_team_stats_explorer(team)
    st.divider()
    show_team_wins_forecast(team)
    st.divider()
    show_team_matchup_section(team)
    st.divider()
    show_team_shooting_section(games)
    show_team_shot_type(team)
    st.divider()
    show_team_three_point_section(team, games, profile)
    st.divider()
    show_team_defense_section(team, games, profile)
    st.divider()
    show_team_trade_finder(team)


# =================================
# ---------- Player page ----------
# =================================

def show_player_header(player, games, profile):
    headshot_url = player_headshot_url(player)
    
    left, right = st.columns([2.2, 3], gap="large", vertical_alignment="center")
    with left:
        teams = " / ".join(games["TEAM_ABBREVIATION"].dropna().unique())
        st.header(player)
        st.caption(f"{teams} | {len(games)} games played")
        arch = get_player_archetype(get_player_id(player), selected_szn)
        if arch is not None:
            st.badge(arch["Archetype"])
            early_note = " · early sample" if arch["Games"] < 8 else ""
            st.caption(f"Playstyle: {arch['Traits']}{early_note}")
        if headshot_url:
            st.image(headshot_url, width= 250)
        else:
            st.caption("Unavailable Image")
        
    with right:
        st.subheader(f"{selected_szn} {player} Stats:")
        
        FG_attempts = games["FGA"].sum()
        FG_pct = f"{games['FGM'].sum() / games['FGA'].sum() * 100:.1f}%" if FG_attempts else "N/A"
        three_attempts = games["FG3A"].sum()
        three_point_pct = f"{games['FG3M'].sum() / games['FG3A'].sum() * 100:.1f}%" if three_attempts else "N/A"
        FT_attempts = games["FTA"].sum()
        FT_pct = f"{games['FTM'].sum() / games['FTA'].sum() * 100:.1f}%" if FT_attempts else "N/A"
        
        row1 = st.columns(3, gap="small")
        row2 = st.columns(3, gap="small")
        
        player_metric_rank(row1[0], "PTS per game", f"{games['PTS'].mean():.1f}", "PPG", profile, player)
        player_metric_rank(row1[1], "REB per game", f"{games['REB'].mean():.1f}", "REB_PG", profile, player)
        player_metric_rank(row1[2], "AST per game", f"{games['AST'].mean():.1f}", "AST_PG", profile, player)
        player_metric_rank(row2[0], "FG%", FG_pct, "FG_PCT", profile, player)
        player_metric_rank(row2[1], "3P%", three_point_pct, "FG3_PCT", profile, player)
        player_metric_rank(row2[2], "FT%", FT_pct, "FT_PCT", profile, player)
        
    
    st.subheader(f"{selected_szn} Season Game-by-Game Stats")
    log = games.sort_values("GAME_DATE", ascending=False).reset_index(drop=True).copy()
    log["Date"] = pd.to_datetime(log["GAME_DATE"]).dt.strftime("%Y-%m-%d")
    log["FG%"] = np.where(log["FGA"] > 0, log["FGM"] * 100.0 / log["FGA"], np.nan).round(1)
    log["3P%"] = np.where(log["FG3A"] > 0, log["FG3M"] * 100.0 / log["FG3A"], np.nan).round(1)
    log["FT%"] = np.where(log["FTA"] > 0, log["FTM"] * 100.0 / log["FTA"], np.nan).round(1)
    log["eFG%"] = np.where(
        log["FGA"] > 0, (log["FGM"] + 0.5 * log["FG3M"]) * 100.0 / log["FGA"], np.nan
    ).round(1)
    ts_pct = 2 * (log["FGA"] + 0.44 * log["FTA"])
    log["TS%"] = np.where(ts_pct > 0, log["PTS"] * 100.0 / ts_pct, np.nan).round(1)

    log = log.rename(columns={
        "TEAM_ABBREVIATION": "Team",
        "PLUS_MINUS": "+/-",
        "FG3M": "3PM",
        "FG3A": "3PA",
    })
    int_cols = ["MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "+/-",
                "FGM", "FGA", "3PM", "3PA", "FTM", "FTA"]
    log[int_cols] = log[int_cols].round(0).astype("Int64")

    display_cols = [
        "Date", "Team", "WL", "MIN",
        "PTS", "REB", "AST", "STL", "BLK", "TOV", "+/-",
        "FGM", "FGA", "FG%",
        "3PM", "3PA", "3P%",
        "FTM", "FTA", "FT%",
        "eFG%", "TS%",
    ]
    st.dataframe(log[display_cols], width="stretch", height=200, hide_index=True)


def show_player_shooting_section(player, games):
    st.subheader(f"{player}'s Shooting, game by game")
    st.caption("🟩Green for Made, ⬛Grey for Missed")

    fig = stack_chart(
        games, "GAME_DATE", ["FGM", "FGMissed"], 
        names=["Made", "Missed"],
        line_col=["ROLLING_5G_FGA", "ROLLING_5G_FGM"],
        line_name=["5-game avg attempts", "5-game avg makes"],
        y_title="Field goals",
        height=525
    )
    show_chart(fig)


def show_player_three_point_section(player, games, profile):
    left, right = st.columns([1.5, 1], gap="medium", vertical_alignment="center")
    
    with left:
        st.subheader(f"{player} 3-Point Shooting, game by game")
        st.caption("🟩Green for 3PT Made, ⬛Grey for 3PT Missed")
        fig = stack_chart(
            games, "GAME_DATE", ["FG3M", "FG3Missed"], 
            names=["Made", "Missed"],
            line_col=["ROLLING_5G_FG3A", "ROLLING_5G_FG3M"],
            line_name=["5-game avg 3-pt attempts", "5-game avg 3-pt makes"],
            y_title="3-pointers",
        )
        show_chart(fig)

    with right:
        fga_sum = games["FGA"].sum()
        three_point_share = f"{games['FG3A'].sum() / fga_sum * 100:.1f}%" if fga_sum else "N/A"

        a, b, c = st.columns(3, gap="small")
        player_metric_rank(a, "3PM per game", f"{games['FG3M'].mean():.1f}", "FG3M_PG", profile, player)
        player_metric_rank(b, "3PA per game", f"{games['FG3A'].mean():.1f}", "FG3A_PG", profile, player)
        player_metric_rank(c, "3PT share",    three_point_share,             "FG3A_RATE", profile, player)

        player_team = games["TEAM_ABBREVIATION"].iloc[-1] if team == "All teams" else team
        
        st.caption("")
        st.caption(f"{player_team} Top 5 3-Pointer Shooters")
        shooters = get_team_three_point_shooters(player_team)
        fig = player_bar_chart(shooters, ["3PM per game", "Missed"],
                                total_col="3PA per game", total_label="FG3A")
        show_chart(fig)
    return 


def show_player_defense_section(player, games, profile):
    left, right = st.columns([1.5, 1], gap="medium", vertical_alignment="center")
    
    with left:
        st.subheader(f"{player} Defensive Play, game by game")
        st.caption("🟦Steals and 🟨Blocks with 📉Averaging Line")
        fig = stack_chart(
            games, "GAME_DATE", ["STL", "BLK"], 
            names=["Steals", "Blocks"],
            colors=[BLUE, GOLD],
            line_col=["ROLLING_5G_STL_BLK"],
            line_name=["5-game avg steals + blocks"],
            line_colors=[LINE_RED],
            y_title="Steals + Blocks",
        )
        show_chart(fig)

    with right:
        a, b = st.columns(2, gap="small")
        player_metric_rank(a, "STL per game", f"{games['STL'].mean():.1f}", "STL_PG", profile, player)
        player_metric_rank(b, "BLK per game", f"{games['BLK'].mean():.1f}", "BLK_PG", profile, player)

        player_team = games["TEAM_ABBREVIATION"].iloc[-1] if team == "All teams" else team

        st.caption("")
        st.caption(f"{player_team} Top 5 Defensive Playmakers")
        defenders = get_team_defenders(player_team)
        fig = player_bar_chart(defenders, ["Steals", "Blocks"], colors=[BLUE, GOLD],
                                total_col="Steals + Blocks", total_label="stl+blk")
        show_chart(fig)
    return


def show_player_ts_section(player, games):
    left, right = st.columns([1.5, 1], gap="medium", vertical_alignment="center")
    with left:
        st.subheader(f"True Shooting PCT (TS%) by Season", help="TS% = PTS / ( 2 × (FGA + (0.44 × FTA)))")
        st.caption(f"Measures a player's overall scoring efficiency")
        show_chart(ts_chart(get_player_ts_by_szn(player), player, height=500))
    with right:
        st.subheader("FTM vs FTA in each game")
        show_chart(px.scatter(games, x="FTA", y="FTM", hover_data=["GAME_DATE"], height=250))
        st.subheader("FGM vs FGA in each game")
        show_chart(px.scatter(games, x="FGA", y="FGM", hover_data=["GAME_DATE"], height=300))


def show_player_twins_section(player):
    st.subheader(
        "Player Twins (Playstyle Similarity)",
        help="Cosine similarity on Z-scored per-36 stats (PTS, REB, AST, STL, BLK, TOV), "
             "Shooting profile (3PA rate, FTA rate, TS%), and shot zone mix.",
    )
    st.caption(f"Top 5 players most statistically similar to {player}.")

    with st.expander("Click to Expand", expanded=False):
        scope = st.radio(
            "Compare against",
            ["This season", "All seasons (2014–27)"],
            horizontal=True,
            key="twins_scope",
        )

        all_seasons = scope != "This season"
        target, twins, note = find_player_twins(
            get_player_id(player), selected_szn, all_seasons=all_seasons
        )
        if twins is None or twins.empty:
            st.info(note or "No similar players found.")
            return

        if target["Games"] < 8:
            st.caption(f"Note: {player} has only {int(target['Games'])} games this season; similarity may shift.")

        for place, (box, (_, row)) in enumerate(
            zip(st.columns(len(twins)), twins.iterrows()), start=1
        ):
            with box.container(key=f"player_card_twin_{place}"):
                st.badge(f"#{place} · {row['Similarity']:.1f}% match")
                st.image(player_headshot_url(player_id=row["PLAYER_ID"]), width=150)
                st.markdown(f"**{row['Player']}**")
                season_tag = f" · {row['SEASON']}" if all_seasons else ""
                st.caption(
                    f"{row['Team']}{season_tag} | "
                    f"{row['PPG']:.1f} PPG · {row['REB_PG']:.1f} RPG · {row['AST_PG']:.1f} APG"
                )

        st.divider()
        st.markdown("**Compare Playstyle & Shot Diet**")

        target_df = target.to_frame().T.copy()
        target_df["Similarity"] = 100.0
        compare = pd.concat([target_df, twins], ignore_index=True)

        cols = ["Player"] + (["SEASON"] if all_seasons else []) + [
            "Team", "Similarity", "PPG", "REB_PG", "AST_PG",
            "TS_PCT", "FG3A_RATE", "PTS_P36", "REB_P36", "AST_P36",
        ]
        display = compare[cols].rename(columns={
            "SEASON": "Season",
            "Similarity": "Match %",
            "REB_PG": "RPG",
            "AST_PG": "APG",
            "TS_PCT": "TS%",
            "FG3A_RATE": "3PA%",
            "PTS_P36": "PTS/36",
            "REB_P36": "REB/36",
            "AST_P36": "AST/36",
        })
        num_cols = [c for c in display.columns if c not in ("Player", "Season", "Team")]
        display[num_cols] = display[num_cols].astype(float).round(1)

        has_zones = compare[TWIN_ZONE_FEATURES].notna().all().all()
        if has_zones:
            table_col, chart_col = st.columns([1.2, 1], gap="medium", vertical_alignment="center")
            with table_col:
                st.dataframe(display, hide_index=True, width="stretch")
            with chart_col:
                rows = {}
                for idx, (_, row) in enumerate(compare.iterrows()):
                    label = f"{row['Player']} ({row['SEASON']})" if (all_seasons and idx > 0) else row["Player"]
                    if label in rows:
                        label = f"{label} [{row['Team']}]"
                    rows[label] = {
                        shot_type: float(row[col]) for shot_type, col in TWIN_SHOT_COLS.items()
                    }
                fig = shot_type_chart(rows, use_logos=False, row_height=45)
                fig.update_yaxes(automargin=True)
                show_chart(fig, shrink=False)
        else:
            st.dataframe(display, hide_index=True, width="stretch")
    

def show_player_shot_type(player):
    table = get_player_shot_types(player)
    left, right = st.columns([1, 3], gap="medium", vertical_alignment="center")
    with left:
        st.subheader("Shot Types Taken")
        st.caption(f"Share of {player}'s Field Goal Attempts by shot types")
    with right:
        if table.empty:
            st.info("No shot-zone data for this player and season.")
            return

        rows = {player: shot_shares(table)}
        show_chart(shot_type_chart(rows, use_logos=True, row_height=80))

    st.subheader("Shots Made by Zone")
    st.caption(f"Total field goals made (FGM) by {player} in {selected_szn}")
    render_player_shot_dots(table)


def show_player_stats_explorer(highlight=None):
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    with left:
        if highlight:
            st.header(f"{highlight} Stats Comparison")
        else:
            st.header("Player Stats Explorer")
            st.caption("Pick any two stats to show the relation.")
            
    with right:
        show_names = st.toggle("Show names", value=False, key="explorer_names")

    show_trendline = st.session_state.get("explorer_trend", False)
    x_label, y_label = st.session_state["explorer_x"], st.session_state["explorer_y"]
    min_mpg = st.session_state["explorer_mpg"]
    
    x_col, x_higher = PLAYER_STAT_CHOICES[x_label]
    y_col, y_higher = PLAYER_STAT_CHOICES[y_label]

    table = get_player_profile(selected_szn)
    table = table[(table["MPG"] >= min_mpg) | (table["Player"] == highlight)]
    table = table.dropna(subset=[x_col, y_col])

    if table.empty:
        st.info("No players match these filters.")
        return
    if highlight and highlight not in table["Player"].values:
        st.info(f"{highlight} has no value for these two stats this season.")

    fig = quadrant_chart(
        table,
        x_col=x_col, y_col=y_col,
        kind="player",
        label_col="Player",
        x_title=x_label,
        y_title=y_label,
        quadrant_labels=quadrant_labels(x_label, y_label, x_higher, y_higher),
        split="median",
        show_images=False,
        show_labels=show_names,
        highlight=highlight,
        hover_others=highlight is None,     # non-selected player cannot be hovered on the page
        invert_x=not x_higher,
        invert_y=not y_higher,
        hover_cols=["MPG", "Games"],
        show_trendline=show_trendline,
        height=525,
    )
    show_chart(fig, shrink=False)

    if show_trendline:
        summary = get_trendline_summary(table, x_col, y_col, "Player", invert_y=not y_higher)
        if summary is not None:
            r, r2, outliers = summary
            st.caption(f"Correlation: **r = {r:+.2f}** (R² = {r2:.2f}) · Best above trendline: {', '.join(outliers)}")


def show_player_view(player):
    
    games = get_player_games(player)
    profile = get_player_profile(selected_szn)
    
    show_player_header(player, games, profile)
    st.divider()
    show_player_twins_section(player)
    st.divider()
    show_player_stats_explorer(highlight= player)
    st.divider()
    show_player_shooting_section(player, games)
    show_player_shot_type(player)
    st.divider()
    show_player_three_point_section(player, games, profile)
    st.divider()
    show_player_defense_section(player, games, profile)
    st.divider()
    show_player_ts_section(player, games)
    st.divider()
    

# =====================================================================
# 6. MAIN
# This is the part that runs every time you click something.
# =====================================================================

# --- Sidebar: choose a team first, then a player ---


def show_explorer_control(kind="player"):
    st.sidebar.divider()
    st.sidebar.subheader("Stats Explorer")
    
    if kind == "league":
        labels = list(TEAM_STAT_CHOICES)
        st.sidebar.selectbox("X axis", labels,
                             index=labels.index("Win%"), key="explorer_x")
        st.sidebar.selectbox("Y axis", labels,
                             index=labels.index("eFG%"), key="explorer_y")
        st.sidebar.toggle("Show trendline", value=False, key="explorer_trend")
        return
    
    labels = list(PLAYER_STAT_CHOICES)
    default_mpg = 5 if kind == "team" else 15
    st.sidebar.selectbox("X axis", labels,
                         index=labels.index("FGA per game"), key="explorer_x")
    st.sidebar.selectbox("Y axis", labels,
                         index=labels.index("eFG%"), key="explorer_y")
    st.sidebar.slider("Minimum minutes per game", 0, 36, default_mpg, key="explorer_mpg")
    if kind == "player":
        st.sidebar.toggle("Show trendline", value=False, key="explorer_trend")


# check if user device is phone
COMPACT = is_compact_layout()

selected_szn = st.sidebar.selectbox("Season", get_season_list())

team = st.sidebar.selectbox("Team", ["All teams"] + get_team_list())

if team == "All teams":
    player = st.sidebar.selectbox("Player", ["All players"] + get_player_list())
else:
    player = st.sidebar.selectbox("Player", ["Whole team"] + get_player_list(team))

if team == "All teams" and player == "All players":
    page = "league"
elif team != "All teams" and player == "Whole team":
    page = "team"
else:
    page = "player"

if page == "league":
    show_explorer_control(kind="league")
    show_league_view()
elif page == "team":
    show_explorer_control(kind="team")
    show_team_view(team)
else:
    show_explorer_control(kind="player")
    show_player_view(player)