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

import os
import duckdb
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from nba_api.stats.static import teams as nba_teams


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

# Make the page be flexible to vary sizes.
st.markdown(
    "<style>[data-testid='stMetricValue'] { font-size: clamp(1.3rem, 2vw, 2.2rem) !important; text-overflow: clip !important; }</style>",
    unsafe_allow_html=True,
)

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
EFFICIENCY_LABELS = {
    "top_right": "High Volume, High Efficiency",
    "top_left": "Low Volume, High Efficiency",
    "bottom_right": "High Volume, Low Efficiency",
    "bottom_left": "Low Volume, Low Efficiency",
}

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
    "Points per game":      ("PPG",     True),
    "Rebounds per game":    ("REB_PG",  True),
    "Assists per game":     ("AST_PG",  True),
    "Steals per game":      ("STL_PG",  True),
    "Blocks per game":      ("BLK_PG",  True),
    "FG%":                  ("FG_PCT",  True),
    "FGA per game":         ("FGA_PG",   True),
    "FGM per game":         ("FGM_PG",   True),
    "3P%":                  ("FG3_PCT", True),
    "3PA per game":         ("FG3A_PG",  True),
    "3PM per game":         ("FG3M_PG",  True),
    "Turnovers per Game":   ("TOV_PG",  False), # fewer turnovers is better
    "True shooting %":      ("TS_PCT",  True),
    "eFG%":                 ("EFG_PCT", True),
    "STOCKS per game":      ("STOCKS_PG",  True),
    "Defensive Rating":     ("DEF_RAT", False), # fewer Def. Rat. is better
    "PTS+REB+AST per game": ("PRA_PG",  True),
}


# Choices for 'team_stats_explorer'.
TEAM_STAT_CHOICES = {
    "Points per game":      ("PPG",     True),
    "Points allowed":       ("OPP_PPG", False),  # lower is better
    "Win%":                 ("WIN_PCT", True),
    "Rebounds per game":    ("REB_PG",  True),
    "Assists per game":     ("AST_PG",  True),
    "Steals per game":      ("STL_PG",  True),
    "Blocks per game":      ("BLK_PG",  True),
    "FG%":                  ("FG_PCT",  True),
    "FGA per game":         ("FGA_PG",   True),
    "FGM per game":         ("FGM_PG",   True),
    "3P%":                  ("FG3_PCT", True),
    "3PA per game":         ("FG3A_PG",  True),
    "3PM per game":         ("FG3M_PG",  True),
    "Turnovers per Game":   ("TOV_PG",  False),  # fewer turnovers is better
    "True shooting %":      ("TS_PCT",  True),
    "eFG%":                 ("EFG_PCT", True),
    "STOCKS per game":      ("STOCKS_PG",  True),
}

# Shot Types
SHOT_TYPES = ["Rim", "Paint (non-rim)", "Mid-range", "Corner 3", "Above-the-break 3"]
SHOT_COLORS = [GREEN, GOLD, "#B388FF", "#75AAE3", "#4A7FC1"]


# =====================================================================
# 2. DATABASE
# Every function below asks DuckDB one question and returns a table.
# =====================================================================

# Criteria
# MIN_PTS_MVP = 100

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
                   MAX(WL)      AS WL,
                   SUM(PTS)     AS PTS,
                   SUM(REB)     AS REB,
                   SUM(AST)     AS AST,
                   SUM(FGM)     AS FGM,
                   SUM(FGA)     AS FGA,
                   SUM(FTM)     AS FTM,
                   SUM(FTA)     AS FTA,
                   SUM(FG3M)    AS FG3M,
                   SUM(FG3A)    AS FG3A,
                   SUM(STL)     AS STL,
                   SUM(BLK)     AS BLK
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
                    SUM(PTS) * 100.0 / (2 * (SUM(FGA) + 0.44 * SUM(FTA))) AS LEAGUE_TS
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


def get_league_efficiency():
    """One row per team: 3PA per game and eFG% (for the quadrant chart)."""
    return query(
        """
        SELECT TEAM, FGA_PG, EFG_PCT
        FROM team_season
        WHERE SEASON = ?
        """,
        [selected_szn],
    )


def get_league_profile():
    return query(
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


def get_player_profile(season):
    profile = query(
        """
        SELECT p.*, d.DEF_RAT
        FROM player_season AS p
        LEFT JOIN player_def_rating AS d
            ON p.SEASON = d.SEASON
            AND p.PLAYER_ID = d.PLAYER_ID
        WHERE p.SEASON = ? AND p.Games >= 8
        """,
        [season],
    )
    
    profile.loc[profile["FGA"] < 30, "FG_PCT"] = None
    profile.loc[profile["FG3A"] < 30, "FG3_PCT"] = None
    profile.loc[profile["FTA"] < 15, "FT_PCT"] = None
    return profile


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
                 SELECT SHOT_TYPE, SUM(FGA) AS FGA
                 FROM player_shot_zones
                 WHERE SEASON = ? AND PLAYER_ID = ?
                 GROUP BY SHOT_TYPE
                 """,
                 [selected_szn, get_player_id(player)],
                )
    
    
def get_mvp_table():
    """One row per player: PPG and TS% for player with at least 100 points in szn"""
    return query("""
                 SELECT *
                 FROM player_season
                 WHERE SEASON = ? AND Games >= 8 AND PTS >= 100
                 ORDER BY PPG DESC
                 LIMIT 20
                 """,
                 [selected_szn]
                 )
    

def get_dpoy_table():
    """One row per player: STOCKS and DEF_RAT"""
    return query("""
                    SELECT p.Player, p.PLAYER_ID, p.Games, p.STOCKS_PG,
                           d.DEF_RAT
                    FROM player_season AS p
                    INNER JOIN player_def_rating AS d
                        ON p.SEASON = d.SEASON
                        AND p.PLAYER_ID = d.PLAYER_ID
                    WHERE p.SEASON = ? AND p.Games >= 8 AND p.STOCKS_PG >= 1.5 AND d.DEF_RAT IS NOT NULL
                    ORDER BY d.DEF_RAT ASC
                    LIMIT 20
                    """,
                    [selected_szn]
                    )


# def get_award_table():
#     return query("""
#                     SELECT *
#                     FROM player_season
#                     WHERE SEASON = ? AND Games >= ? AND MPG >= ?
#                     """,
#                     [selected_szn, min_games, min_mpg]
#                     )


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


def player_headshot_url(player):
    player_id = get_player_id(player)
    if player_id is None:
        return None
    return f"https://cdn.nba.com/headshots/nba/latest/260x190/{player_id}.png"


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


def team_metric_rank(box, label, value, rank_column, profile, team, higher_is_better=True):
    """A Streamlit metric card with 'Rank X of 30' written under it."""
    
    box.metric(label, value)
    rank = team_rank(profile, rank_column, team, higher_is_better)
    box.caption(f"Rank {rank} of {len(profile)}")
    
    
def player_metric_rank(box, label, value, rank_column, profile, player, higher_is_better=True):
    """A Streamlit metric card with 'Rank X of N' written under it."""
    
    box.metric(label, value)
    rank, total = player_rank(profile, rank_column, player, higher_is_better)
    
    if rank is not None:
        box.caption(f"Rank {rank} of {total}")
    elif player not in profile["Player"].values:
        box.caption(f"Rank unavailable (>=8 game played)")
    else:
        box.caption(f"Not enough attempts")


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


def add_quadrant_background(fig, df, x_col, y_col, invert_x=False, invert_y=False, show=True):
    """Colors the four corners by position: right = higher X, top = higher Y.
    The colors are drawn in data coordinates, so they stay correct when an axis is flipped."""
    
    if not show or df.empty:
        return

    x_med = df[x_col].median()
    y_med = df[y_col].median()
    x_lo, x_hi = df[x_col].min(), df[x_col].max()
    y_lo, y_hi = df[y_col].min(), df[y_col].max()
    x_pad, y_pad = (x_hi - x_lo) * 0.05, (y_hi - y_lo) * 0.05
    x_lo, x_hi, y_lo, y_hi = x_lo - x_pad, x_hi + x_pad, y_lo - y_pad, y_hi + y_pad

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


# =====================================================================
# 4. CHARTS
# Each function receives data and returns a plotly figure.
# =====================================================================

def rolling_chart(df, bar_col, line_col, y_title, height=500):
    """Bars for each game + a line for the 5-game average."""
    
    fig = go.Figure()
    fig.add_bar(x=df["GAME_DATE"], y=df[bar_col], name="Per game", opacity=0.5)
    fig.add_scatter(x=df["GAME_DATE"], y=df[line_col], mode="lines",
                    name="5-game average", line=dict(width=3))
    fig.update_layout(yaxis_title=y_title, height=height,
                      legend=dict(orientation="h", y=1.1))
    return fig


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
                      legend=dict(orientation="h", y=1.1))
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
                      hovermode="x unified", legend=dict(orientation="h", y=1.1))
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
    x_span = (df[x_col].max() - df[x_col].min()) or 1.0
    y_span = (df[y_col].max() - df[y_col].min()) or 1.0

    if show_images:
        # Leave 8% room around the data, so images at the edge are not cut off
        x_limits = [df[x_col].min() - x_span * 0.08, df[x_col].max() + x_span * 0.08]
        y_limits = [df[y_col].min() - y_span * 0.08, df[y_col].max() + y_span * 0.08]
        if invert_x:
            x_limits.reverse()              # reversed axis = lower is better
        if invert_y:
            y_limits.reverse()
        fig.update_xaxes(range=x_limits)
        fig.update_yaxes(range=y_limits)

        size = 0.11 if has_highlight else 0.075     # bigger image for a single highlighted item
        image_rows = picked if has_highlight else df
        no_image_x, no_image_y = [], []             # dots without a picture

        for _, row in image_rows.iterrows():
            if kind == "team":
                url = team_logo_url(row[label_col])
            elif has_id_column:                     # player, PLAYER_ID is in the table
                url = f"https://cdn.nba.com/headshots/nba/latest/260x190/{int(row[id_col])}.png"
            else:                                   # player, look the ID up from the name
                url = player_headshot_url(row[label_col])

            if url is None:                         # no picture found: keep a visible dot
                no_image_x.append(row[x_col])
                no_image_y.append(row[y_col])
                continue
            fig.add_layout_image(dict(
                source=url, xref="x", yref="y",
                x=row[x_col], y=row[y_col],
                sizex=x_span * size, sizey=y_span * size,
                xanchor="center", yanchor="middle",
                opacity=1.0, layer="above",
            ))

        if no_image_x:
            fig.add_scatter(x=no_image_x, y=no_image_y, mode="markers",
                            marker=dict(size=10, color="#9AA0A6"),
                            showlegend=False, hoverinfo="skip")
    else:
        if invert_x:
            fig.update_xaxes(autorange="reversed")
        if invert_y:
            fig.update_yaxes(autorange="reversed")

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
    fig.update_layout(height=height,
                      margin=dict(l=5, r=5, t=20, b=40),
                      xaxis_title=x_title, 
                      yaxis_title=y_title,
                      legend=dict(orientation="h", y=1.1))
    
    add_quadrant_background(fig, df, x_col, y_col, invert_x=invert_x, invert_y=invert_y)
    
    return fig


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
        legend=dict(orientation="h", y=-0.1),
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
                      legend=dict(orientation="h", y=1.2),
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
        
    fig.update_layout(barmode="stack", 
                      height=90 + row_height * len(labels),
                      bargap=0.15,
                      xaxis=dict(range=[0, 100], ticksuffix="%"),
                      yaxis=dict(type="category", range=[n - 0.5, -0.5],
                                 showticklabels= not any(has_logos)),
                      legend=dict(orientation="h",
                                  xanchor="left", x=0,
                                  yanchor="bottom", y=1.0),
                      margin=dict(t=50, b=30, l=60, r=10),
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
                          y=1.02,
                          xanchor="center",
                          x=0.5
                        ),
                        margin=dict(l=15, r=15, t=35, b=25))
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
            with box:
                st.metric(label, "N/A")
            continue
        
        # 'WINS' matter in only tie-breaker sitaution
        best = valid_teams.sort_values([column, "WINS"], ascending=[not highest, False]).iloc[0]
        leader_abbr = best["Team"]
        
        with box:
            text_col, logo_col = st.columns([2, 1.5], gap="small", vertical_alignment="center")
            text_col.metric(label, leader_abbr)
            logo_col.image(team_logo_url(leader_abbr), width=60)
            st.caption(fmt.format(best[column]))   
    
    # Player Leader
    st.divider()
    st.subheader(f"{selected_szn} Season Player Leaders", help="at least 8 games played")
    
    p_profile = get_player_profile(selected_szn)
    team_games = p_profile["Games"].max()
    p_profile.loc[p_profile["FG3M_PG"] * p_profile["Games"] < team_games, "FG3_PCT"] = None     # official NBA rule
    p_leaders = [
        ("Scoring Leader",  "PPG",       True, "{:.1f} PPG"),
        ("Rebounds Leader", "REB_PG",    True, "{:.1f} RPG"),
        ("Assists Leader",  "AST_PG",    True, "{:.1f} APG"),
        ("Best 3P%",        "FG3_PCT",   True, "{:.1f}%"),
        ("Stocks Leader",   "STOCKS_PG", True, "{:.1f} STL+BLK"),
    ]
    for box, (label, column, highest, fmt) in zip(st.columns(len(p_leaders)), p_leaders):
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


def show_league_stats_explorer():
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    with left:
        st.header("League Stats Explorer")
        st.caption("Compare all 30 teams across any two stats.")
    with right:
        show_logos = st.toggle("Show team logos", value=True, key="league_explorer_logos")

    x_label = st.session_state["explorer_x"]
    y_label = st.session_state["explorer_y"]

    x_col, x_higher = TEAM_STAT_CHOICES[x_label]
    y_col, y_higher = TEAM_STAT_CHOICES[y_label]

    table = get_league_profile().dropna(subset=[x_col, y_col])
    if table.empty:
        st.info("No team data available for these stats.")
        return

    x_top = "Higher" if x_higher else "Lower"
    x_bot = "Lower"  if x_higher else "Higher"
    y_top = "higher" if y_higher else "lower"
    y_bot = "lower"  if y_higher else "higher"

    fig = quadrant_chart(
        table,
        x_col=x_col, y_col=y_col,
        kind="team",
        label_col="Team",
        x_title=x_label,
        y_title=y_label,
        quadrant_labels={
            "top_right":    f"{x_top} {x_label}, {y_top} {y_label}",
            "top_left":     f"{x_bot} {x_label}, {y_top} {y_label}",
            "bottom_right": f"{x_top} {x_label}, {y_bot} {y_label}",
            "bottom_left":  f"{x_bot} {x_label}, {y_bot} {y_label}",
        },
        split="median",
        show_images=show_logos,
        show_labels=not show_logos,
        highlight=None,
        hover_others=True,
        invert_x=not x_higher,
        invert_y=not y_higher,
        hover_cols=["WINS"],
        height=600,
    )
    show_chart(fig, shrink=False)
  

def show_league_efficiency_section():
    st.subheader(f"League-wide Efficiency Field Goal PCT (eFG%)",
                 help= "eFG% = FGM + (0.5 × 3PM) / FGA")
    st.caption(f"Dividing lines by league median.")

    fig = quadrant_chart(
        get_league_efficiency(), 
        x_col="FGA_PG", y_col="EFG_PCT", 
        kind="team",
        label_col="Team",
        x_title="FGA per game", 
        y_title="eFG%",
        quadrant_labels=EFFICIENCY_LABELS, 
        split="median",
        show_images=True,
        height=650
    )
    
    return show_chart(fig)


def show_league_shot_type():
    st.subheader("Shot Type Mix by Team")
    st.caption("Share of all field goal attempts by shot type")
    
    table = get_all_team_shot_types()
    rows = {"League": shot_shares(get_league_shot_types())}
    team_rows = {team: shot_shares(group) for team, group in table.groupby("Team")}
    for team in sorted(team_rows, key=lambda t: team_rows[t]["Rim"], reverse=True):
        rows[team] = team_rows[team]

    with st.expander("Click to Expand", expanded=not COMPACT):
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
    st.header("Risers and Fallers")

    previous_season = get_previous_season()
    if previous_season is None:
        st.info("This is the oldest season in the database, so there is nothing to compare it with.")
        return

    st.caption(f"{selected_szn} compared with {previous_season}. Points + Rebounds + Assists per game"
               ",  Early in a season the numbers move a lot.")

    movers = get_movers(previous_season)
    risers = movers[movers["Change"] > 0].nlargest(5, "Change")
    fallers = movers[movers["Change"] < 0].nsmallest(5, "Change")

    st.markdown("#### Most Improved")
    if risers.empty:
        st.caption("No players to show.")
    else:
        width = [1.25] + [1] * (len(risers) - 1)
        for place, (box, (_, row)) in enumerate(zip(st.columns(width), risers.iterrows()), start=1):
            with box:
                if place == 1:
                    st.image(player_headshot_url(row['Player']), width=180)
                elif place != 1:
                    st.image(player_headshot_url(row['Player']), width=120)
                st.metric(f"#{place} {row['Player']}",
                          f"{row['PRA_PG']:.1f}",
                          delta=f"{row['Change']:+.1f} PRA vs {previous_season}",
                          delta_color="normal",
                          help=f"{row['Team']}  |  Last season {row['Before']:.1f} per game")

    st.markdown("#### Biggest Drop")
    if fallers.empty:
        st.caption("No players to show.")
    else:
        width = [1.25] + [1] * (len(fallers) - 1)
        for place, (box, (_, row)) in enumerate(zip(st.columns(width), fallers.iterrows()), start=1):
            with box:
                if place == 1:
                    st.image(player_headshot_url(row['Player']), width=180)
                elif place != 1:
                    st.image(player_headshot_url(row['Player']), width=120)
                st.metric(f"#{place} {row['Player']}",
                          f"{row['PRA_PG']:.1f}",
                          delta=f"{row['Change']:+.1f} PRA vs {previous_season}",
                          delta_color="normal",
                          help=f"{row['Team']}  |  Last season {row['Before']:.1f} per game")


def show_league_view():
    
    show_league_header()
    st.divider()
    show_league_stats_explorer()
    st.divider()
    st.header("Award Racing Section")
    show_league_award_chase_section()
    st.divider()
    show_league_movers_section()
    st.divider()
    show_league_shot_type()
    

# =================================
# ---------- Team page ----------
# =================================

def show_team_header(team, games, profile):
    wins = int((games["WL"] == "W").sum())
    losses = len(games) - wins
    three_point_pct = games["FG3M"].sum() / games["FG3A"].sum() * 100

    left, right = st.columns([2, 1], gap="small", vertical_alignment="center")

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
        team_metric_rank(f, "Team 3P%",          f"{three_point_pct:.1f}%",     "FG3_PCT", profile, team)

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
    
    x_col, x_higher = TEAM_STAT_CHOICES[x_label]
    y_col, y_higher = TEAM_STAT_CHOICES[y_label]

    table = get_player_profile(selected_szn)
    table = table[(table["Team"] == team) & (table["MPG"] >= min_mpg)]
    table = table.dropna(subset=[x_col, y_col])

    if table.empty:
        st.info("No players match these filters.")
        return

    x_top = "Higher" if x_higher else "Lower"
    x_bot = "Lower"  if x_higher else "Higher"
    y_top = "higher" if y_higher else "lower"
    y_bot = "lower"  if y_higher else "higher"

    fig = quadrant_chart(
        table,
        x_col=x_col, y_col=y_col,
        kind="player",
        label_col="Player",
        x_title=x_label,
        y_title=y_label,
        quadrant_labels={
            "top_right":    f"{x_top} {x_label}, {y_top} {y_label}",
            "top_left":     f"{x_bot} {x_label}, {y_top} {y_label}",
            "bottom_right": f"{x_top} {x_label}, {y_bot} {y_label}",
            "bottom_left":  f"{x_bot} {x_label}, {y_bot} {y_label}",
        },
        split="median",
        show_images=True,
        show_labels=show_names,
        highlight=None,
        hover_others=True,
        invert_x=not x_higher,
        invert_y=not y_higher,
        hover_cols=["MPG", "Games"],
        height=550,
    )
    show_chart(fig, shrink=False)


def show_team_efficiency_section(team):
    st.subheader("Team Efficiency Field Goal (eFG%)")
    st.caption("Compare the team's eFG% with all other teams. Dividing lines by league median")

    fig = quadrant_chart(
        get_league_efficiency(), x_col="FGA_PG", y_col="EFG_PCT",
        kind="team",
        label_col="Team",
        x_title="FGA per game", 
        y_title="eFG%",
        quadrant_labels=EFFICIENCY_LABELS, 
        split="median",
        show_images=True,
        highlight=team,
        height=600
    )
    show_chart(fig)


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
    left, right = st.columns([2, 1], gap="medium", vertical_alignment="center")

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
        three_point_share = games["FG3A"].sum() / games["FGA"].sum() * 100

        a, b, c = st.columns(3, gap="small")
        team_metric_rank(a, "3PM per game", f"{games['FG3M'].mean():.1f}", "FG3M_PG", profile, team)
        team_metric_rank(b, "3PA per game", f"{games['FG3A'].mean():.1f}", "FG3A_PG", profile, team)
        team_metric_rank(c, "3PT share",    f"{three_point_share:.1f}%",   "FG3A_RATE", profile, team)

        st.caption(" ")
        st.caption("Top 5 3-Pointer Shooters")
        shooters = get_team_three_point_shooters(team)
        fig = player_bar_chart(shooters, ["3PM per game", "Missed"],
                               total_col="3PA per game", total_label="FG3A")
        show_chart(fig)


def show_team_defense_section(team, games, profile):
    left, right = st.columns([2, 1], gap="medium", vertical_alignment="center")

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
    show_team_shooting_section(games)
    show_team_shot_type(team)
    st.divider()
    show_team_three_point_section(team, games, profile)
    st.divider()
    show_team_defense_section(team, games, profile)


# =================================
# ---------- Player page ----------
# =================================

def show_player_header(player, games, profile):
    headshot_url = player_headshot_url(player)
    
    left, right = st.columns([1.5, 3], gap="large", vertical_alignment="center")
    with left:
        teams = " / ".join(games["TEAM_ABBREVIATION"].dropna().unique())
        st.header(player)
        st.caption(f"{teams} | {len(games)} games played")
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
        
        player_metric_rank(row1[0], "FG%", FG_pct, "FG_PCT", profile, player)
        player_metric_rank(row1[1], "3P%", three_point_pct, "FG3_PCT", profile, player)
        player_metric_rank(row1[2], "FT%", FT_pct, "FT_PCT", profile, player)
        player_metric_rank(row2[0], "PTS per game", f"{games['PTS'].mean():.1f}", "PPG", profile, player)
        player_metric_rank(row2[1], "REB per game", f"{games['REB'].mean():.1f}", "REB_PG", profile, player)
        player_metric_rank(row2[2], "AST per game", f"{games['AST'].mean():.1f}", "AST_PG", profile, player)
    
    st.subheader(f"{selected_szn} Season Game-by-Game Stats")
    st.dataframe(games, width="stretch", height=200, hide_index=True)


def show_player_shooting_section(player, games):
    st.subheader(f"{player}'s Shooting, game by game")
    st.caption("🟩Green for Made, ⬛Grey for Missed")

    fig = stack_chart(
        games, "GAME_DATE", ["FGM", "FGMissed"], 
        names=["Made", "Missed"],
        line_col=["ROLLING_5G_FGA", "ROLLING_5G_FGM"],
        line_name=["5-game avg attempts", "5-game avg makes"],
        y_title="Field goals",
    )
    show_chart(fig)


def show_player_three_point_section(player, games, profile):
    left, right = st.columns([2, 1], gap="medium", vertical_alignment="center")
    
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
        three_point_share = games["FG3A"].sum() / games["FGA"].sum() * 100

        a, b, c = st.columns(3, gap="small")
        player_metric_rank(a, "3PM per game", f"{games['FG3M'].mean():.1f}", "FG3M_PG", profile, player)
        player_metric_rank(b, "3PA per game", f"{games['FG3A'].mean():.1f}", "FG3A_PG", profile, player)
        player_metric_rank(c, "3PT share",    f"{three_point_share:.1f}%",   "FG3A_RATE", profile, player)

        player_team = games["TEAM_ABBREVIATION"].iloc[-1] if team == "All teams" else team
        
        st.caption("")
        st.caption(f"{player_team} Top 5 3-Pointer Shooters")
        shooters = get_team_three_point_shooters(player_team)
        fig = player_bar_chart(shooters, ["3PM per game", "Missed"],
                                total_col="3PA per game", total_label="FG3A")
        show_chart(fig)
    return 


def show_player_defense_section(player, games, profile):
    left, right = st.columns([2, 1], gap="medium", vertical_alignment="center")
    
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
    

def show_player_shot_type(player):
    left, right = st.columns([1, 3], gap="medium", vertical_alignment="center")
    with left:
        st.subheader("Shot Types Taken")
        st.caption(f"Share of {player}'s Field Goal Attempts by shot types")
    with right:
        table = get_player_shot_types(player)
        if table.empty:
            st.info("No shot-zone data for this player and season.")
            return
            
        rows = {player: shot_shares(table)}

        show_chart(shot_type_chart(rows, use_logos=True, row_height=80))


def show_player_stats_explorer(highlight=None):
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    with left:
        if highlight:
            st.header(f"{highlight} Stats Comparison")
        else:
            st.header("Player Stats Explorer")
            st.caption("Pick any two stats to show the relation.")
            
    with right:
        show_names = st.toggle("Show names on the dots", value=False, key="explorer_names")
        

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
        
    x_top = "Higher" if x_higher else "Lower"
    x_bot = "Lower"  if x_higher else "Higher"
    y_top = "higher" if y_higher else "lower"
    y_bot = "lower"  if y_higher else "higher"

    fig = quadrant_chart(
        table,
        x_col=x_col, y_col=y_col,
        kind="player",
        label_col="Player",
        x_title=x_label,
        y_title=y_label,
        quadrant_labels={
            "top_right":    f"{x_top} {x_label}, {y_top} {y_label}",
            "top_left":     f"{x_bot} {x_label}, {y_top} {y_label}",
            "bottom_right": f"{x_top} {x_label}, {y_bot} {y_label}",
            "bottom_left":  f"{x_bot} {x_label}, {y_bot} {y_label}",
        },
        split="median",
        show_images=False,
        show_labels=show_names,
        highlight=highlight,
        hover_others=highlight is None,     # non-selected player cannot be hovered on the page
        invert_x=not x_higher,
        invert_y=not y_higher,
        hover_cols=["MPG", "Games"],
        height=550,
    )
    show_chart(fig, shrink=False)


def show_player_view(player):
    
    games = get_player_games(player)
    profile = get_player_profile(selected_szn)
    
    show_player_header(player, games, profile)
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
        return
    
    labels = list(PLAYER_STAT_CHOICES)
    default_mpg = 5 if kind == "team" else 15
    st.sidebar.selectbox("X axis", labels,
                         index=labels.index("FGA per game"), key="explorer_x")
    st.sidebar.selectbox("Y axis", labels,
                         index=labels.index("eFG%"), key="explorer_y")
    st.sidebar.slider("Minimum minutes per game", 0, 36, default_mpg, key="explorer_mpg")


# check if user device is phone
COMPACT = is_compact_layout()

selected_szn = st.sidebar.selectbox("Season", get_season_list())

team = st.sidebar.selectbox("Team", ["All teams"] + get_team_list())

if team == "All teams":
    player = st.sidebar.selectbox("Player", ["All players"] + get_player_list())
else:
    player = st.sidebar.selectbox("Player", ["Whole team"] + get_player_list(team))

if COMPACT:
    st.markdown("""
        <style>
        [data-testid="stMainBlockContainer"] { 
            padding-top: 4.5rem !important; 
            padding-left: 0.75rem !important; 
            padding-right: 0.75rem !important; 
            padding-bottom: 3rem !important;
            }
        [data-testid="stMetricValue"] { font-size: 1.6rem; }
        h1 { font-size: 1.8rem; } h2 { font-size: 1.5rem; } h3 { font-size: 1.2rem; }
        </style>
        """, unsafe_allow_html=True)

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