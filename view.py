import duckdb

DB_PATH = "nba_analytics.duckdb"


# ---------------------------------------------------------------------
# The formulas. They are text pieces that the views below share.
# Read them as: "per game = total / number of games".
# ---------------------------------------------------------------------

# Season totals
TOTAL_COLUMNS = """
    COUNT(DISTINCT GAME_ID)     AS Games,
    SUM(PTS) AS PTS,   SUM(FGM) AS FGM,   SUM(FGA) AS FGA,
    SUM(FG3M) AS FG3M, SUM(FG3A) AS FG3A,
    SUM(FTM) AS FTM,   SUM(FTA) AS FTA,
    SUM(REB) AS REB,   SUM(AST) AS AST,
    SUM(STL) AS STL,   SUM(BLK) AS BLK,   SUM(TOV) AS TOV
"""

# Per-game numbers and percentages (NULLIF avoids dividing by zero)
RATE_COLUMNS = """
    SUM(PTS)       * 1.0 / COUNT(DISTINCT GAME_ID) AS PPG,
    SUM(FGM)       * 1.0 / COUNT(DISTINCT GAME_ID) AS FGM_PG,
    SUM(FGA)       * 1.0 / COUNT(DISTINCT GAME_ID) AS FGA_PG,
    SUM(FG3M)      * 1.0 / COUNT(DISTINCT GAME_ID) AS FG3M_PG,
    SUM(FG3A)      * 1.0 / COUNT(DISTINCT GAME_ID) AS FG3A_PG,
    SUM(FTM)       * 1.0 / COUNT(DISTINCT GAME_ID) AS FTM_PG,
    SUM(FTA)       * 1.0 / COUNT(DISTINCT GAME_ID) AS FTA_PG,
    SUM(REB)       * 1.0 / COUNT(DISTINCT GAME_ID) AS REB_PG,
    SUM(AST)       * 1.0 / COUNT(DISTINCT GAME_ID) AS AST_PG,
    SUM(STL)       * 1.0 / COUNT(DISTINCT GAME_ID) AS STL_PG,
    SUM(BLK)       * 1.0 / COUNT(DISTINCT GAME_ID) AS BLK_PG,
    SUM(TOV)       * 1.0 / COUNT(DISTINCT GAME_ID) AS TOV_PG,
    SUM(PTS + REB + AST) * 1.0 / COUNT(DISTINCT GAME_ID) AS PRA_PG,
    SUM("MIN")     * 1.0 / COUNT(DISTINCT GAME_ID) AS MPG,
    SUM(FGM)  * 100.0 / NULLIF(SUM(FGA), 0)  AS FG_PCT,
    SUM(FG3M) * 100.0 / NULLIF(SUM(FG3A), 0) AS FG3_PCT,
    SUM(FTM)  * 100.0 / NULLIF(SUM(FTA), 0)  AS FT_PCT,
    SUM(FG3A) * 100.0 / NULLIF(SUM(FGA), 0)  AS FG3A_RATE,
    (SUM(FGM) + 0.5 * SUM(FG3M)) * 100.0 / NULLIF(SUM(FGA), 0) AS EFG_PCT,
    SUM(PTS)  * 100.0 / NULLIF(2 * (SUM(FGA) + 0.44 * SUM(FTA)), 0) AS TS_PCT,
    SUM(PTS) * 36.0 / NULLIF(SUM("MIN"), 0) AS PTS_P36,
    SUM(REB) * 36.0 / NULLIF(SUM("MIN"), 0) AS REB_P36,
    SUM(AST) * 36.0 / NULLIF(SUM("MIN"), 0) AS AST_P36,
    SUM(PTS + REB + AST) * 36.0 / NULLIF(SUM("MIN"), 0) AS PRA_P36,
    SUM(STL) * 36.0 / NULLIF(SUM("MIN"), 0) AS STL_P36,
    SUM(BLK) * 36.0 / NULLIF(SUM("MIN"), 0) AS BLK_P36,
    SUM(STL + BLK) * 1.0 / COUNT(DISTINCT GAME_ID) AS STOCKS_PG,
    SUM(STL + BLK) * 36.0 / NULLIF(SUM("MIN"), 0) AS STOCKS_P36,
"""


def create_views(db_path=DB_PATH):
    """Saves all the views inside the database file. Safe to run again."""
    with duckdb.connect(db_path) as con:

        # One row per player per season
        con.execute(f"""
            CREATE OR REPLACE VIEW player_season AS
            SELECT SEASON,
                   PLAYER_ID,
                   PLAYER_NAME AS Player,
                   MODE(TEAM_ABBREVIATION) AS Team,
                   {TOTAL_COLUMNS},
                   {RATE_COLUMNS}
            FROM player_games
            GROUP BY SEASON, PLAYER_ID, PLAYER_NAME
        """)

        # One row per team per season
        con.execute(f"""
            CREATE OR REPLACE VIEW team_season AS
            SELECT SEASON,
                   TEAM_ABBREVIATION AS Team,
                   COUNT(DISTINCT CASE WHEN WL = 'W' THEN GAME_ID END) AS WINS,
                   COUNT(DISTINCT CASE WHEN WL = 'L' THEN GAME_ID END) AS LOSSES,
                   COUNT(DISTINCT CASE WHEN WL = 'W' THEN GAME_ID END) * 100.0
                       / COUNT(DISTINCT GAME_ID) AS WIN_PCT,
                   {TOTAL_COLUMNS},
                   {RATE_COLUMNS}
            FROM player_games
            GROUP BY SEASON, TEAM_ABBREVIATION
        """)

        # One row per season: league-wide numbers (per team, per game).
        # Every game has two teams, so: total / (games x 2).
        con.execute("""
            CREATE OR REPLACE VIEW league_season AS
            SELECT SEASON,
                   COUNT(DISTINCT TEAM_ABBREVIATION) AS Teams,
                   COUNT(DISTINCT GAME_ID) AS Games,
                   SUM(PTS)  * 1.0 / (COUNT(DISTINCT GAME_ID) * 2) AS PPG,
                   SUM(FG3A) * 1.0 / (COUNT(DISTINCT GAME_ID) * 2) AS FG3A_PG,
                   SUM(FG3M) * 100.0 / NULLIF(SUM(FG3A), 0) AS FG3_PCT,
                   (SUM(FGM) + 0.5 * SUM(FG3M)) * 100.0 / NULLIF(SUM(FGA), 0) AS EFG_PCT,
                   SUM(PTS)  * 100.0 / NULLIF(2 * (SUM(FGA) + 0.44 * SUM(FTA)), 0) AS TS_PCT
            FROM player_games
            GROUP BY SEASON
        """)

        # Points allowed per game = the OTHER team's points in the same game
        con.execute("""
            CREATE OR REPLACE VIEW team_opponent_points AS
            WITH team_game AS (
                SELECT SEASON, GAME_ID, TEAM_ABBREVIATION AS Team, SUM(PTS) AS PTS
                FROM player_games
                GROUP BY SEASON, GAME_ID, TEAM_ABBREVIATION
            )
            SELECT mine.SEASON, mine.Team, AVG(other.PTS) AS OPP_PPG
            FROM team_game AS mine
            JOIN team_game AS other
              ON other.GAME_ID = mine.GAME_ID AND other.Team <> mine.Team
            GROUP BY mine.SEASON, mine.Team
        """)

        # Estimated defensive rating of a player: opponent points per 100 possessions
        # in the games he played, weighted by his minutes. Lower is better.
        # It mostly reflects TEAM defense while he plays. MINUTES = total minutes.
        con.execute("""
            CREATE OR REPLACE VIEW player_def_rating AS
            WITH team_game AS (
                SELECT SEASON, GAME_ID, TEAM_ABBREVIATION AS Team,
                       SUM(PTS) AS PTS,
                       SUM(FGA) + 0.44 * SUM(FTA) - SUM(OREB) + SUM(TOV) AS POSS
                FROM player_games
                GROUP BY SEASON, GAME_ID, TEAM_ABBREVIATION
            ),
            game_drtg AS (
                SELECT mine.SEASON, mine.GAME_ID, mine.Team,
                       other.PTS * 100.0 / NULLIF((mine.POSS + other.POSS) / 2, 0) AS DRTG
                FROM team_game AS mine
                JOIN team_game AS other
                  ON other.GAME_ID = mine.GAME_ID AND other.Team <> mine.Team
            )
            SELECT p.SEASON,
                   p.PLAYER_ID,
                   SUM(p."MIN" * g.DRTG) / SUM(p."MIN") AS DEF_RAT,
                   SUM(p."MIN") AS MINUTES
            FROM player_games AS p
            JOIN game_drtg AS g
              ON g.SEASON = p.SEASON AND g.GAME_ID = p.GAME_ID AND g.Team = p.TEAM_ABBREVIATION
            WHERE p."MIN" > 0
            GROUP BY p.SEASON, p.PLAYER_ID
        """)

    print("Views saved: \nplayer_season, \nteam_season, \nleague_season, \nteam_opponent_points, \nplayer_def_rating")


if __name__ == "__main__":
    create_views()