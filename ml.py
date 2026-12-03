"""
ML & Predictive Analytics for NBA Stats Explorer
====================================================================
Organized into:
    1. DATABASE     ML-specific DuckDB queries
    2. PLAYER ML    Player Twins (Cosine Similarity) & Archetypes (K-Means + PCA)
    3. TEAM ML      Total Wins Forecast (Ridge), Matchup Predictor (Logistic),
                    and Weakness / Trade Fit Finder
"""

import os
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

DB_PATH = "./nba_analytics.duckdb"
SHOT_TYPES = ["Rim", "Paint (non-rim)", "Mid-range", "Corner 3", "Above-the-break 3"]


# =====================================================================
# 1. DATABASE
# =====================================================================

def query(sql, params=None):
    """Run a query using the database file's modified time in the cache key."""
    return _run_query(sql, params, os.path.getmtime(DB_PATH))


@st.cache_data
def _run_query(sql, params, db_modified):
    connection = duckdb.connect(DB_PATH, read_only=True)
    try:
        return connection.execute(sql, params or []).df()
    finally:
        connection.close()


def get_similarity_pool(season=None):
    """Per-36 stats, shooting profile, and shot-zone shares for player similarity."""
    zone_filter = "" if season is None else "WHERE SEASON = ?"
    season_filter = "" if season is None else "p.SEASON = ? AND"
    params = [] if season is None else [season, season]

    return query(
        f"""
        WITH zone_totals AS (
            SELECT SEASON,
                   PLAYER_ID,
                   SUM(FGA) AS ZONE_FGA,
                   SUM(CASE WHEN SHOT_TYPE = 'Rim' THEN FGA ELSE 0 END)               AS RIM_FGA,
                   SUM(CASE WHEN SHOT_TYPE = 'Paint (non-rim)' THEN FGA ELSE 0 END)   AS PAINT_FGA,
                   SUM(CASE WHEN SHOT_TYPE = 'Mid-range' THEN FGA ELSE 0 END)         AS MID_FGA,
                   SUM(CASE WHEN SHOT_TYPE = 'Corner 3' THEN FGA ELSE 0 END)          AS CORNER3_FGA,
                   SUM(CASE WHEN SHOT_TYPE = 'Above-the-break 3' THEN FGA ELSE 0 END) AS ATB3_FGA
            FROM player_shot_zones
            {zone_filter}
            GROUP BY SEASON, PLAYER_ID
        )
        SELECT p.SEASON,
               p.PLAYER_ID,
               p.Player,
               p.Team,
               p.Games,
               p.FGA,
               p.MPG,
               p.PPG,
               p.REB_PG,
               p.AST_PG,
               p.PTS_P36,
               p.REB_P36,
               p.AST_P36,
               p.STL_P36,
               p.BLK_P36,
               p.TOV * 36.0 / NULLIF(p.MPG * p.Games, 0) AS TOV_P36,
               p.FG3A_RATE,
               p.FTA * 100.0 / NULLIF(p.FGA, 0)          AS FTA_RATE,
               p.TS_PCT,
               z.RIM_FGA     * 100.0 / NULLIF(z.ZONE_FGA, 0) AS RIM_SHARE,
               z.PAINT_FGA   * 100.0 / NULLIF(z.ZONE_FGA, 0) AS PAINT_SHARE,
               z.MID_FGA     * 100.0 / NULLIF(z.ZONE_FGA, 0) AS MID_SHARE,
               z.CORNER3_FGA * 100.0 / NULLIF(z.ZONE_FGA, 0) AS CORNER3_SHARE,
               z.ATB3_FGA    * 100.0 / NULLIF(z.ZONE_FGA, 0) AS ATB3_SHARE
        FROM player_season AS p
        LEFT JOIN zone_totals AS z
          ON p.SEASON = z.SEASON AND p.PLAYER_ID = z.PLAYER_ID
        WHERE {season_filter}
              p.Games >= 1 AND p.FGA > 0 AND p.MPG > 0
        """,
        params,
    )


def get_all_team_games_with_opponent():
    """One row per team game across all seasons, paired with opponent box stats."""
    return query(
        """
        WITH team_game AS (
            SELECT SEASON,
                   GAME_ID,
                   GAME_DATE,
                   TEAM_ABBREVIATION AS Team,
                   MAX(WL)           AS WL,
                   SUM(PTS)          AS PTS,
                   SUM(FGM)          AS FGM,
                   SUM(FGA)          AS FGA,
                   SUM(FG3M)         AS FG3M,
                   SUM(REB)          AS REB,
                   SUM(TOV)          AS TOV
            FROM player_games
            GROUP BY SEASON, GAME_ID, GAME_DATE, TEAM_ABBREVIATION
        )
        SELECT mine.SEASON,
               mine.GAME_ID,
               mine.GAME_DATE,
               mine.Team,
               other.Team AS OPP_TEAM,
               mine.WL,
               CASE WHEN mine.WL = 'W' THEN 1 ELSE 0 END AS WIN,
               mine.PTS,
               other.PTS AS OPP_PTS,
               (mine.PTS - other.PTS) AS MARGIN,
               (mine.FGM + 0.5 * mine.FG3M) * 100.0 / NULLIF(mine.FGA, 0)     AS EFG_PCT,
               (other.FGM + 0.5 * other.FG3M) * 100.0 / NULLIF(other.FGA, 0) AS OPP_EFG_PCT,
               mine.TOV,
               other.TOV AS OPP_TOV,
               mine.REB,
               other.REB AS OPP_REB
        FROM team_game AS mine
        JOIN team_game AS other
          ON other.GAME_ID = mine.GAME_ID
         AND other.SEASON = mine.SEASON
         AND other.Team <> mine.Team
        WHERE mine.WL IN ('W', 'L')
        ORDER BY mine.SEASON, mine.Team, mine.GAME_DATE, mine.GAME_ID
        """
    )


def get_all_team_seasons_profile():
    """All team-season stats + opponent PPG across seasons for win-driver modeling."""
    return query(
        """
        SELECT t.SEASON, t.Team, t.Games, t.WIN_PCT,
               t.FG3_PCT, t.FG3A_RATE, t.EFG_PCT, t.TS_PCT,
               t.REB_PG, t.AST_PG, t.STL_PG, t.BLK_PG, t.TOV_PG,
               o.OPP_PPG
        FROM team_season AS t
        LEFT JOIN team_opponent_points AS o
          ON t.SEASON = o.SEASON AND t.Team = o.Team
        """
    )


def get_trade_candidate_extras(season):
    """Extra shooting & defensive rating columns for trade target scoring."""
    return query(
        """
        SELECT p.PLAYER_ID, p.FG3A, p.FG3_PCT, d.DEF_RAT
        FROM player_season AS p
        LEFT JOIN player_def_rating AS d
          ON p.SEASON = d.SEASON AND p.PLAYER_ID = d.PLAYER_ID
        WHERE p.SEASON = ?
        """,
        [season],
    )


# =====================================================================
# 2. PLAYER ML (Twins & Archetypes)
# =====================================================================

TWIN_BOX_FEATURES = [
    "PTS_P36", "REB_P36", "AST_P36", "STL_P36", "BLK_P36",
    "TOV_P36", "FG3A_RATE", "FTA_RATE", "TS_PCT",
]
TWIN_ZONE_FEATURES = [
    "RIM_SHARE", "PAINT_SHARE", "MID_SHARE", "CORNER3_SHARE", "ATB3_SHARE",
]
TWIN_SHOT_COLS = dict(zip(SHOT_TYPES, TWIN_ZONE_FEATURES))


def find_player_twins(player_id, season, all_seasons=False, top_n=5):
    """Find top_n statistically similar players using z-scored cosine similarity."""
    if player_id is None:
        return None, None, "Player ID not found for this season."

    pool = get_similarity_pool(None if all_seasons else season)
    target_rows = pool[(pool["PLAYER_ID"] == player_id) & (pool["SEASON"] == season)]
    if target_rows.empty:
        return None, None, "Not enough game data for this player yet."

    target = target_rows.iloc[0]
    min_games = 8 if pool["Games"].max() >= 8 else 3
    if target["Games"] < min_games:
        return target, None, f"Not enough games played (>={min_games} games required)."

    qualified = pool[
        (pool["PLAYER_ID"] != player_id)
        & (pool["Games"] >= min_games)
        & (pool["MPG"] >= 10)
        & (pool["FGA"] >= 20)
    ].copy()

    use_zones = target[TWIN_ZONE_FEATURES].notna().all()
    features = TWIN_BOX_FEATURES + (TWIN_ZONE_FEATURES if use_zones else [])
    qualified = qualified.dropna(subset=features)

    # Fall back to box-score features if shot-zone coverage is too sparse
    if len(qualified) < top_n and use_zones:
        features = TWIN_BOX_FEATURES
        qualified = pool[
            (pool["PLAYER_ID"] != player_id)
            & (pool["Games"] >= min_games)
            & (pool["MPG"] >= 10)
            & (pool["FGA"] >= 20)
        ].dropna(subset=features).copy()

    if qualified.empty or target[features].isna().any():
        return None, None, "Not enough qualified players to compare yet."

    combined = pd.concat([target_rows.iloc[[0]], qualified], ignore_index=True)
    X = combined[features].astype(float).to_numpy()
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0
    Z = (X - means) / stds

    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    U = Z / norms

    sims = U[1:] @ U[0]
    qualified["Similarity"] = np.clip(sims, 0.0, 1.0) * 100.0
    twins = qualified.sort_values("Similarity", ascending=False).head(top_n)
    return target, twins, None


TWIN_FEATURE_LABELS = {
    "PTS_P36": "PTS/36",
    "REB_P36": "REB/36",
    "AST_P36": "AST/36",
    "STL_P36": "STL/36",
    "BLK_P36": "BLK/36",
    "TOV_P36": "TOV/36",
    "FG3A_RATE": "3PA%",
    "FTA_RATE": "FTA Rate",
    "TS_PCT": "TS%",
    "RIM_SHARE": "Rim%",
    "PAINT_SHARE": "Paint%",
    "MID_SHARE": "Mid-range%",
    "CORNER3_SHARE": "Corner 3%",
    "ATB3_SHARE": "ATB 3%",
}

ARCHETYPE_RULES = [
    ("Primary Creator",        lambda z: z.get("AST_P36", 0) + 0.8 * z.get("PTS_P36", 0) + 0.5 * z.get("TOV_P36", 0) - 0.5 * z.get("CORNER3_SHARE", 0)),
    ("Rim & Paint Big",        lambda z: z.get("RIM_SHARE", 0) + z.get("BLK_P36", 0) + z.get("REB_P36", 0) - z.get("FG3A_RATE", 0)),
    ("Stretch Big",            lambda z: 0.9 * z.get("REB_P36", 0) + 0.7 * z.get("BLK_P36", 0) + 0.9 * z.get("FG3A_RATE", 0) - 0.5 * z.get("AST_P36", 0)),
    ("3&D Perimeter",          lambda z: z.get("CORNER3_SHARE", 0) + 0.8 * z.get("STL_P36", 0) + 0.6 * z.get("FG3A_RATE", 0) - 0.6 * z.get("PTS_P36", 0) - 0.5 * z.get("TOV_P36", 0)),
    ("Perimeter Shot-Maker",   lambda z: 0.9 * z.get("PTS_P36", 0) + 0.8 * z.get("ATB3_SHARE", 0) + 0.5 * z.get("MID_SHARE", 0) - 0.5 * z.get("RIM_SHARE", 0)),
    ("Slasher / Finisher",     lambda z: 0.9 * z.get("RIM_SHARE", 0) + 0.8 * z.get("FTA_RATE", 0) + 0.5 * z.get("PAINT_SHARE", 0) - 0.6 * z.get("FG3A_RATE", 0)),
    ("Two-Way Connector",      lambda z: 0.7 * z.get("AST_P36", 0) + 0.7 * z.get("STL_P36", 0) + 0.5 * z.get("TS_PCT", 0) - 0.5 * z.get("PTS_P36", 0)),
    ("Mid-Range / Paint Scorer", lambda z: z.get("MID_SHARE", 0) + 0.8 * z.get("PAINT_SHARE", 0) + 0.5 * z.get("PTS_P36", 0) - 0.5 * z.get("FG3A_RATE", 0)),
]


def _fit_kmeans(X, k, n_init=8, max_iter=40, seed=42):
    """Lightweight deterministic K-Means++ clustering in NumPy."""
    rng = np.random.default_rng(seed)
    n = len(X)
    best_inertia = np.inf
    best_labels = None
    best_centroids = None

    for _ in range(n_init):
        centroids = np.empty((k, X.shape[1]), dtype=float)
        centroids[0] = X[rng.integers(n)]
        for c in range(1, k):
            d2 = ((X[:, None, :] - centroids[:c][None, :, :]) ** 2).sum(axis=2).min(axis=1)
            total = d2.sum()
            probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
            centroids[c] = X[rng.choice(n, p=probs)]

        for _ in range(max_iter):
            dists = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            labels = dists.argmin(axis=1)
            new_centroids = np.empty_like(centroids)
            for c in range(k):
                members = X[labels == c]
                if len(members) > 0:
                    new_centroids[c] = members.mean(axis=0)
                else:
                    farthest = dists.min(axis=1).argmax()
                    new_centroids[c] = X[farthest]
            if np.allclose(centroids, new_centroids, atol=1e-5):
                centroids = new_centroids
                break
            centroids = new_centroids

        inertia = ((X - centroids[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids = centroids

    return best_labels, best_centroids


def _pca_2d(X, features):
    """Project standardized features onto top 2 principal components via SVD."""
    X_c = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
    coords = U[:, :2] * S[:2]
    var_total = max(float((S ** 2).sum()), 1e-12)
    var_pct = (S[:2] ** 2) / var_total * 100.0

    axis_titles = []
    for i in range(2):
        loadings = Vt[i]
        # Keep sign consistent: strongest loading feature points positive
        if loadings[np.abs(loadings).argmax()] < 0:
            loadings = -loadings
            coords[:, i] = -coords[:, i]
        order = np.argsort(loadings)
        neg = " / ".join(TWIN_FEATURE_LABELS[features[j]] for j in order[:2])
        pos = " / ".join(TWIN_FEATURE_LABELS[features[j]] for j in order[-2:][::-1])
        axis_titles.append(f"PC{i + 1} ({var_pct[i]:.0f}% var) · {neg}  ↔  {pos}")

    return coords[:, 0], coords[:, 1], axis_titles[0], axis_titles[1]


def _name_archetypes(centroids, features):
    """Assign unique basketball labels + standout traits to each cluster centroid."""
    k = len(centroids)
    pairs = []
    for c_idx, vec in enumerate(centroids):
        z_map = dict(zip(features, vec))
        for r_idx, (name, score_fn) in enumerate(ARCHETYPE_RULES):
            pairs.append((score_fn(z_map), c_idx, r_idx, name))

    pairs.sort(reverse=True, key=lambda item: item[0])
    cluster_names = {}
    used_rules = set()
    for _, c_idx, r_idx, name in pairs:
        if c_idx not in cluster_names and r_idx not in used_rules:
            cluster_names[c_idx] = name
            used_rules.add(r_idx)
        if len(cluster_names) == k:
            break

    cluster_traits = {}
    for c_idx, vec in enumerate(centroids):
        top_idx = np.argsort(vec)[::-1][:3]
        traits = [TWIN_FEATURE_LABELS[features[j]] for j in top_idx if vec[j] > 0.15]
        if not traits:
            traits = [TWIN_FEATURE_LABELS[features[top_idx[0]]]]
        cluster_traits[c_idx] = "High " + ", ".join(traits)

    return cluster_names, cluster_traits


@st.cache_data
def _build_archetype_model(season, k, min_mpg, db_modified):
    pool = get_similarity_pool(season)
    if pool.empty:
        return None

    min_games = 8 if pool["Games"].max() >= 8 else 3
    qualified = pool[
        (pool["Games"] >= min_games)
        & (pool["MPG"] >= min_mpg)
        & (pool["FGA"] >= 20)
    ].copy()

    features = TWIN_BOX_FEATURES + TWIN_ZONE_FEATURES
    qual_feat = qualified.dropna(subset=features).copy()
    if len(qual_feat) < k:
        features = TWIN_BOX_FEATURES
        qual_feat = qualified.dropna(subset=features).copy()
    if len(qual_feat) < k:
        return None

    X_raw = qual_feat[features].astype(float).to_numpy()
    means = X_raw.mean(axis=0)
    stds = X_raw.std(axis=0)
    stds[stds == 0] = 1.0
    Z = (X_raw - means) / stds

    labels, centroids = _fit_kmeans(Z, k=k)
    names, traits = _name_archetypes(centroids, features)
    pc1, pc2, pc1_title, pc2_title = _pca_2d(Z, features)

    qual_feat["Cluster"] = labels
    qual_feat["Archetype"] = qual_feat["Cluster"].map(names)
    qual_feat["Traits"] = qual_feat["Cluster"].map(traits)
    qual_feat["PC1"] = pc1
    qual_feat["PC2"] = pc2

    # Assign every valid player in the season to their nearest centroid for Player Page badges
    all_valid = pool.dropna(subset=features).copy()
    Z_all = (all_valid[features].astype(float).to_numpy() - means) / stds
    all_labels = ((Z_all[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    all_valid["Cluster"] = all_labels
    all_valid["Archetype"] = all_valid["Cluster"].map(names)
    all_valid["Traits"] = all_valid["Cluster"].map(traits)

    return {
        "qualified": qual_feat,
        "all_players": all_valid,
        "pc1_title": pc1_title,
        "pc2_title": pc2_title,
    }


def get_league_archetypes(season, k=6, min_mpg=12):
    return _build_archetype_model(season, k, min_mpg, os.path.getmtime(DB_PATH))


def get_player_archetype(player_id, season, k=6, min_mpg=12):
    if player_id is None:
        return None
    model = get_league_archetypes(season, k=k, min_mpg=min_mpg)
    if model is None:
        return None
    all_players = model["all_players"]
    match = all_players[all_players["PLAYER_ID"] == player_id]
    if match.empty:
        return None
    return match.iloc[0]


# =====================================================================
# 3. TEAM ML (Wins Forecast, Matchup Predictor, Trade Fit Finder)
# =====================================================================

FORECAST_FEATURES = [
    "WIN_PCT_SO_FAR",
    "AVG_MARGIN",
    "ROLL10_MARGIN",
    "AVG_EFG_DIFF",
    "AVG_TOV_DIFF",
    "AVG_REB_DIFF",
    "PROGRESS",
]


def _add_team_running_features(df):
    """Compute strictly pre-/in-game cumulative stats for each (SEASON, Team)."""
    df = df.sort_values(["SEASON", "Team", "GAME_DATE", "GAME_ID"]).reset_index(drop=True).copy()
    df["EFG_DIFF"] = (df["EFG_PCT"] - df["OPP_EFG_PCT"]).fillna(0.0)
    df["TOV_DIFF"] = (df["OPP_TOV"] - df["TOV"]).fillna(0.0)
    df["REB_DIFF"] = (df["REB"] - df["OPP_REB"]).fillna(0.0)

    grp = df.groupby(["SEASON", "Team"], sort=False)
    df["GAME_NUM"] = grp.cumcount() + 1
    df["SEASON_GAMES"] = grp["GAME_NUM"].transform("max")
    df["WINS_SO_FAR"] = grp["WIN"].cumsum()
    df["LOSSES_SO_FAR"] = df["GAME_NUM"] - df["WINS_SO_FAR"]
    df["TOTAL_WINS"] = grp["WIN"].transform("sum")

    # Shrink noisy early-season averages toward league average (.500 / 0 diff)
    prior = 12.0
    df["WIN_PCT_SO_FAR"] = (df["WINS_SO_FAR"] + 0.5 * prior) / (df["GAME_NUM"] + prior)
    df["PROGRESS"] = df["GAME_NUM"] / df["SEASON_GAMES"].clip(lower=1)

    df["AVG_MARGIN"] = grp["MARGIN"].cumsum() / (df["GAME_NUM"] + prior)
    df["ROLL10_MARGIN"] = (
        grp["MARGIN"].transform(lambda s: s.rolling(10, min_periods=1).sum())
        / (df["GAME_NUM"].clip(upper=10) + 6.0)
    )
    df["AVG_EFG_DIFF"] = grp["EFG_DIFF"].cumsum() / (df["GAME_NUM"] + prior)
    df["AVG_TOV_DIFF"] = grp["TOV_DIFF"].cumsum() / (df["GAME_NUM"] + prior)
    df["AVG_REB_DIFF"] = grp["REB_DIFF"].cumsum() / (df["GAME_NUM"] + prior)
    return df


def _fit_ridge(X, y, weights=None, alpha=50.0):
    """Fit standardized Ridge regression with intercept in NumPy."""
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0
    Z = (X - means) / stds
    Xb = np.column_stack([np.ones(len(Z)), Z])

    if weights is not None:
        sw = np.sqrt(weights)[:, None]
        Xw = Xb * sw
        yw = y * np.sqrt(weights)
    else:
        Xw, yw = Xb, y

    reg = np.eye(Xb.shape[1]) * alpha
    reg[0, 0] = 0.0     # do not penalize intercept
    beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
    return means, stds, beta


def _predict_ridge(X, model_params):
    means, stds, beta = model_params
    Z = (X - means) / stds
    Xb = np.column_stack([np.ones(len(Z)), Z])
    return np.clip(Xb @ beta, 0.08, 0.92)


@st.cache_data
def _build_wins_forecast_model(target_season, db_modified):
    raw = get_all_team_games_with_opponent()
    if raw.empty:
        return None

    df = _add_team_running_features(raw)
    target_df = df[df["SEASON"] == target_season].copy()
    train_df = df[(df["SEASON"] != target_season) & (df["SEASON_GAMES"] >= 60)].copy()
    if target_df.empty or train_df.empty:
        return None

    train_df["REM_GAMES"] = train_df["SEASON_GAMES"] - train_df["GAME_NUM"]
    train_df = train_df[train_df["REM_GAMES"] >= 1].copy()
    train_df["REM_WIN_PCT"] = (train_df["TOTAL_WINS"] - train_df["WINS_SO_FAR"]) / train_df["REM_GAMES"]

    # Honest out-of-sample mid-season MAE on the latest completed training season
    mae_wins = None
    completed_szns = sorted(train_df["SEASON"].unique())
    if len(completed_szns) >= 2:
        val_szn = completed_szns[-1]
        sub_tr = train_df[train_df["SEASON"] != val_szn]
        sub_va = train_df[(train_df["SEASON"] == val_szn) & (train_df["GAME_NUM"].between(10, 70))].copy()
        if not sub_tr.empty and not sub_va.empty:
            val_params = _fit_ridge(
                sub_tr[FORECAST_FEATURES].to_numpy(dtype=float),
                sub_tr["REM_WIN_PCT"].to_numpy(dtype=float),
                weights=np.sqrt(sub_tr["REM_GAMES"].to_numpy(dtype=float)),
            )
            pred_rem = _predict_ridge(sub_va[FORECAST_FEATURES].to_numpy(dtype=float), val_params)
            pred_total = sub_va["WINS_SO_FAR"] + sub_va["REM_GAMES"] * pred_rem
            mae_wins = float(np.abs(pred_total - sub_va["TOTAL_WINS"]).mean())

    model_params = _fit_ridge(
        train_df[FORECAST_FEATURES].to_numpy(dtype=float),
        train_df["REM_WIN_PCT"].to_numpy(dtype=float),
        weights=np.sqrt(train_df["REM_GAMES"].to_numpy(dtype=float)),
    )

    latest_szn = df["SEASON"].max()
    is_in_progress = (target_season == latest_szn) and (target_df["SEASON_GAMES"].max() < 82)
    target_total_games = 82 if is_in_progress else int(target_df["SEASON_GAMES"].max())

    target_df["PROGRESS"] = target_df["GAME_NUM"] / target_total_games
    target_df["PRED_REM_WIN_PCT"] = _predict_ridge(
        target_df[FORECAST_FEATURES].to_numpy(dtype=float), model_params
    )
    rem = (target_total_games - target_df["GAME_NUM"]).clip(lower=0)

    # Enforce strict zero-sum (.500 remaining win% -> 1,230 league wins) without leaking future games
    game_counts = target_df.groupby("GAME_NUM")["PRED_REM_WIN_PCT"].transform("count")
    game_means = target_df.groupby("GAME_NUM")["PRED_REM_WIN_PCT"].transform("mean")
    enough_teams = game_counts >= 25
    target_df.loc[enough_teams, "PRED_REM_WIN_PCT"] = (
        target_df.loc[enough_teams, "PRED_REM_WIN_PCT"] - (game_means.loc[enough_teams] - 0.500)
    ).clip(0.08, 0.92)

    latest_idx = target_df.sort_values(["GAME_DATE", "GAME_ID"]).groupby("Team").tail(1).index
    if is_in_progress and rem.loc[latest_idx].sum() > 0:
        weighted_mean = np.average(
            target_df.loc[latest_idx, "PRED_REM_WIN_PCT"],
            weights=rem.loc[latest_idx],
        )
        drift = weighted_mean - 0.500
        target_df.loc[latest_idx, "PRED_REM_WIN_PCT"] = (
            target_df.loc[latest_idx, "PRED_REM_WIN_PCT"] - drift
        ).clip(0.08, 0.92)

    target_df["FORECAST_WINS"] = target_df["WINS_SO_FAR"] + rem * target_df["PRED_REM_WIN_PCT"]

    return {
        "season_df": target_df,
        "target_total_games": target_total_games,
        "is_completed": not is_in_progress,
        "mae_wins": mae_wins,
    }


def get_team_wins_forecast(team, season):
    bundle = _build_wins_forecast_model(season, os.path.getmtime(DB_PATH))
    if bundle is None:
        return None
    team_df = bundle["season_df"][bundle["season_df"]["Team"] == team].copy()
    if team_df.empty:
        return None
    return {
        "team_df": team_df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True),
        "target_total_games": bundle["target_total_games"],
        "is_completed": bundle["is_completed"],
        "mae_wins": bundle["mae_wins"],
    }


MATCHUP_FEATURES = [
    "PRE_WIN_PCT",
    "PRE_AVG_MARGIN",
    "PRE_ROLL10_MARGIN",
    "PRE_EFG_DIFF",
    "PRE_TOV_DIFF",
    "PRE_REB_DIFF",
    "REST_DAYS",
]


def _add_pregame_matchup_features(raw):
    """Compute strictly pre-game team form (shifted by 1 game) and current post-game snapshots."""
    df = raw.sort_values(["SEASON", "Team", "GAME_DATE", "GAME_ID"]).reset_index(drop=True).copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["EFG_DIFF"] = (df["EFG_PCT"] - df["OPP_EFG_PCT"]).fillna(0.0)
    df["TOV_DIFF"] = (df["OPP_TOV"] - df["TOV"]).fillna(0.0)
    df["REB_DIFF"] = (df["REB"] - df["OPP_REB"]).fillna(0.0)

    grp = df.groupby(["SEASON", "Team"], sort=False)
    df["GAME_NUM"] = grp.cumcount() + 1
    prev_games = df["GAME_NUM"] - 1
    prior = 12.0

    prev_wins = grp["WIN"].cumsum() - df["WIN"]
    prev_margin = grp["MARGIN"].cumsum() - df["MARGIN"]
    prev_efg = grp["EFG_DIFF"].cumsum() - df["EFG_DIFF"]
    prev_tov = grp["TOV_DIFF"].cumsum() - df["TOV_DIFF"]
    prev_reb = grp["REB_DIFF"].cumsum() - df["REB_DIFF"]
    prev_roll10 = grp["MARGIN"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).sum()
    ).fillna(0.0)

    df["PRE_WIN_PCT"] = (prev_wins + 0.5 * prior) / (prev_games + prior)
    df["PRE_AVG_MARGIN"] = prev_margin / (prev_games + prior)
    df["PRE_ROLL10_MARGIN"] = prev_roll10 / (prev_games.clip(upper=10) + 6.0)
    df["PRE_EFG_DIFF"] = prev_efg / (prev_games + prior)
    df["PRE_TOV_DIFF"] = prev_tov / (prev_games + prior)
    df["PRE_REB_DIFF"] = prev_reb / (prev_games + prior)
    df["REST_DAYS"] = grp["GAME_DATE"].diff().dt.days.fillna(3).clip(1, 5)
    return df


def _fit_logistic(X_diff, y, l2=25.0):
    """Fit zero-intercept L2 Logistic Regression on symmetric (Team A - Team B) differences."""
    stds = X_diff.std(axis=0)
    stds[stds == 0] = 1.0
    Z = X_diff / stds
    w = np.zeros(Z.shape[1], dtype=float)
    reg = np.eye(Z.shape[1]) * l2

    for _ in range(12):
        logits = np.clip(Z @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = Z.T @ (p - y) + l2 * w
        weight = np.maximum(p * (1.0 - p), 1e-6)
        H = (Z.T * weight) @ Z + reg
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-5:
            break

    return stds, w


@st.cache_data
def _build_matchup_model(target_season, db_modified):
    raw = get_all_team_games_with_opponent()
    if raw.empty:
        return None

    feat_df = _add_pregame_matchup_features(raw)
    opp_cols = ["SEASON", "GAME_ID", "Team", "GAME_NUM"] + MATCHUP_FEATURES
    opp = feat_df[opp_cols].rename(columns={
        "Team": "OPP_TEAM",
        "GAME_NUM": "OPP_GAME_NUM",
        **{col: f"OPP_{col}" for col in MATCHUP_FEATURES},
    })
    paired = feat_df.merge(opp, on=["SEASON", "GAME_ID", "OPP_TEAM"], how="inner")

    opp_feature_cols = [f"OPP_{col}" for col in MATCHUP_FEATURES]
    train_mask = (
        (paired["SEASON"] != target_season)
        & (paired["GAME_NUM"] >= 5)
        & (paired["OPP_GAME_NUM"] >= 5)
    )
    train_df = paired[train_mask]
    if train_df.empty:
        return None

    # Honest out-of-sample test accuracy on the latest completed training season
    accuracy_pct = None
    train_szns = sorted(train_df["SEASON"].unique())
    if len(train_szns) >= 2:
        val_szn = train_szns[-1]
        sub_tr = train_df[train_df["SEASON"] != val_szn]
        sub_va = train_df[train_df["SEASON"] == val_szn]
        if not sub_tr.empty and not sub_va.empty:
            X_tr = sub_tr[MATCHUP_FEATURES].to_numpy(dtype=float) - sub_tr[opp_feature_cols].to_numpy(dtype=float)
            y_tr = sub_tr["WIN"].to_numpy(dtype=float)
            val_stds, val_w = _fit_logistic(X_tr, y_tr)

            X_va = sub_va[MATCHUP_FEATURES].to_numpy(dtype=float) - sub_va[opp_feature_cols].to_numpy(dtype=float)
            logits = (X_va / val_stds) @ val_w
            preds = (logits >= 0).astype(float)
            accuracy_pct = float((preds == sub_va["WIN"].to_numpy(dtype=float)).mean() * 100.0)

    X_all = train_df[MATCHUP_FEATURES].to_numpy(dtype=float) - train_df[opp_feature_cols].to_numpy(dtype=float)
    y_all = train_df["WIN"].to_numpy(dtype=float)
    stds, w = _fit_logistic(X_all, y_all)

    # Latest post-game snapshot per team for predicting the next matchup in target_season
    season_raw = raw[raw["SEASON"] == target_season].copy()
    if season_raw.empty:
        return None
    season_feat = _add_team_running_features(season_raw)
    latest = season_feat.sort_values(["GAME_DATE", "GAME_ID"]).groupby("Team").tail(1).copy()
    latest["REST_DAYS"] = 2.0

    snapshots = {}
    for _, row in latest.iterrows():
        snapshots[row["Team"]] = {
            "PRE_WIN_PCT": float(row["WIN_PCT_SO_FAR"]),
            "PRE_AVG_MARGIN": float(row["AVG_MARGIN"]),
            "PRE_ROLL10_MARGIN": float(row["ROLL10_MARGIN"]),
            "PRE_EFG_DIFF": float(row["AVG_EFG_DIFF"]),
            "PRE_TOV_DIFF": float(row["AVG_TOV_DIFF"]),
            "PRE_REB_DIFF": float(row["AVG_REB_DIFF"]),
            "REST_DAYS": float(row["REST_DAYS"]),
            "WINS": int(row["WINS_SO_FAR"]),
            "LOSSES": int(row["LOSSES_SO_FAR"]),
            "RAW_WIN_PCT": float(row["WINS_SO_FAR"] / row["GAME_NUM"] * 100.0),
        }

    return {
        "stds": stds,
        "w": w,
        "accuracy_pct": accuracy_pct,
        "snapshots": snapshots,
        "season_games": season_raw,
    }


def get_matchup_prediction(team, opponent, season):
    bundle = _build_matchup_model(season, os.path.getmtime(DB_PATH))
    if bundle is None:
        return None
    snaps = bundle["snapshots"]
    if team not in snaps or opponent not in snaps:
        return None

    snap_a, snap_b = snaps[team], snaps[opponent]
    x_a = np.array([snap_a[c] for c in MATCHUP_FEATURES], dtype=float)
    x_b = np.array([snap_b[c] for c in MATCHUP_FEATURES], dtype=float)
    logit = float(np.clip(((x_a - x_b) / bundle["stds"]) @ bundle["w"], -20.0, 20.0))
    prob_a = 1.0 / (1.0 + np.exp(-logit))

    sg = bundle["season_games"]
    h2h = sg[(sg["Team"] == team) & (sg["OPP_TEAM"] == opponent)].sort_values(
        ["GAME_DATE", "GAME_ID"], ascending=False
    )

    return {
        "prob_team": prob_a,
        "prob_opp": 1.0 - prob_a,
        "snap_team": snap_a,
        "snap_opp": snap_b,
        "accuracy_pct": bundle["accuracy_pct"],
        "h2h": h2h,
    }


# (team_col, short_label, higher_is_better, format_str)
WEAKNESS_SPECS = [
    ("FG3_PCT",   "3P%",            True,  "{:.1f}%"),
    ("FG3A_RATE", "3PA Rate",       True,  "{:.1f}%"),
    ("TS_PCT",    "True Shooting%", True,  "{:.1f}%"),
    ("AST_PG",    "Playmaking",     True,  "{:.1f} AST"),
    ("TOV_PG",    "Ball Security",  False, "{:.1f} TOV"),
    ("REB_PG",    "Rebounding",     True,  "{:.1f} REB"),
    ("BLK_PG",    "Rim Protection", True,  "{:.1f} BLK"),
    ("STL_PG",    "Steals",         True,  "{:.1f} STL"),
    ("OPP_PPG",   "Points Allowed", False, "{:.1f} OPP"),
]

# How each team weakness maps onto player Z-score traits
WEAKNESS_PLAYER_MAP = {
    "FG3_PCT":   {"FG3_PCT_SHRUNK": 1.0, "FG3A_RATE": 0.5, "TS_PCT": 0.4},
    "FG3A_RATE": {"FG3A_RATE": 0.8, "CORNER3_SHARE": 0.5, "ATB3_SHARE": 0.5, "FG3_PCT_SHRUNK": 0.4},
    "TS_PCT":    {"TS_PCT": 1.0, "RIM_SHARE": 0.5, "FTA_RATE": 0.4},
    "AST_PG":    {"AST_P36": 1.0, "TOV_P36": -0.3},
    "TOV_PG":    {"TOV_P36": -1.0, "AST_P36": 0.4},
    "REB_PG":    {"REB_P36": 1.0},
    "BLK_PG":    {"BLK_P36": 1.0, "DEF_RAT": -0.5},
    "STL_PG":    {"STL_P36": 1.0, "DEF_RAT": -0.5},
    "OPP_PPG":   {"DEF_RAT": -0.9, "STL_P36": 0.6, "BLK_P36": 0.6},
}

FIT_PLAYER_COLS = [
    "FG3_PCT_SHRUNK", "FG3A_RATE", "TS_PCT", "RIM_SHARE", "CORNER3_SHARE",
    "ATB3_SHARE", "FTA_RATE", "AST_P36", "TOV_P36", "REB_P36",
    "BLK_P36", "STL_P36", "DEF_RAT",
]

FIT_REASON_LABELS = {
    "FG3_PCT_SHRUNK": ("3P%",      "FG3_PCT",   "{:.1f}%", True),
    "FG3A_RATE":      ("3PA%",     "FG3A_RATE", "{:.1f}%", True),
    "TS_PCT":         ("TS%",      "TS_PCT",    "{:.1f}%", True),
    "RIM_SHARE":      ("Rim%",     "RIM_SHARE", "{:.0f}%", True),
    "CORNER3_SHARE":  ("Corner3%", "CORNER3_SHARE", "{:.0f}%", True),
    "ATB3_SHARE":     ("ATB3%",    "ATB3_SHARE", "{:.0f}%", True),
    "FTA_RATE":       ("FTA Rate", "FTA_RATE",  "{:.1f}%", True),
    "AST_P36":        ("AST/36",   "AST_P36",   "{:.1f}",  True),
    "TOV_P36":        ("TOV/36",   "TOV_P36",   "{:.1f}",  False),
    "REB_P36":        ("REB/36",   "REB_P36",   "{:.1f}",  True),
    "BLK_P36":        ("BLK/36",   "BLK_P36",   "{:.1f}",  True),
    "STL_P36":        ("STL/36",   "STL_P36",   "{:.1f}",  True),
    "DEF_RAT":        ("DefRat",   "DEF_RAT",   "{:.1f}",  False),
}


@st.cache_data
def _build_win_driver_weights(db_modified):
    """Learn how strongly each team stat drives WIN_PCT across all seasons."""
    all_teams = get_all_team_seasons_profile().dropna()
    min_g = 20 if all_teams["Games"].max() >= 20 else 5
    hist = all_teams[all_teams["Games"] >= min_g].copy()
    if hist.empty:
        return {col: 1.0 for col, *_ in WEAKNESS_SPECS}

    cols = [col for col, *_ in WEAKNESS_SPECS]
    X_cols = []
    for col, _, higher, _ in WEAKNESS_SPECS:
        # Z-score within each season so era shifts don't distort win weights
        szn_mean = hist.groupby("SEASON")[col].transform("mean")
        szn_std = hist.groupby("SEASON")[col].transform("std").replace(0, 1.0).fillna(1.0)
        z = (hist[col] - szn_mean) / szn_std
        X_cols.append(z if higher else -z)

    X = np.column_stack(X_cols)
    y = hist["WIN_PCT"].to_numpy(dtype=float)
    _, _, beta = _fit_ridge(X, y, alpha=20.0)
    raw_weights = np.maximum(beta[1:], 0.5)
    raw_weights = raw_weights / raw_weights.mean()
    return dict(zip(cols, raw_weights))


def get_team_weakness_and_targets(team, season, tier="Role / Rotation (12–28 MPG)"):
    win_weights = _build_win_driver_weights(os.path.getmtime(DB_PATH))
    all_teams = get_all_team_seasons_profile()
    szn_teams = all_teams[all_teams["SEASON"] == season].dropna().copy()
    if szn_teams.empty or team not in szn_teams["Team"].values:
        return None

    team_row = szn_teams[szn_teams["Team"] == team].iloc[0]
    weaknesses = []
    for col, label, higher, fmt in WEAKNESS_SPECS:
        col_mean = float(szn_teams[col].mean())
        col_std = float(szn_teams[col].std()) or 1.0
        z = (float(team_row[col]) - col_mean) / col_std
        if not higher:
            z = -z
        rank = int(szn_teams[col].rank(ascending=not higher, method="min")[szn_teams["Team"] == team].iloc[0])
        win_imp = float(win_weights[col])
        weakness_score = (-z) * win_imp
        weaknesses.append({
            "col": col,
            "Metric": label,
            "Team": fmt.format(team_row[col]),
            "League Avg": fmt.format(col_mean),
            "Rank": rank,
            "N": len(szn_teams),
            "Z": z,
            "Win Impact": win_imp,
            "Weakness Score": weakness_score,
        })

    weak_df = pd.DataFrame(weaknesses).sort_values("Weakness Score", ascending=False).reset_index(drop=True)

    # Build weighted player need vector from team's weakest dimensions
    pos_scores = np.maximum(weak_df["Weakness Score"].to_numpy(dtype=float), 0.0)
    if pos_scores.sum() <= 0:
        # Elite team above average everywhere: target its 3 relatively lowest ranks
        pos_scores = np.array([1.0 if i < 3 else 0.0 for i in range(len(weak_df))])

    need_map = {feat: 0.0 for feat in FIT_PLAYER_COLS}
    for row_w, score in zip(weak_df.itertuples(), pos_scores):
        if score <= 0:
            continue
        for p_feat, mult in WEAKNESS_PLAYER_MAP[row_w.col].items():
            need_map[p_feat] += float(score) * mult

    need_vec = np.array([need_map[f] for f in FIT_PLAYER_COLS], dtype=float)
    norm = float(np.linalg.norm(need_vec))
    if norm > 0:
        need_vec = need_vec / norm

    # Prepare qualified players pool
    pool = get_similarity_pool(season)
    extras = get_trade_candidate_extras(season)
    if pool.empty:
        return {"weaknesses": weak_df, "targets": pd.DataFrame(), "archetype_gap": None}

    merged = pool.merge(extras, on="PLAYER_ID", how="left")
    arch_model = get_league_archetypes(season)
    if arch_model is not None:
        arch_map = arch_model["all_players"][["PLAYER_ID", "Archetype"]].drop_duplicates("PLAYER_ID")
        merged = merged.merge(arch_map, on="PLAYER_ID", how="left")
    else:
        merged["Archetype"] = "N/A"
    merged["Archetype"] = merged["Archetype"].fillna("Rotation")

    # Shrink noisy 3P% on very low volume
    fg3m_est = (merged["FG3_PCT"].fillna(36.0) / 100.0) * merged["FG3A"].fillna(0.0)
    merged["FG3_PCT_SHRUNK"] = (fg3m_est + 0.36 * 30.0) / (merged["FG3A"].fillna(0.0) + 30.0) * 100.0

    # Check team's roster archetype gap
    archetype_gap = None
    if arch_model is not None:
        roster = merged[(merged["Team"] == team) & (merged["MPG"] >= 12)]
        present = set(roster["Archetype"].dropna())
        league_counts = merged[merged["MPG"] >= 15]["Archetype"].value_counts().index.tolist()
        missing = [a for a in league_counts if a not in present]
        if missing:
            archetype_gap = missing[0]

    min_games = 8 if merged["Games"].max() >= 8 else 3
    qual = merged[
        (merged["Games"] >= min_games)
        & (merged["MPG"] >= 12)
        & (merged["FGA"] >= 20)
    ].copy()
    if qual.empty:
        return {"weaknesses": weak_df, "targets": pd.DataFrame(), "archetype_gap": archetype_gap}

    # Z-score player features across all qualified league players (fill missing zones/DEF_RAT with mean -> Z=0)
    Z_cols = []
    for feat in FIT_PLAYER_COLS:
        col_vals = qual[feat].astype(float)
        mean_v = col_vals.mean()
        std_v = col_vals.std()
        if pd.isna(mean_v):
            Z_cols.append(np.zeros(len(qual), dtype=float))
        else:
            std_v = std_v if (std_v and not pd.isna(std_v)) else 1.0
            Z_cols.append(((col_vals.fillna(mean_v) - mean_v) / std_v).to_numpy())

    Z_mat = np.column_stack(Z_cols)
    fit_raw = Z_mat @ need_vec
    qual["Fit Score"] = 100.0 / (1.0 + np.exp(-1.1 * fit_raw))

    # Build transparent "Why they fit" tag from strongest aligned positive traits
    contributions = Z_mat * need_vec[None, :]
    reasons = []
    for i, (_, row) in enumerate(qual.iterrows()):
        top_j = np.argsort(contributions[i])[::-1]
        tags = []
        for j in top_j:
            if contributions[i, j] <= 0.05:
                break
            feat = FIT_PLAYER_COLS[j]
            lbl, disp_col, fmt_s, _ = FIT_REASON_LABELS[feat]
            val = row[disp_col]
            if pd.notna(val):
                tags.append(f"{lbl}: {fmt_s.format(val)}")
            if len(tags) == 2:
                break
        reasons.append(" · ".join(tags) if tags else "Balanced fit")
    qual["Fixes"] = reasons

    # Filter to OTHER teams and chosen Target Tier
    candidates = qual[qual["Team"] != team].copy()
    if tier == "Role / Rotation (12–28 MPG)":
        candidates = candidates[(candidates["MPG"] >= 12) & (candidates["MPG"] <= 28) & (candidates["PPG"] < 18)]
    elif tier == "Starters (Exclude Top-10 Scorers)":
        top10_ids = qual.nlargest(10, "PPG")["PLAYER_ID"]
        candidates = candidates[(candidates["MPG"] >= 20) & (~candidates["PLAYER_ID"].isin(top10_ids))]
    else:
        candidates = candidates[candidates["MPG"] >= 15]

    targets = candidates.sort_values("Fit Score", ascending=False).head(15).reset_index(drop=True)
    return {
        "weaknesses": weak_df,
        "targets": targets,
        "archetype_gap": archetype_gap,
    }
