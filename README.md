# **NBA Stats Explorer**
An end-to-end NBA analytics pipeline with interactive dashboard using **_Streamlit_** framework, covering seasons from 2014-15 to 2026-27.
Using **DuckDB** as database and SQL to extract data via NBA api, **Plotly** for visualizations, and **NumPy** for ML models.

_Live Demo Link:_ https://nba-stats-explorer.streamlit.app/


## Preview
<img width="1917" height="862" alt="image" src="https://github.com/user-attachments/assets/c9dc2892-1daa-44dc-adf1-f7f84769c360" />
<img width="1917" height="856" alt="image" src="https://github.com/user-attachments/assets/e5909d62-ff69-4f07-9636-13a963d39bf1" />
<img width="1917" height="860" alt="image" src="https://github.com/user-attachments/assets/eaf8f155-36c7-42c9-8d11-f379fe99f3d9" />

___

## Features

### League Page
- **League Averages & Leaders:** Overall season stats for all across the league with year-to-year delta, team leaders, and top stats player leaders.
- **Top 5 Players & Teams:** Users can switch between __Per-game__ and __Season totals__ stats.
- **League Stats Explorer:** Interactive quadrant graph using any two stats by selectable X- and Y- axes in sidebar.
- **Player Archetypes:**  Using K-mean and PCA. Unsupervised clustering across 14 per-36 stats, efficiency, and shot-zone to projected into 2D PCA axes.

## Team Page
- **League Stats Explorer:** See relation between two stats by interactive quadrant graph with selectable X- and Y- axes in sidebar.
- **Team Wins Forcast:** Projecting final season wins from cumulative and rolling multi-game team stats.
- **Head-to-Head:** Logistics regression win-probability predictor from team stats comparison and season series history.
- **Shooting, 3-PT, & Defense Stats Chart:** Rolling game-by-game stats on stacked bar chart, shot types mix, and team top player of that stats.
- **Trade Fit & Team Weakness:**  Diagnoses top 3 roster gaps weighted by win impact and ranks best-fit trade targets.

## Player Page
- **Player Profile:** Overall season stats and ranks, game-by-game logs, and playstyle cluster chart.
- **Player Twins (Player Similarity):** Finds top 5 statistically similar players in current season or all across the 2014-27 seasons by using cosine similarity.
- **Shot Type Visualization:** Made and attempt mix in stacked bar chart showing player's shooting profile.

___

# Architecture

- **Data Extraction (`pipeline.py`):** Extracts games log data and shot-zone data via `nba_api` into DuckDB database.
- **SQL Layer (`view.py`):** Pre-aggregated DuckDB views (`player_season`, `team_season`, `league_season`, `team_opponent_points`, `player_def_rating`).
- **Machine Learning (`ml.py`):** NumPy implementation of K-Means++, PCA (SVD), Cosine Similarity, Ridge Regression, and Logistic Regression.
- **Frontend files (`app.py`, `styles.css`, `.streamlit/config.toml`):** Streamlit framework, Plotly, CSS for desktop, and smaller devices.

___

# Project Structure

```
nba-stats-explorer
├── .streamlit/config.toml   # Theme & typography
├── .gitignore
├── app.py                   # Main Streamlit UI
├── ml.py                    # ML models & analytics queries
├── nba_analytics.duckdb     # Local DuckDB database
├── pipeline.py              # nba_api ETL script pipeline into DuckDB
├── requirements.txt
├── styles.css               # Responsive layout & card styling
└── view.py                  # DuckDB analytical views
```

___

_Working through this project helped me learn to dealing with SQL (`view.py`) and data management (`pipeline.py`) with analytics interactive dashboard by using Python.
Learning math works and machine learning from scratch through statsheets numbers (`ml.py`).
I also eagor to learning more about data works and willing to update this Streamlit webapp in the future :D ._
