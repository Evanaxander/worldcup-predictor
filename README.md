---
title: World Cup Match Predictor
emoji: ⚽
colorFrom: green
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# ⚽ World Cup Match Predictor

ML-powered international football match predictor trained on **49,000+ matches from 1872 to 2025**.

## What it predicts
- **Scoreline** — integer predicted goals per team
- **xG (Expected Goals)** — exact float from XGBoost regressor
- **Win / Draw / Loss probability** — with visual bar
- **Penalty shootout probability** — based on historical shootout frequency
- **Estimated fouls and cards** — derived from team aggression stats
- **Head-to-head record** — last 10 meetings
- **Recent form** — last 10 matches W/D/L

## Models
- **XGBoost Classifier** → match outcome (home win / draw / away win)
- **XGBoost Regressor x2** → expected goals for each team

## Features used
- Last 10 match win rate, goals scored/conceded per team
- Head-to-head record and goal averages
- Tournament type (World Cup weighted higher than friendlies)
- Neutral venue flag
- Win rate differential and goal differential

## Data source
[martj42/international_results](https://github.com/martj42/international_results) — CC0 Public Domain
