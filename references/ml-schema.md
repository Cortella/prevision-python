# ML Pipeline & Schema — Preparação para Machine Learning

## Schema do Dataset (CSV/Parquet)

```python
ML_SCHEMA = {
    # === IDENTIFICADORES ===
    "match_id":              "string  — ID único da partida",
    "date":                  "date    — Data do jogo",
    "kickoff_time":          "time    — Hora do jogo",
    "league_id":             "int     — ID da competição",
    "league_name":           "string  — Nome da competição",
    "season":                "string  — Temporada (ex: '2025-26')",
    "matchday":              "int     — Rodada",
    "home_team_id":          "int",
    "home_team_name":        "string",
    "away_team_id":          "int",
    "away_team_name":        "string",
    
    # === FEATURES DE FORÇA (pré-jogo) ===
    "att_strength_home":     "float   — Média gols marcados casa (últimas 10)",
    "def_strength_home":     "float   — Média gols sofridos casa (últimas 10)",
    "att_strength_away":     "float   — Média gols marcados fora (últimas 10)",
    "def_strength_away":     "float   — Média gols sofridos fora (últimas 10)",
    "att_overall_home":      "float   — Média gols marcados geral (todas localizações)",
    "def_overall_home":      "float   — Média gols sofridos geral",
    
    # === FORMA RECENTE ===
    "form_pts_5_home":       "float   — Pontos últimos 5 (0-15)",
    "form_pts_10_home":      "float   — Pontos últimos 10",
    "form_pts_5_away":       "float   — Pontos últimos 5 fora",
    "form_pts_10_away":      "float",
    "momentum_home":         "float   — form_5 - form_10 (tendência)",
    "momentum_away":         "float",
    "win_streak_home":       "int     — Sequência de vitórias",
    "unbeaten_streak_home":  "int     — Sem perder",
    "win_streak_away":       "int",
    
    # === ELO ===
    "elo_home":              "float   — Rating ELO casa",
    "elo_away":              "float   — Rating ELO visitante",
    "elo_diff":              "float   — elo_home - elo_away",
    "elo_prob_home":         "float   — P(vitória) via ELO puro",
    
    # === xG (Expected Goals) ===
    "xg_for_home_season":    "float   — xG médio por jogo (casa, temporada)",
    "xga_home_season":       "float   — xGA médio (gols esperados sofridos)",
    "xg_for_away_season":    "float",
    "xga_away_season":       "float",
    "xg_overperf_home":      "float   — gols_reais - xG (overperformance)",
    "xg_overperf_away":      "float",
    "xg_form_5_home":        "float   — xG últimas 5 partidas",
    "xg_form_5_away":        "float",
    
    # === FADIGA & CALENDÁRIO ===
    "rest_days_home":        "int     — Dias desde último jogo",
    "rest_days_away":        "int",
    "matches_last_30_home":  "int     — Partidas no último mês",
    "matches_last_30_away":  "int",
    "is_midweek":            "bool    — Jogo em dia de semana",
    "travel_km_away":        "float   — Distância viagem visitante (km)",
    "time_zone_diff":        "float   — Diferença de fuso horário",
    
    # === HEAD-TO-HEAD ===
    "h2h_home_wins":         "int     — Vitórias casa nos últimos 5 H2H",
    "h2h_draws":             "int",
    "h2h_away_wins":         "int",
    "h2h_avg_goals":         "float   — Média de gols H2H",
    "h2h_btts_rate":         "float   — Taxa de ambas marcam H2H",
    
    # === CONTEXTO ===
    "home_advantage_factor": "float   — Fator vantagem casa liga-específico",
    "league_tier":           "int     — Nível da liga (1=top)",
    "match_importance_home": "float   — Classificação/descenso em jogo (0-1)",
    "match_importance_away": "float",
    "is_derby":              "bool    — Clássico regional",
    "neutral_venue":         "bool    — Campo neutro",
    "altitude_meters":       "float   — Altitude do estádio",
    "temperature_celsius":   "float   — Temperatura prevista",
    
    # === SQUAD & LESÕES ===
    "squad_value_home_M":    "float   — Valor de mercado elenco (€M)",
    "squad_value_away_M":    "float",
    "squad_value_ratio":     "float   — home/away",
    "key_players_out_home":  "int     — Titulares desfalcando",
    "key_players_out_away":  "int",
    "goalkeeper_injured_h":  "bool",
    
    # === MERCADO DE ODDS ===
    "odds_open_home":        "float   — Odds abertura (decimal)",
    "odds_open_draw":        "float",
    "odds_open_away":        "float",
    "odds_close_home":       "float   — Odds fechamento",
    "odds_close_draw":       "float",
    "odds_close_away":       "float",
    "pinnacle_home":         "float   — Odds Pinnacle (sharp reference)",
    "pinnacle_draw":         "float",
    "pinnacle_away":         "float",
    "implied_prob_home":     "float   — Prob implícita sem margem (abertura)",
    "implied_prob_draw":     "float",
    "implied_prob_away":     "float",
    "bookmaker_margin":      "float   — Overround da casa",
    "odds_movement_home":    "float   — % variação abertura→fechamento",
    "betting_volume_proxy":  "float   — Proxy do volume via odds movement",
    
    # === OUTPUTS DO MODELO (pré-resultado) ===
    "model_a_prob_home":     "float   — Dixon-Coles P(casa)",
    "model_a_prob_draw":     "float",
    "model_a_prob_away":     "float",
    "model_a_lambda":        "float   — Gols esperados casa (Poisson)",
    "model_a_mu":            "float   — Gols esperados fora",
    "model_b_prob_home":     "float   — ELO P(casa)",
    "model_b_prob_draw":     "float",
    "model_b_prob_away":     "float",
    "ensemble_prob_home":    "float   — Ensemble ponderado",
    "ensemble_prob_draw":    "float",
    "ensemble_prob_away":    "float",
    "ev_home":               "float   — Expected Value aposta casa",
    "ev_draw":               "float",
    "ev_away":               "float",
    "kelly_fraction":        "float   — Kelly stake recomendado",
    "is_value_bet":          "bool    — EV > threshold",
    "recommended_market":    "string  — '1', 'X', '2', 'Over2.5', 'BTTS', etc.",
    
    # === TARGETS (pós-resultado — para treino ML) ===
    "home_goals_actual":     "int",
    "away_goals_actual":     "int",
    "result_1x2":            "int     — 0=casa, 1=empate, 2=fora",
    "total_goals":           "int",
    "btts":                  "bool    — Ambas marcaram",
    "over_2_5":              "bool",
    "over_3_5":              "bool",
    "correct_score":         "string  — '2-1', '1-0', etc.",
    "half_time_result":      "int     — 0/1/2 (placar intervalo)",
    
    # === AVALIAÇÃO DO MODELO (pós-resultado) ===
    "rps_model_a":           "float   — RPS do Modelo A nesta partida",
    "rps_model_b":           "float",
    "rps_ensemble":          "float",
    "clv_home":              "float   — Closing Line Value",
    "bet_won":               "bool    — Aposta recomendada venceu",
    "profit_units":          "float   — P&L em unidades (Kelly)",
}
```

---

## Preparação para XGBoost / Random Forest

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

def prepare_ml_dataset(df):
    """
    Prepara dataset para modelos supervisionados.
    IMPORTANTE: Usar TimeSeriesSplit — nunca shuffle aleatório!
    """
    # Features numéricas diretas
    numeric_features = [
        "att_strength_home", "def_strength_home",
        "att_strength_away", "def_strength_away",
        "form_pts_5_home", "form_pts_5_away",
        "momentum_home", "momentum_away",
        "elo_diff", "elo_prob_home",
        "xg_for_home_season", "xga_home_season",
        "xg_for_away_season", "xga_away_season",
        "xg_overperf_home", "xg_overperf_away",
        "rest_days_home", "rest_days_away",
        "h2h_home_wins", "h2h_avg_goals",
        "home_advantage_factor",
        "squad_value_ratio",
        "key_players_out_home", "key_players_out_away",
        "implied_prob_home", "implied_prob_draw", "implied_prob_away",
        "odds_movement_home",
    ]
    
    # Encoding de categorias
    df["league_encoded"] = pd.Categorical(df["league_name"]).codes
    df["is_midweek"]     = df["is_midweek"].astype(int)
    df["is_derby"]       = df["is_derby"].astype(int)
    df["neutral_venue"]  = df["neutral_venue"].astype(int)
    
    X = df[numeric_features + ["league_encoded", "is_midweek", "is_derby"]]
    y = df["result_1x2"]  # target principal: 0/1/2
    
    # NUNCA usar train/test split aleatório em séries temporais!
    # Usar dados cronológicos: treinar em passado, validar em futuro
    tscv = TimeSeriesSplit(n_splits=5)
    
    return X, y, tscv

# Targets alternativos para treinar modelos especializados:
TARGETS = {
    "result_1x2":    "Classificação multi-classe (3 classes)",
    "home_win_bin":  "Binário vitória casa (0/1)",
    "over_2_5":      "Binário over 2.5 gols",
    "btts":          "Binário ambas marcam",
    "home_goals":    "Regressão — gols do time casa",
    "away_goals":    "Regressão — gols do time visitante",
    "total_goals":   "Regressão — total de gols",
}
```

---

## Roadmap de Evolução do Modelo

```
v1.0 (MVP)
  └── Dixon-Coles + ELO → EV básico → Recomendações manuais

v1.5
  └── + xG features + odds movement + API automatizada

v2.0
  └── + XGBoost supervisionado treinado nos dados coletados
  └── + Calibração de probabilidades (Platt Scaling / Isotonic)
  └── + Backtesting automatizado com Kelly tracking

v3.0 (Copa do Mundo 2026)
  └── + Modelo específico Copa (ELO FIFA + contexto neutro)
  └── + Live odds tracking em tempo real
  └── + Dashboard público com previsões

v4.0
  └── + LSTM para sequências de forma
  └── + Multi-mercado (handicap, cantos, cartões)
  └── + Modelo de correlação entre mercados
```