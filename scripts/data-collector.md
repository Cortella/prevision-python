"""
Football Predictor — Data Collector Script
Coleta dados de fontes públicas e monta o dataset ML.

Uso:
    python data_collector.py --competition WC --season 2026
    python data_collector.py --backfill --competition PL --from 2020
"""

import requests
import time
import json
import csv
import os
import re
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict

# ─── Configuração ────────────────────────────────────────────────────────────
FOOTBALL_DATA_TOKEN = os.getenv("FOOTBALL_DATA_TOKEN", "")
RAPIDAPI_KEY        = os.getenv("RAPIDAPI_KEY", "")
ODDS_API_KEY        = os.getenv("ODDS_API_KEY", "")

FOOTBALL_DATA_BASE = "https://api.football-data.org/v4"
RAPIDAPI_BASE      = "https://v3.football.api-sports.io"
ODDS_API_BASE      = "https://api.the-odds-api.com/v4"

# ─── Rate limiting ────────────────────────────────────────────────────────────
def rate_limited_get(url, headers, params=None, sleep=6.0):
    """GET com rate limiting automático."""
    for attempt in range(3):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=15)
            r.raise_for_status()
            time.sleep(sleep)
            return r.json()
        except requests.exceptions.RequestException as e:
            print(f"  [Tentativa {attempt+1}] Erro: {e}")
            time.sleep(sleep * 2)
    return None

# ─── Football-Data.org ────────────────────────────────────────────────────────
class FootballDataClient:
    def __init__(self, token):
        self.headers = {"X-Auth-Token": token}
        self.base    = FOOTBALL_DATA_BASE

    def get_matches(self, competition: str, season: int = None,
                    status: str = "FINISHED") -> List[Dict]:
        url = f"{self.base}/competitions/{competition}/matches"
        params = {"status": status}
        if season:
            params["season"] = season
        data = rate_limited_get(url, self.headers, params)
        return data.get("matches", []) if data else []

    def get_standings(self, competition: str, season: int = None) -> List[Dict]:
        url = f"{self.base}/competitions/{competition}/standings"
        params = {}
        if season:
            params["season"] = season
        data = rate_limited_get(url, self.headers, params)
        if not data:
            return []
        standings = data.get("standings", [])
        # Retorna tabela geral (tipo TOTAL)
        for s in standings:
            if s.get("type") == "TOTAL":
                return s.get("table", [])
        return []

    def get_team_matches(self, team_id: int, last_n: int = 10) -> List[Dict]:
        url = f"{self.base}/teams/{team_id}/matches"
        params = {"status": "FINISHED", "limit": last_n}
        data = rate_limited_get(url, self.headers, params)
        return data.get("matches", []) if data else []

# ─── The Odds API ─────────────────────────────────────────────────────────────
class OddsClient:
    SPORT_MAP = {
        "WC":  "soccer_fifa_world_cup",
        "PL":  "soccer_england_premier_league",
        "PD":  "soccer_spain_la_liga",
        "BL1": "soccer_germany_bundesliga",
        "SA":  "soccer_italy_serie_a",
        "FL1": "soccer_france_ligue_one",
        "CL":  "soccer_uefa_champions_league",
    }

    def __init__(self, api_key):
        self.api_key = api_key
        self.base    = ODDS_API_BASE

    def get_odds(self, competition: str, region: str = "eu") -> List[Dict]:
        sport = self.SPORT_MAP.get(competition, "soccer_fifa_world_cup")
        url = f"{self.base}/sports/{sport}/odds"
        params = {
            "apiKey": self.api_key,
            "regions": region,
            "markets": "h2h",
            "oddsFormat": "decimal",
        }
        r = requests.get(url, params=params, timeout=15)
        time.sleep(2)
        return r.json() if r.ok else []

    def get_historical_odds(self, competition: str, event_id: str) -> Optional[Dict]:
        sport = self.SPORT_MAP.get(competition)
        url = f"{self.base}/sports/{sport}/odds-history"
        params = {
            "apiKey": self.api_key,
            "regions": "eu",
            "markets": "h2h",
            "eventIds": event_id,
        }
        r = requests.get(url, params=params, timeout=15)
        time.sleep(2)
        return r.json() if r.ok else None

# ─── Feature Engineering ──────────────────────────────────────────────────────
def compute_form_points(matches: List[Dict], team_id: int, last_n: int = 5,
                        home_only: bool = False) -> float:
    """
    Calcula pontos recentes com peso exponencial decrescente.
    Retorna valor entre 0 e last_n*3.
    """
    relevant = []
    for m in matches:
        if home_only and m.get("homeTeam", {}).get("id") != team_id:
            continue
        relevant.append(m)

    relevant = relevant[-last_n:]
    if not relevant:
        return 0.0

    weights = [0.9 ** i for i in range(len(relevant) - 1, -1, -1)]
    points = []

    for m in relevant:
        ht = m.get("homeTeam", {}).get("id")
        score = m.get("score", {}).get("fullTime", {})
        h_goals = score.get("home", 0) or 0
        a_goals = score.get("away", 0) or 0

        if ht == team_id:
            pts = 3 if h_goals > a_goals else (1 if h_goals == a_goals else 0)
        else:
            pts = 3 if a_goals > h_goals else (1 if h_goals == a_goals else 0)
        points.append(pts)

    return sum(w * p for w, p in zip(weights, points))

def compute_avg_goals(matches: List[Dict], team_id: int,
                      scored: bool = True, last_n: int = 10) -> float:
    """Média de gols marcados ou sofridos."""
    goals = []
    for m in matches[-last_n:]:
        ht = m.get("homeTeam", {}).get("id")
        score = m.get("score", {}).get("fullTime", {})
        h = score.get("home", 0) or 0
        a = score.get("away", 0) or 0

        if ht == team_id:
            goals.append(h if scored else a)
        else:
            goals.append(a if scored else h)

    return sum(goals) / len(goals) if goals else 0.0

def implied_probability(odd: float) -> float:
    """Converte odd decimal para probabilidade sem margem (simples)."""
    return 1.0 / odd if odd > 0 else 0.0

def remove_margin(p_home: float, p_draw: float, p_away: float):
    """Remove margem do bookmaker (método de divisão)."""
    total = p_home + p_draw + p_away
    return p_home/total, p_draw/total, p_away/total

def expected_value(model_prob: float, decimal_odd: float) -> float:
    """EV = modelo_prob × odd - 1."""
    return model_prob * decimal_odd - 1.0

def half_kelly(prob: float, odd: float, max_stake: float = 0.05) -> float:
    """Half-Kelly fraction, limitado ao máximo definido."""
    b = odd - 1.0
    q = 1.0 - prob
    kelly = (b * prob - q) / b if b > 0 else 0.0
    half  = kelly / 2.0
    return min(max(half, 0.0), max_stake)

# ─── Modelo ELO (integrado) ───────────────────────────────────────────────────
class SimpleElo:
    BASE = 1500
    HOME_ADV = 100

    def __init__(self):
        self.ratings: Dict[int, float] = {}

    def get(self, team_id: int) -> float:
        return self.ratings.get(team_id, self.BASE)

    def predict_home(self, home_id: int, away_id: int) -> float:
        delta = self.get(home_id) - self.get(away_id) + self.HOME_ADV
        return 1.0 / (1.0 + 10 ** (-delta / 400))

    def update(self, home_id, away_id, h_goals, a_goals, k=40):
        eh = self.predict_home(home_id, away_id)
        sh = 1.0 if h_goals > a_goals else (0.5 if h_goals == a_goals else 0.0)
        gdm = 1.0 if abs(h_goals - a_goals) <= 1 else (
              1.5 if abs(h_goals - a_goals) == 2 else (11 + abs(h_goals - a_goals)) / 8)
        delta = k * gdm * (sh - eh)
        self.ratings[home_id] = self.get(home_id) + delta
        self.ratings[away_id] = self.get(away_id) - delta

# ─── Pipeline Principal ───────────────────────────────────────────────────────
def build_dataset(competition: str, seasons: List[int],
                  output_path: str = "football_dataset.csv"):
    """
    Pipeline completo: coleta → features → CSV pronto para ML.
    """
    fd_client   = FootballDataClient(FOOTBALL_DATA_TOKEN)
    odds_client = OddsClient(ODDS_API_KEY)
    elo         = SimpleElo()

    rows = []
    print(f"\n📊 Coletando dados: {competition} | Temporadas: {seasons}")

    for season in seasons:
        print(f"\n  Temporada {season}...")
        matches = fd_client.get_matches(competition, season=season)
        print(f"  {len(matches)} partidas encontradas.")

        # Ordenar cronologicamente para atualizar ELO em ordem
        matches.sort(key=lambda m: m.get("utcDate", ""))

        team_history: Dict[int, List] = {}

        for match in matches:
            status = match.get("status", "")
            if status not in ("FINISHED",):
                continue

            home = match.get("homeTeam", {})
            away = match.get("awayTeam", {})
            score = match.get("score", {}).get("fullTime", {})

            h_id = home.get("id"); a_id = away.get("id")
            h_goals = score.get("home"); a_goals = score.get("away")
            if None in (h_id, a_id, h_goals, a_goals):
                continue

            # Histórico por time
            if h_id not in team_history: team_history[h_id] = []
            if a_id not in team_history: team_history[a_id] = []

            h_hist = team_history[h_id]
            a_hist = team_history[a_id]

            # ── Features ──
            row = {
                "match_id":           match.get("id"),
                "date":               match.get("utcDate", "")[:10],
                "season":             season,
                "league":             competition,
                "home_team_id":       h_id,
                "home_team_name":     home.get("name", ""),
                "away_team_id":       a_id,
                "away_team_name":     away.get("name", ""),

                # Força
                "att_strength_home":  compute_avg_goals(h_hist, h_id, scored=True),
                "def_strength_home":  compute_avg_goals(h_hist, h_id, scored=False),
                "att_strength_away":  compute_avg_goals(a_hist, a_id, scored=True),
                "def_strength_away":  compute_avg_goals(a_hist, a_id, scored=False),

                # Forma
                "form_pts_5_home":    compute_form_points(h_hist, h_id, 5),
                "form_pts_10_home":   compute_form_points(h_hist, h_id, 10),
                "form_pts_5_away":    compute_form_points(a_hist, a_id, 5),
                "form_pts_10_away":   compute_form_points(a_hist, a_id, 10),

                # ELO (antes do update)
                "elo_home":           elo.get(h_id),
                "elo_away":           elo.get(a_id),
                "elo_diff":           elo.get(h_id) - elo.get(a_id),
                "elo_prob_home":      elo.predict_home(h_id, a_id),

                # Targets
                "home_goals_actual":  h_goals,
                "away_goals_actual":  a_goals,
                "result_1x2":         0 if h_goals > a_goals else (1 if h_goals == a_goals else 2),
                "btts":               int(h_goals > 0 and a_goals > 0),
                "over_2_5":           int(h_goals + a_goals > 2),
                "total_goals":        h_goals + a_goals,
            }

            # Momentos
            row["momentum_home"] = row["form_pts_5_home"] - row["form_pts_10_home"]
            row["momentum_away"] = row["form_pts_5_away"] - row["form_pts_10_away"]

            rows.append(row)

            # Atualizar histórico e ELO
            team_history[h_id].append(match)
            team_history[a_id].append(match)
            elo.update(h_id, a_id, h_goals, a_goals)

    # ── Salvar CSV ──
    if not rows:
        print("⚠️  Nenhuma partida coletada.")
        return

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ Dataset salvo: {output_path} ({len(rows)} partidas)")
    return output_path

# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Football Data Collector")
    parser.add_argument("--competition", default="WC", help="Código da competição")
    parser.add_argument("--seasons", nargs="+", type=int, default=[2022, 2018, 2014])
    parser.add_argument("--output", default="football_dataset.csv")
    args = parser.parse_args()

    build_dataset(args.competition, args.seasons, args.output)