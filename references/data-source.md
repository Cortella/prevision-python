# Fontes de Dados Públicas — Guia Completo

## football-data.org (Recomendado como Principal)

```python
BASE_URL = "https://api.football-data.org/v4"
HEADERS = {"X-Auth-Token": "SEU_TOKEN_AQUI"}

ENDPOINTS = {
    "competições":    "/competitions",
    "partidas":       "/competitions/{code}/matches",
    "standings":      "/competitions/{code}/standings",
    "time":           "/teams/{id}",
    "partida_detalhe":"/matches/{id}",
}

# Competições disponíveis no plano gratuito:
COMPETICOES_FREE = {
    "PL":  "Premier League",
    "PD":  "La Liga",
    "BL1": "Bundesliga",
    "SA":  "Serie A",
    "FL1": "Ligue 1",
    "CL":  "Champions League",
    "EC":  "Euro Championship",
    "WC":  "Copa do Mundo",  # ← FOCO PRINCIPAL
}
```

### Exemplo de Coleta
```python
import requests
import time

def get_matches(competition_code, season=None, matchday=None):
    url = f"{BASE_URL}/competitions/{competition_code}/matches"
    params = {}
    if season:    params["season"] = season
    if matchday:  params["matchday"] = matchday
    
    r = requests.get(url, headers=HEADERS, params=params)
    time.sleep(6)  # respeitar rate limit: 10 req/min
    return r.json()["matches"]
```

---

## API-Football via RapidAPI (xG e Stats Avançadas)

```python
BASE_URL = "https://v3.football.api-sports.io"
HEADERS = {
    "x-rapidapi-host": "v3.football.api-sports.io",
    "x-rapidapi-key": "SEU_KEY_RAPIDAPI"
}

ENDPOINTS_XG = {
    "fixtures":         "/fixtures",
    "statistics":       "/fixtures/statistics",
    "events":           "/fixtures/events",
    "lineups":          "/fixtures/lineups",
    "players_stats":    "/fixtures/players",
    "odds_historico":   "/odds",
    "predictions":      "/predictions",  # próprias previsões da API
}

# Limite gratuito: 100 req/dia — usar com cuidado
# Estratégia: coletar dados de partidas já encerradas em batch diário
```

---

## The Odds API (Odds em Tempo Real)

```python
BASE_URL = "https://api.the-odds-api.com/v4"
API_KEY = "SEU_KEY"

# Odds de múltiplas casas em um único request
def get_odds(sport="soccer_fifa_world_cup", region="eu", market="h2h"):
    url = f"{BASE_URL}/sports/{sport}/odds"
    params = {
        "apiKey": API_KEY,
        "regions": region,      # eu, uk, us, au
        "markets": market,       # h2h, spreads, totals
        "oddsFormat": "decimal",
        "dateFormat": "iso"
    }
    return requests.get(url, params=params).json()

# Casas disponíveis: Bet365, Pinnacle, William Hill, Betfair, etc.
# Pinnacle é a referência sharp — usar como benchmark
```

---

## Understat (xG Histórico — Scraping)

```python
# Top 6 ligas com xG desde 2014/15
LIGAS_UNDERSTAT = ["EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1", "RFPL"]

import json
import re

def get_understat_league(league, season):
    """Extrai dados de xG do Understat via scraping."""
    url = f"https://understat.com/league/{league}/{season}"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    
    # Dados estão em variáveis JS na página
    pattern = r"var datesData\s*=\s*JSON\.parse\('(.+?)'\)"
    raw = re.search(pattern, r.text).group(1)
    data = json.loads(raw.encode().decode('unicode_escape'))
    return data
```

---

## Estratégia de Coleta para Copa do Mundo 2026

```python
WORLD_CUP_STRATEGY = {
    "fase_grupos": {
        "fonte_principal": "football-data.org (WC)",
        "dados_historicos": "Copas 1998-2022 via football-data + Wikipedia",
        "odds": "The Odds API",
        "analise_especial": [
            "ELO FIFA como feature principal (poucos dados H2H)",
            "Fadiga de viagem (distância sede → país)",
            "Altitude das sedes",
            "Temperatura média das sedes",
            "Experiência Copa (nº de copas jogadas por jogador-chave)",
        ]
    },
    "fase_eliminatoria": {
        "ajuste": "Reponderar form recente > histórico longo",
        "feature_extra": "Pressão de penalty (taxa histórica em pênaltis)",
    }
}
```

---

## Pipeline de Coleta Automatizado

```python
# Coletar diariamente via cron job / GitHub Actions
SCHEDULE = {
    "08:00": "get_upcoming_matches(next_3_days)",
    "09:00": "get_latest_odds()",
    "10:00": "compute_features()",
    "10:30": "run_models()",
    "11:00": "publish_predictions()",
    "23:00": "collect_results() → update_dataset()",
}
```