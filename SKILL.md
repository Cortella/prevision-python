---
name: football-predictor
description: >
  Use this skill for any task involving football (soccer) match prediction, sports betting analysis,
  ROI optimization for betting markets, expected goals (xG) modeling, Poisson-based outcome prediction,
  Kelly Criterion stake sizing, data collection from public football APIs, model comparison/benchmarking,
  feature engineering for ML pipelines, or building prediction dashboards for bet recommendation sites.
  Trigger whenever the user mentions: predictions, apostas (bets), futebol (football), odds, ROI,
  expected value (EV), xG, machine learning for sports, Copa do Mundo, or wants to build a tipster
  platform. This skill covers the full stack: data ingestion → statistical modeling → ML-ready output.
---

# Football Prediction Skill

**Foco:** Análise preditiva de futebol com ROI positivo em casas de apostas  
**Stack:** Dados públicos → Modelos estatísticos → ML pipeline → Recomendação de apostas

---

## 1. Visão Geral da Arquitetura

```
[APIs Públicas] → [Coleta & Normalização] → [Feature Engineering]
      ↓                                              ↓
[Modelo Dixon-Coles / Poisson] ←→ [Modelo ELO / Bayesiano]
      ↓                                              ↓
[Comparação de Modelos (AUC, Brier, RPS)] → [Melhor Modelo]
      ↓
[Expected Value vs Odds da Casa] → [Kelly Criterion] → [Recomendação]
      ↓
[Dataset ML (CSV/JSON)] → [Futura alimentação XGBoost/LSTM]
```

---

## 2. Fontes de Dados Públicas (Gratuitas)

### APIs Primárias — ler `references/data-sources.md` para detalhes completos

| Fonte                        | URL                         | Dados                            | Limite Gratuito |
| ---------------------------- | --------------------------- | -------------------------------- | --------------- |
| **football-data.org**        | `api.football-data.org/v4`  | Resultados, tabelas, fixtures    | 10 req/min      |
| **API-Football (RapidAPI)**  | `v3.football.api-sports.io` | xG, estatísticas, odds           | 100 req/dia     |
| **OpenLigaDB**               | `api.openligadb.de`         | Bundesliga completa              | Ilimitado       |
| **The Odds API**             | `api.the-odds.io/v4`        | Odds em tempo real (500 req/mês) | 500/mês         |
| **Transfermarkt (scraping)** | `transfermarkt.com`         | Valor de elenco, lesões          | Scraping ético  |
| **Understat**                | `understat.com`             | xG histórico top 6 ligas         | Scraping        |
| **FBref / StatsBomb**        | `fbref.com`                 | Stats avançadas                  | Scraping        |

### Estratégia de Coleta Recomendada

```
Copa do Mundo / Grandes Torneios → football-data.org (mais estável)
Odds em tempo real              → The Odds API
xG e stats avançadas           → API-Football (RapidAPI free tier)
Dados históricos profundos     → Understat scraping + FBref
```

---

## 3. Modelo Principal: Dixon-Coles Modificado

### 3.1 Formulação Matemática

O modelo base usa distribuição de Poisson bivariada com correção de baixo placar:

```
P(HomeGoals = x, AwayGoals = y) = τ(x,y,λ,μ,ρ) · Poisson(x|λ) · Poisson(y|μ)
```

Onde:

- **λ** = força de ataque casa × fraqueza defesa fora × vantagem casa
- **μ** = força de ataque fora × fraqueza defesa casa
- **ρ** = fator de correlação para resultados baixos (0-0, 1-0, 0-1, 1-1)
- **τ(x,y)** = fator de correção Dixon-Coles

### 3.2 Equação Expandida com Variáveis Independentes

```
log(λᵢⱼ) = μ_base + α_i(ataque_i) + β_j(defesa_j) + γ(home) + δ₁(form_i) + δ₂(fatigue_i) + δ₃(elo_diff)

log(μᵢⱼ) = μ_base + α_j(ataque_j) + β_i(defesa_i) + δ₁(form_j) + δ₂(fatigue_j)
```

### 3.3 Variáveis Independentes (Features)

```python
FEATURES = {
    # --- Força das Equipes ---
    "attack_strength_home":    "Média de gols marcados (casa, últimas 10 partidas)",
    "defense_strength_home":   "Média de gols sofridos (casa, últimas 10 partidas)",
    "attack_strength_away":    "Média de gols marcados (fora, últimas 10 partidas)",
    "defense_strength_away":   "Média de gols sofridos (fora, últimas 10 partidas)",

    # --- Forma Recente (decay exponencial) ---
    "form_home_5":             "Pontos últimos 5 jogos (peso: 1.0, 0.9, 0.8, 0.7, 0.6)",
    "form_away_5":             "Pontos últimos 5 jogos (fora)",
    "momentum_index":          "Tendência: form_5 - form_10 (positivo = ascendente)",

    # --- ELO Rating ---
    "elo_home":                "Rating ELO atual do time da casa",
    "elo_away":                "Rating ELO atual do time visitante",
    "elo_diff":                "elo_home - elo_away (diferencial)",
    "elo_probability":         "P(vitória casa) via ELO = 1/(1+10^(-elo_diff/400))",

    # --- Expected Goals (xG) ---
    "xg_home_season":          "xG médio por jogo na temporada (casa)",
    "xg_away_season":          "xG médio por jogo na temporada (fora)",
    "xg_conceded_home":        "xGA médio sofrido (casa)",
    "xg_conceded_away":        "xGA médio sofrido (fora)",
    "xg_overperformance":      "gols_reais - xG (superação ou subperformance)",

    # --- Fadiga & Calendário ---
    "days_since_last_match_h": "Dias de descanso time casa",
    "days_since_last_match_a": "Dias de descanso time visitante",
    "matches_last_30d_home":   "Volume de jogos no mês (fadiga)",
    "travel_distance_away":    "Distância viagem em km (impacto visitante)",

    # --- Contexto do Jogo ---
    "home_advantage":          "Fator vantagem casa (liga-específico)",
    "league_tier":             "Nível da liga (1=top, 5=baixo)",
    "match_importance":        "Classificação em jogo? (0-1 score)",
    "h2h_home_winrate":        "Taxa de vitória H2H últimos 5 encontros",
    "h2h_avg_goals":           "Média de gols H2H histórico",

    # --- Mercado ---
    "opening_odds_home":       "Odds de abertura 1 (casa)",
    "opening_odds_draw":       "Odds de abertura X (empate)",
    "opening_odds_away":       "Odds de abertura 2 (fora)",
    "odds_movement_home":      "Variação das odds abertura→fechamento (%)",
    "market_implied_prob":     "Probabilidade implícita das odds (sem margem)",
    "pinnacle_line":           "Odds Pinnacle (referência sharp)",
}
```

---

## 4. Modelos para Comparação

> Para detalhes de implementação de cada modelo → `references/models.md`

### 4.1 Modelo A: Poisson Bivariado (Dixon-Coles)

- Base estatística clássica, boa interpretabilidade
- Melhor para: estimativa de placar exato e handicap asiático

### 4.2 Modelo B: ELO Adaptativo

- Rating dinâmico simples, fácil de manter
- Melhor para: previsão 1X2, Copa do Mundo (poucos dados históricos)

### 4.3 Modelo C: Regressão Logística Bayesiana

- Incorpora incerteza de forma nativa
- Melhor para: mercados de baixo volume / ligas menores

### 4.4 Métricas de Comparação entre Modelos

```python
METRICS = {
    "Brier Score":      "Erro quadrático médio das probabilidades (menor = melhor)",
    "Log Loss":         "Cross-entropy das probabilidades previstas",
    "RPS":              "Ranked Probability Score — padrão ouro em apostas",
    "AUC-ROC":          "Área sob curva (capacidade discriminativa)",
    "Calibration":      "Curva de calibração (prob prevista vs freq real)",
    "ROI Simulado":     "ROI backtested com Kelly sizing",
    "CLV":              "Closing Line Value — benchmark de sharp bettor",
}
```

**RPS é o índice mais importante** — penaliza erros de ordenação (dizer 80% para um time que perde é pior que dizer 55%).

---

## 5. Expected Value & Kelly Criterion

### 5.1 Expected Value (EV)

```
EV = (Probabilidade_Modelo × Odds_Decimal) - 1

EV > 0.05  → Value bet confirmada (edge de 5%+)
EV > 0.10  → Forte valor
EV < 0     → Sem valor (não apostar)
```

### 5.2 Kelly Criterion (Tamanho da Aposta)

```
f* = (b·p - q) / b

Onde:
  b = odds_decimal - 1  (lucro por unidade)
  p = probabilidade_modelo
  q = 1 - p

Usar HALF-KELLY (f*/2) para gestão de risco conservadora
Limite máximo por aposta: 5% da banca
```

### 5.3 Fluxo de Decisão

```
modelo_prob > implied_odds_prob + threshold(0.05)?
  ├── SIM → Calcular EV → EV > 0 → Calcular Kelly → Recomendar
  └── NÃO → Sem edge → Não recomendar
```

---

## 6. Pipeline de Dados para ML

> Script completo → `scripts/data_collector.py`  
> Schema do dataset → `references/ml-schema.md`

### 6.1 Estrutura do Dataset de Saída

```python
# Cada linha = uma partida
ML_DATASET_COLUMNS = [
    # Identificadores
    "match_id", "date", "league", "season", "home_team", "away_team",

    # Features (todas as variáveis da seção 3.3)
    *FEATURES.keys(),

    # Targets (para treino supervisionado)
    "result_1x2",          # 0=casa, 1=empate, 2=fora
    "home_goals",          # gols casa
    "away_goals",          # gols fora
    "btts",                # ambas marcam (bool)
    "over_2_5",            # mais de 2.5 gols (bool)

    # Metadados do modelo
    "model_a_prob_home",   # Dixon-Coles
    "model_b_prob_home",   # ELO
    "model_c_prob_home",   # Bayesiano
    "ensemble_prob_home",  # média ponderada
    "ev_home", "ev_draw", "ev_away",
    "kelly_stake",
    "closing_odds_home",   # para calcular CLV
    "was_value_bet",       # EV > 0.05 (bool)
    "bet_won",             # resultado real (bool)
]
```

---

## 7. Instruções de Uso desta Skill

### Quando o usuário pede análise de uma partida específica:

1. Identificar os times e competição
2. Consultar `references/data-sources.md` para endpoint correto
3. Executar pipeline de features com `scripts/data_collector.py`
4. Rodar Modelo A (Dixon-Coles) como baseline
5. Comparar com Modelo B (ELO) usando RPS
6. Calcular EV vs odds de mercado
7. Apresentar recomendação com Kelly sizing

### Quando o usuário pede backtesting:

→ Ler `references/backtesting.md`

### Quando o usuário pede dashboard / site:

→ Ler `references/frontend-guide.md`

### Quando o usuário pede ML pipeline completo:

→ Ler `references/ml-pipeline.md`

---

## 8. Outputs Padrão

Todo output desta skill deve incluir:

```markdown
## Análise: [Casa] vs [Fora] — [Competição] — [Data]

### Probabilidades do Modelo

| Resultado | Modelo A | Modelo B | Ensemble | Implied Odds |
| --------- | -------- | -------- | -------- | ------------ |
| Casa      | 48%      | 51%      | 49%      | 42%          |
| Empate    | 26%      | 23%      | 25%      | 28%          |
| Fora      | 26%      | 26%      | 26%      | 30%          |

### Value Bets Identificadas

| Mercado  | EV    | Kelly | Recomendação |
| -------- | ----- | ----- | ------------ |
| 1 (Casa) | +8.3% | 4.2%  | ✅ APOSTAR   |

### Confiança do Modelo

RPS: 0.187 | AUC: 0.71 | Calibração: BOA
```

---

## Avisos Importantes

⚠️ **Responsabilidade:** Modelos preditivos nunca garantem lucro. ROI positivo esperado ≠ lucro garantido no curto prazo.  
⚠️ **Variância:** Mesmo com edge de 5%, é necessário banca para sustentar variância de 500+ apostas.  
⚠️ **Gestão de Banca:** Kelly nunca deve ser usado em valor cheio — sempre half-Kelly ou menos.  
⚠️ **Dados:** A qualidade do modelo depende diretamente da qualidade dos dados coletados.
