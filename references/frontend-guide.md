# Frontend Guide — Site de Previsões de Futebol

## Stack Recomendada

```
Frontend:  Next.js 14+ (App Router) + Tailwind CSS
Backend:   FastAPI (Python) — integra diretamente com os modelos
Database:  PostgreSQL (dados históricos) + Redis (cache de previsões)
Hosting:   Vercel (frontend) + Railway/Render (API Python)
Auth:      Clerk ou NextAuth.js
```

---

## Estrutura de Páginas

```
/                       → Landing page + previsões destaque do dia
/predictions            → Todas as previsões do dia (filtráveis por liga)
/predictions/[id]       → Análise detalhada de uma partida
/leagues/[league]       → Previsões por liga
/world-cup-2026         → Seção especial Copa do Mundo 🏆
/stats                  → Performance histórica do modelo (transparência)
/how-it-works           → Explicação metodológica (converte usuário)
/dashboard (premium)    → Painel com kelly calculator, tracking de apostas
```

---

## Componente: Card de Previsão (React)

```tsx
// components/PredictionCard.tsx
interface PredictionCardProps {
  homeTeam: string;
  awayTeam: string;
  league: string;
  kickoff: string;
  probs: { home: number; draw: number; away: number };
  odds: { home: number; draw: number; away: number };
  valueBets: Array<{ market: string; ev: number; kelly: number }>;
  confidence: "high" | "medium" | "low";
}

export function PredictionCard({ homeTeam, awayTeam, league, kickoff,
  probs, odds, valueBets, confidence }: PredictionCardProps) {
  return (
    <div className="bg-white rounded-xl shadow-lg p-6 border border-gray-100">
      {/* Header */}
      <div className="flex justify-between items-center mb-4">
        <span className="text-xs font-semibold text-indigo-600 uppercase">{league}</span>
        <span className="text-xs text-gray-400">{kickoff}</span>
      </div>
      
      {/* Teams */}
      <div className="flex justify-between items-center mb-6">
        <span className="font-bold text-lg">{homeTeam}</span>
        <span className="text-gray-400 text-sm">vs</span>
        <span className="font-bold text-lg">{awayTeam}</span>
      </div>
      
      {/* Probability Bars */}
      <div className="mb-4">
        <ProbabilityBar label="Casa" prob={probs.home} odd={odds.home} />
        <ProbabilityBar label="Empate" prob={probs.draw} odd={odds.draw} />
        <ProbabilityBar label="Fora" prob={probs.away} odd={odds.away} />
      </div>
      
      {/* Value Bets */}
      {valueBets.length > 0 && (
        <div className="bg-green-50 rounded-lg p-3 mt-4">
          <p className="text-xs font-bold text-green-700 mb-2">✅ VALUE BETS IDENTIFICADAS</p>
          {valueBets.map(bet => (
            <div key={bet.market} className="flex justify-between text-sm">
              <span className="font-medium">{bet.market}</span>
              <span className="text-green-600 font-bold">EV: +{(bet.ev*100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      )}
      
      {/* Confidence Badge */}
      <div className="mt-4 flex justify-end">
        <ConfidenceBadge level={confidence} />
      </div>
    </div>
  );
}
```

---

## API Endpoints (FastAPI)

```python
# api/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Football Predictor API")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"])

@app.get("/api/predictions/today")
async def get_today_predictions():
    """Retorna todas as previsões do dia com EV e Kelly."""
    # 1. Buscar partidas do dia
    # 2. Rodar pipeline de features
    # 3. Aplicar modelos
    # 4. Filtrar value bets
    # 5. Retornar JSON estruturado
    pass

@app.get("/api/predictions/{match_id}")
async def get_match_prediction(match_id: int):
    """Análise detalhada de uma partida específica."""
    pass

@app.get("/api/performance")
async def get_model_performance():
    """Histórico de performance do modelo (transparência)."""
    return {
        "total_predictions": 1243,
        "value_bets_hit_rate": 0.54,
        "roi_last_30_days": 0.082,
        "avg_rps": 0.197,
        "clv_avg": 0.023,
    }

@app.get("/api/world-cup-2026/groups")
async def get_world_cup_predictions():
    """Previsões Copa do Mundo por grupo."""
    pass
```

---

## Estratégia de Conteúdo para Copa do Mundo 2026

```
Fase 1 (Jan-Mai 2026): Construção de audiência
  ├── Publicar análises de partidas das grandes ligas
  ├── Conteúdo educativo: "Como ler nossas previsões"
  ├── Canal YouTube: explicar o modelo de forma simples
  └── Newsletter semanal com value bets da semana

Fase 2 (Jun 2026 — Durante a Copa):
  ├── Previsões de TODOS os jogos da fase de grupos
  ├── Calculadora de odds interativa no site
  ├── Live updates das probabilidades (odds movement)
  ├── Ranking dos grupos em tempo real
  └── Parceria com canais de apostas (afiliados)

Monetização:
  ├── Plano Free: 3 previsões/dia
  ├── Plano Pro (R$49/mês): Todas as previsões + Kelly calculator
  ├── Afiliados: Comissão de casas de apostas (Bet365, etc.)
  └── Patrocínio de canais: YouTube + Telegram + TikTok
```

---

## SEO & Distribuição

```
Palavras-chave alvo:
  - "palpites futebol hoje"
  - "previsão Copa do Mundo 2026"
  - "value bet futebol"
  - "apostas futebol análise"

Canais de distribuição:
  - Telegram: bot de previsões diárias automático
  - Twitter/X: thread de análises pré-jogo
  - YouTube: análises em vídeo com dados do modelo
  - TikTok: "3 apostas com valor para hoje" (formato curto)
```