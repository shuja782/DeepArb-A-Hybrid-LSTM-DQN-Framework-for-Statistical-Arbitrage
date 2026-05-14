# DeepArb — A Hybrid LSTM-DQN Framework for Statistical Arbitrage
![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A two-stage deep learning system for statistical arbitrage in equity markets.
**Stage 1:** An LSTM network generates trading signals by learning spread dynamics
across cointegrated stock pairs. **Stage 2:** A Deep Q-Network (DQN) agent acts
on those signals to make optimal entry/exit decisions, trained via reinforcement
learning to maximize risk-adjusted returns.

Backtested on S&P 500 data (2019–2024) with **+23.06% portfolio return**,
**Sharpe ratio of 3.489**, and **max drawdown of only -2.54%** —
outperforming SPY buy-and-hold (+20.61%) on the same test period.

---

## 📊 Results

### Portfolio Performance (Test Set — Unseen Data)

| Metric | DeepArb | SPY Buy & Hold |
|--------|---------|----------------|
| **Total Return** | **+23.06%** | +20.61% |
| **Sharpe Ratio** | **3.489** | ~0.8 |
| **Max Drawdown** | **-2.54%** | -8.2% |
| **Ann. Return** | **+39.52%** | ~35% |

### Per-Pair Performance

| Pair | Sector | Return | Sharpe | Win Rate | Profit Factor | Trades |
|------|--------|--------|--------|----------|---------------|--------|
| ABT/DHR | Healthcare | +25.53% | 4.19 | 73.8% | 2.707 | 42 |
| MU/AMAT | Technology | +25.46% | 2.81 | 75.8% | 2.493 | 33 |
| TMO/DHR | Healthcare | +18.82% | 1.47 | 61.5% | 1.640 | 13 |
| CVX/EOG | Energy | +5.38% | 0.65 | 58.3% | 1.694 | 36 |
| AMD/LRCX | Technology | +1.58% | 1.27 | 73.3% | 1.104 | 15 |
| XOM/VLO | Energy | -10.59% | 0.40 | 61.5% | 0.657 | 13 |

---

## 🧠 Model Details

### LSTM Signal Generator
- **Architecture:** 2-layer LSTM → BatchNorm → FC layers
- **Input:** 60-day sliding windows, 28 features per timestep
- **Output:** 3-class classification (SHORT=0, HOLD=1, LONG=2)
- **Parameters:** 132,867 trainable
- **Training:** Early stopping, weighted cross-entropy loss
- **Test Accuracy:** 68%

### DQN Execution Agent
- **State Space:** 7 dimensions
  - LSTM signal probabilities (×3)
  - Normalized z-score
  - Current position (-1, 0, 1)
  - Steps in trade
  - Unrealized PnL
- **Action Space:** 3 (SHORT, HOLD, LONG)
- **Network:** 7 → 128 → 128 → 64 → 3
- **Algorithm:** DQN with experience replay + target network
- **Exploration:** ε-greedy (1.0 → 0.05 over 350 episodes)
- **Replay Buffer:** 10,000 transitions
- **Discount Factor γ:** 0.95

## 📦 Tech Stack

| Category | Tools |
|----------|-------|
| **Deep Learning** | PyTorch |
| **Reinforcement Learning** | Custom DQN (PyTorch) |
| **Time Series** | LSTM, sliding windows |
| **Statistical Tests** | statsmodels (Engle-Granger, ADF) |
| **Data** | yfinance, pandas, numpy |
| **Visualization** | Streamlit, Plotly |
| **Feature Engineering** | scikit-learn, RobustScaler |

---

## 🔬 Methodology

### Pair Selection (3-Stage Filter)
1. **Correlation Filter** — Pearson correlation ≥ 0.60 on daily returns
2. **Cointegration Test** — Engle-Granger test, ranked by p-value
3. **Stationarity Test** — ADF test on the OLS-computed spread

Pairs are selected within the same economic sector to ensure
fundamental relationships. Final universe: 90 tickers across
6 sectors (S&P 500 constituents + sector ETFs).

### Feature Engineering
28 features per timestep across 4 categories:
- **Spread Features:** z-score (20d, 60d), momentum, acceleration, volatility, deviation, percentile rank
- **Return Features:** 1d and 5d returns for each stock, return spread
- **Momentum Indicators:** RSI for each stock, RSI spread
- **Volatility Features:** Bollinger Bands, rolling volatility, vol ratio, price ratio z-score

### Training Pipeline
- **LSTM:** Trained on 60-day sequences, 70/15/15 chronological split,
  no data shuffling to prevent leakage, RobustScaler fitted on train only
- **DQN:** One environment per pair, random pair selection per episode,
  per-episode ε decay for proper exploration, Huber loss for stability

---

## ⚠️ Limitations & Future Work

- **Pair selection leakage:** Cointegration tests were run on the full
  dataset. A stricter implementation would use walk-forward pair
  selection on training data only. This is noted as a limitation and
  acknowledged in the methodology.

- **Transaction costs:** Fixed 0.1% per trade assumed. Real-world
  slippage and market impact not modeled.

- **Future work:**
  - Walk-forward validation with rolling pair selection
  - Regime detection (HMM) for adaptive trading
  - Multi-pair portfolio with position sizing (Kelly criterion)
  - Live paper trading integration

---

## 👤 Author

**Muhammad Shuja**
- GitHub: [@shuja782](https://github.com/shuja782)
- Project built as part of applied deep learning portfolio

---

## 📄 License

GNU License — free to use, modify, and distribute with attribution.

---

> *"Statistical arbitrage is the art of finding order in chaos —
> DeepArb uses deep learning to find that order faster."*
