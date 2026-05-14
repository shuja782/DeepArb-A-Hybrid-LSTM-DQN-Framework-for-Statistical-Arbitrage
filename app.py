import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
import torch
import torch.nn as nn
import pickle
import json
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from sklearn.preprocessing import RobustScaler
from collections import deque
import warnings
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title   = "DeepArb",
    page_icon    = "📈",
    layout       = "wide",
    initial_sidebar_state = "expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 15px;
    }

    [data-testid="metric-container"] label {
        color: #8b949e !important;
        font-size: 0.85rem !important;
    }

    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #e6edf3 !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }

    /* Headers */
    h1, h2, h3 {
        color: #e6edf3 !important;
    }

    /* Divider */
    hr {
        border-color: #30363d;
    }

    /* Select box */
    [data-testid="stSelectbox"] {
        background-color: #161b22;
    }

    /* Info boxes */
    .info-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }

    .metric-positive { color: #3fb950; font-weight: 700; }
    .metric-negative { color: #f85149; font-weight: 700; }
    .metric-neutral  { color: #8b949e; font-weight: 700; }

    /* Badge */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    .badge-green  { background-color: #1a4731; color: #3fb950; border: 1px solid #3fb950; }
    .badge-red    { background-color: #3d1a1a; color: #f85149; border: 1px solid #f85149; }
    .badge-blue   { background-color: #1a2d4d; color: #58a6ff; border: 1px solid #58a6ff; }
    .badge-orange { background-color: #3d2a1a; color: #f0883e; border: 1px solid #f0883e; }

    /* Table styling */
    .dataframe {
        background-color: #161b22 !important;
        color: #e6edf3 !important;
    }

    /* Plotly chart background override */
    .js-plotly-plot {
        border-radius: 10px;
        overflow: hidden;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #161b22;
        border-radius: 10px;
        padding: 5px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #8b949e;
        border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #21262d;
        color: #e6edf3 !important;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# MODELS & ARCHITECTURE
# ═══════════════════════════════════════════════════════

class DeepArbLSTM(nn.Module):
    def __init__(self, n_features, hidden1=128, hidden2=64, n_classes=3, dropout=0.4):
        super(DeepArbLSTM, self).__init__()
        self.lstm1   = nn.LSTM(n_features, hidden1, num_layers=1, batch_first=True)
        self.lstm2   = nn.LSTM(hidden1, hidden2, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.bn      = nn.BatchNorm1d(hidden2)
        self.fc1     = nn.Linear(hidden2, 32)
        self.fc2     = nn.Linear(32, n_classes)
        self.relu    = nn.ReLU()

    def forward(self, x):
        out, _ = self.lstm1(x)
        out     = self.dropout(out)
        out, _ = self.lstm2(out)
        out     = out[:, -1, :]
        out     = self.bn(out)
        out     = self.dropout(out)
        out     = self.relu(self.fc1(out))
        out     = self.dropout(out)
        return self.fc2(out)

class DQNetwork(nn.Module):
    def __init__(self, state_size=7, action_size=3):
        super(DQNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 128),        nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),         nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.net(x)

# ═══════════════════════════════════════════════════════
# DATA LOADING (cached)
# ═══════════════════════════════════════════════════════

@st.cache_resource
def load_models():
    device = torch.device('cpu')

    lstm_ckpt = torch.load('models/deeparb_lstm.pt', map_location=device, weights_only=False)
    n_features = lstm_ckpt['n_features']
    lstm_model = DeepArbLSTM(n_features=n_features)
    lstm_model.load_state_dict(lstm_ckpt['model_state_dict'])
    lstm_model.eval()

    dqn_ckpt = torch.load('models/deeparb_dqn.pt', map_location=device, weights_only=False)
    dqn_model = DQNetwork(state_size=7, action_size=3)
    dqn_model.load_state_dict(dqn_ckpt['policy_net_state'])
    dqn_model.eval()

    return lstm_model, dqn_model, n_features

@st.cache_data
def load_static_data():
    final_pairs      = pd.read_csv('data/selected_pairs.csv')
    backtest_summary = pd.read_csv('data/backtest_summary.csv')
    trade_log        = pd.read_csv('data/trade_log.csv')

    with open('data/feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)

    return final_pairs, backtest_summary, trade_log, feature_cols

@st.cache_data(ttl=3600)
def fetch_2025_data(tickers):
    data = yf.download(
        tickers     = tickers,
        start       = '2025-01-01',
        end         = pd.Timestamp.today().strftime('%Y-%m-%d'),
        auto_adjust = True,
        progress    = False
    )
    return data['Close'].ffill().bfill()

# ═══════════════════════════════════════════════════════
# FEATURE ENGINEERING (mirrors Module 3)
# ═══════════════════════════════════════════════════════

def compute_rsi(series, period=14):
    delta    = series.diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs       = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))

def compute_bollinger(series, window=20):
    mid       = series.rolling(window).mean()
    std       = series.rolling(window).std()
    upper     = mid + 2 * std
    lower     = mid - 2 * std
    bandwidth = (upper - lower) / (mid + 1e-10)
    pct_b     = (series - lower) / (upper - lower + 1e-10)
    return bandwidth, pct_b

def build_features_2025(t1, t2, hedge_ratio, close_2025):
    p1 = close_2025[t1]
    p2 = close_2025[t2]

    common_idx = p1.index.intersection(p2.index)
    p1 = p1[common_idx].dropna()
    p2 = p2[common_idx].dropna()

    df = pd.DataFrame(index=common_idx)

    # Spread features
    df['spread']            = p1 - hedge_ratio * p2
    roll_mean_s             = df['spread'].rolling(20).mean()
    roll_std_s              = df['spread'].rolling(20).std()
    roll_mean_l             = df['spread'].rolling(60).mean()
    roll_std_l              = df['spread'].rolling(60).std()
    df['zscore_short']      = (df['spread'] - roll_mean_s) / (roll_std_s + 1e-10)
    df['zscore_long']       = (df['spread'] - roll_mean_l) / (roll_std_l + 1e-10)
    df['spread_momentum_5'] = df['spread'].diff(5)
    df['spread_momentum_10']= df['spread'].diff(10)
    df['spread_accel']      = df['spread_momentum_5'].diff(3)
    df['spread_vol_20']     = df['spread'].rolling(20).std()
    df['spread_vol_60']     = df['spread'].rolling(60).std()
    df['spread_deviation']  = df['spread'] - roll_mean_l
    df['spread_rank']       = df['spread'].rolling(60).rank(pct=True)

    # Technical features
    df[f'{t1}_return_1d']    = p1.pct_change(1)
    df[f'{t2}_return_1d']    = p2.pct_change(1)
    df[f'{t1}_return_5d']    = p1.pct_change(5)
    df[f'{t2}_return_5d']    = p2.pct_change(5)
    df['return_spread_1d']   = df[f'{t1}_return_1d'] - df[f'{t2}_return_1d']
    df['return_spread_5d']   = df[f'{t1}_return_5d'] - df[f'{t2}_return_5d']
    df[f'{t1}_rsi']          = compute_rsi(p1)
    df[f'{t2}_rsi']          = compute_rsi(p2)
    df['rsi_spread']         = df[f'{t1}_rsi'] - df[f'{t2}_rsi']
    df[f'{t1}_bb_bandwidth'], df[f'{t1}_bb_pctb'] = compute_bollinger(p1)
    df[f'{t2}_bb_bandwidth'], df[f'{t2}_bb_pctb'] = compute_bollinger(p2)
    df[f'{t1}_vol20']        = p1.pct_change().rolling(20).std() * np.sqrt(252)
    df[f'{t2}_vol20']        = p2.pct_change().rolling(20).std() * np.sqrt(252)
    df['vol_ratio']          = df[f'{t1}_vol20'] / (df[f'{t2}_vol20'] + 1e-10)
    df['price_ratio']        = p1 / p2
    df['price_ratio_zscore'] = (
        (df['price_ratio'] - df['price_ratio'].rolling(60).mean()) /
        (df['price_ratio'].rolling(60).std() + 1e-10)
    )

    return df.dropna()

def generate_lstm_signals(feat_df, lstm_model, feature_cols, seq_len=60):
    available_cols = [c for c in feature_cols if c in feat_df.columns]
    X_raw = feat_df[available_cols].values

    if len(X_raw) < seq_len + 1:
        return None, None

    scaler   = RobustScaler()
    X_scaled = scaler.fit_transform(X_raw)

    sequences = []
    for i in range(seq_len, len(X_scaled)):
        sequences.append(X_scaled[i - seq_len:i])

    X_tensor = torch.FloatTensor(np.array(sequences))

    with torch.no_grad():
        logits = lstm_model(X_tensor)
        probs  = torch.softmax(logits, dim=1).numpy()
        preds  = logits.argmax(dim=1).numpy()

    return probs, preds

def run_dqn_2025(feat_df, lstm_probs, dqn_model, initial_capital=100000,
                  transaction_cost=0.001):
    position      = 0
    capital       = initial_capital
    entry_spread  = 0
    steps_in_trade= 0
    equity_curve  = [capital]
    trade_log     = []
    actions_taken = []

    for i, probs in enumerate(lstm_probs):
        idx    = i + 60
        if idx >= len(feat_df):
            break

        spread = feat_df['spread'].iloc[idx]
        zscore = feat_df['zscore_short'].iloc[idx]
        zscore_clipped   = np.clip(zscore, -3, 3) / 3.0
        steps_norm       = min(steps_in_trade / 20.0, 1.0)

        if position != 0:
            unrealized  = (spread - entry_spread) * position
            unreal_norm = np.clip(unrealized / 10.0, -1, 1)
        else:
            unreal_norm = 0.0

        state = np.array([
            probs[0], probs[1], probs[2],
            zscore_clipped, position,
            steps_norm, unreal_norm
        ], dtype=np.float32)

        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_vals = dqn_model(state_t)
        action = q_vals.argmax().item()
        actions_taken.append(action)

        prev_capital = capital

        if action == 0:  # SHORT
            if position == 0:
                position      = -1
                entry_spread  = spread
                steps_in_trade= 0
                capital      -= transaction_cost * capital
            elif position == 1:
                pnl     = (spread - entry_spread) * position * 1000
                capital += pnl - transaction_cost * capital
                trade_log.append({
                    'day': idx, 'action': 'CLOSE LONG',
                    'spread': spread, 'zscore': zscore,
                    'pnl': pnl, 'capital': capital
                })
                position     = -1
                entry_spread = spread
                steps_in_trade = 0
                capital -= transaction_cost * capital

        elif action == 2:  # LONG
            if position == 0:
                position      = 1
                entry_spread  = spread
                steps_in_trade= 0
                capital      -= transaction_cost * capital
            elif position == -1:
                pnl     = (spread - entry_spread) * position * 1000
                capital += pnl - transaction_cost * capital
                trade_log.append({
                    'day': idx, 'action': 'CLOSE SHORT',
                    'spread': spread, 'zscore': zscore,
                    'pnl': pnl, 'capital': capital
                })
                position     = 1
                entry_spread = spread
                steps_in_trade = 0
                capital -= transaction_cost * capital

        elif action == 1:
            if position != 0:
                steps_in_trade += 1

        equity_curve.append(capital)

    # Close open position
    if position != 0 and len(feat_df) > 0:
        final_spread = feat_df['spread'].iloc[-1]
        pnl = (final_spread - entry_spread) * position * 1000
        capital += pnl
        trade_log.append({
            'day': len(feat_df), 'action': 'FINAL CLOSE',
            'spread': final_spread, 'zscore': 0,
            'pnl': pnl, 'capital': capital
        })
        equity_curve.append(capital)

    return np.array(equity_curve), pd.DataFrame(trade_log), np.array(actions_taken)

# ═══════════════════════════════════════════════════════
# PLOTLY CHART HELPERS
# ═══════════════════════════════════════════════════════

COLORS = {
    'bg':        '#0d1117',
    'card':      '#161b22',
    'border':    '#30363d',
    'text':      '#e6edf3',
    'muted':     '#8b949e',
    'green':     '#3fb950',
    'red':       '#f85149',
    'blue':      '#58a6ff',
    'orange':    '#f0883e',
    'purple':    '#bc8cff',
}

CHART_LAYOUT = dict(
    paper_bgcolor = COLORS['bg'],
    plot_bgcolor  = COLORS['card'],
    font          = dict(color=COLORS['text'], family='Inter, sans-serif'),
    xaxis         = dict(gridcolor=COLORS['border'], showgrid=True,
                         zeroline=False, color=COLORS['muted']),
    yaxis         = dict(gridcolor=COLORS['border'], showgrid=True,
                         zeroline=False, color=COLORS['muted']),
    margin        = dict(l=50, r=30, t=50, b=50),
    legend        = dict(bgcolor=COLORS['card'], bordercolor=COLORS['border'],
                         borderwidth=1),
)

def equity_chart(equity_curve, title, initial=100000):
    eq  = np.array(equity_curve)
    ret = (eq[-1] - initial) / initial * 100
    color = COLORS['green'] if ret >= 0 else COLORS['red']

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=eq, mode='lines',
        line=dict(color=color, width=2),
        fill='tozeroy',
        fillcolor=color.replace(')', ', 0.1)').replace('rgb', 'rgba') if 'rgb' in color else color + '20',
        name='Equity'
    ))
    fig.add_hline(y=initial, line_dash='dash',
                  line_color=COLORS['muted'], opacity=0.6)
    fig.update_layout(**CHART_LAYOUT, title=dict(text=title, font=dict(size=14)))
    return fig

def zscore_chart(feat_df, actions=None, title='Z-Score'):
    fig = go.Figure()

    zscore = feat_df['zscore_short']

    fig.add_trace(go.Scatter(
        x=feat_df.index, y=zscore,
        mode='lines', line=dict(color=COLORS['purple'], width=1.5),
        name='Z-Score'
    ))

    # Bands
    for y, color, label in [
        (2,   COLORS['red'],   'Upper Band (+2σ)'),
        (-2,  COLORS['green'], 'Lower Band (-2σ)'),
        (0,   COLORS['muted'], 'Mean'),
        (0.5, COLORS['red'],   None),
        (-0.5,COLORS['green'], None),
    ]:
        fig.add_hline(y=y, line_dash='dash' if y != 0 else 'dot',
                      line_color=color, opacity=0.6,
                      annotation_text=label if label else '',
                      annotation_font_color=color)

    # Plot DQN signals if available
    if actions is not None and len(actions) > 0:
        idx_offset = 60
        short_idx  = [i for i, a in enumerate(actions) if a == 0]
        long_idx   = [i for i, a in enumerate(actions) if a == 2]

        if short_idx:
            short_dates = feat_df.index[
                [min(i + idx_offset, len(feat_df)-1) for i in short_idx]
            ]
            short_z = zscore.iloc[
                [min(i + idx_offset, len(feat_df)-1) for i in short_idx]
            ]
            fig.add_trace(go.Scatter(
                x=short_dates, y=short_z,
                mode='markers',
                marker=dict(color=COLORS['red'], size=8, symbol='triangle-down'),
                name='SHORT Signal'
            ))

        if long_idx:
            long_dates = feat_df.index[
                [min(i + idx_offset, len(feat_df)-1) for i in long_idx]
            ]
            long_z = zscore.iloc[
                [min(i + idx_offset, len(feat_df)-1) for i in long_idx]
            ]
            fig.add_trace(go.Scatter(
                x=long_dates, y=long_z,
                mode='markers',
                marker=dict(color=COLORS['green'], size=8, symbol='triangle-up'),
                name='LONG Signal'
            ))

    fig.update_layout(**CHART_LAYOUT, title=dict(text=title, font=dict(size=14)))
    return fig

def price_chart(close_2025, t1, t2, title):
    p1_norm = (close_2025[t1] / close_2025[t1].iloc[0]) * 100
    p2_norm = (close_2025[t2] / close_2025[t2].iloc[0]) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=p1_norm.index, y=p1_norm,
        mode='lines', line=dict(color=COLORS['blue'], width=2),
        name=t1
    ))
    fig.add_trace(go.Scatter(
        x=p2_norm.index, y=p2_norm,
        mode='lines', line=dict(color=COLORS['orange'], width=2),
        name=t2
    ))
    fig.update_layout(**CHART_LAYOUT, title=dict(text=title, font=dict(size=14)))
    return fig

def drawdown_chart(equity_curve, title='Drawdown'):
    eq          = np.array(equity_curve)
    rolling_max = np.maximum.accumulate(eq)
    drawdown    = (eq - rolling_max) / rolling_max * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=drawdown, mode='lines',
        line=dict(color=COLORS['red'], width=1),
        fill='tozeroy',
        fillcolor=COLORS['red'] + '30',
        name='Drawdown'
    ))
    fig.update_layout(**CHART_LAYOUT, title=dict(text=title, font=dict(size=14)))
    return fig

# ═══════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════

def main():
    # Load everything
    lstm_model, dqn_model, n_features = load_models()
    final_pairs, backtest_summary, trade_log_hist, feature_cols = load_static_data()

    # ── Sidebar ───────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 20px 0;'>
            <h1 style='color:#58a6ff; font-size:2rem; margin:0;'>⚡ DeepArb</h1>
            <p style='color:#8b949e; font-size:0.85rem; margin:5px 0;'>
                LSTM-DQN Statistical Arbitrage
            </p>
        </div>
        <hr style='border-color:#30363d;'>
        """, unsafe_allow_html=True)

        page = st.radio("", [
            "📊 Overview",
            "📈 Historical Backtest",
            "🧠 Model Architecture"
        ], label_visibility='collapsed')

        st.markdown("<hr style='border-color:#30363d;'>", unsafe_allow_html=True)

        st.markdown("### ⚙️ Settings")
        initial_capital = st.number_input(
            "Initial Capital ($)", min_value=10000,
            max_value=10000000, value=100000, step=10000
        )
        transaction_cost = st.slider(
            "Transaction Cost (%)", 0.0, 0.5, 0.1, 0.05
        ) / 100

        st.markdown("<hr style='border-color:#30363d;'>", unsafe_allow_html=True)
        st.markdown("""
        <div style='color:#8b949e; font-size:0.75rem; text-align:center;'>
            <p>Built with PyTorch + Streamlit</p>
            <p>Data: Yahoo Finance</p>
            <p style='color:#58a6ff;'>github.com/shuja782</p>
        </div>
        """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════
    # PAGE 1: OVERVIEW
    # ═══════════════════════════════════════════════════
    if page == "📊 Overview":
        st.markdown("""
        <div style='padding: 30px 0 10px 0;'>
            <h1 style='font-size:2.5rem; margin:0;'>
                ⚡ DeepArb
            </h1>
            <p style='color:#8b949e; font-size:1.1rem; margin:5px 0 0 0;'>
                A Hybrid LSTM-DQN Framework for Statistical Arbitrage
            </p>
        </div>
        <hr style='border-color:#30363d;'>
        """, unsafe_allow_html=True)

        # Top metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Portfolio Return", "+23.06%", "+2.45% vs SPY")
        with col2:
            st.metric("Sharpe Ratio", "3.489", "↑ vs 1.5 target")
        with col3:
            st.metric("Max Drawdown", "-2.54%", "Low risk")
        with col4:
            st.metric("Win Rate", "67.4%", "Avg across pairs")
        with col5:
            st.metric("Trading Pairs", "6", "3 sectors")

        st.markdown("<br>", unsafe_allow_html=True)

        # Architecture overview
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("""
    <div style='background-color:#161b22; border:1px solid #30363d;
                border-radius:10px; padding:20px; margin:10px 0;'>
        <h3 style='color:#58a6ff; margin-top:0;'>🏗️ System Architecture</h3>
        <div style='margin: 15px 0;'>
            <div style='margin-bottom:15px;'>
                <span style='background-color:#1a2d4d; color:#58a6ff;
                             border:1px solid #58a6ff; padding:3px 10px;
                             border-radius:20px; font-size:0.75rem;
                             font-weight:600;'>Stage 1</span>
                <strong style='margin-left:8px;'>Pair Selection</strong>
                <p style='color:#8b949e; margin:5px 0 0 20px; font-size:0.9rem;'>
                    Correlation filter → Engle-Granger cointegration →
                    ADF stationarity test across 90 S&P 500 stocks + ETFs
                </p>
            </div>
            <div style='margin-bottom:15px;'>
                <span style='background-color:#1a2d4d; color:#58a6ff;
                             border:1px solid #58a6ff; padding:3px 10px;
                             border-radius:20px; font-size:0.75rem;
                             font-weight:600;'>Stage 2</span>
                <strong style='margin-left:8px;'>Feature Engineering</strong>
                <p style='color:#8b949e; margin:5px 0 0 20px; font-size:0.9rem;'>
                    28 features per timestep: spread z-score, momentum,
                    RSI spread, Bollinger Bands, volatility regime
                </p>
            </div>
            <div style='margin-bottom:15px;'>
                <span style='background-color:#1a2d4d; color:#58a6ff;
                             border:1px solid #58a6ff; padding:3px 10px;
                             border-radius:20px; font-size:0.75rem;
                             font-weight:600;'>Stage 3</span>
                <strong style='margin-left:8px;'>LSTM Signal Generator</strong>
                <p style='color:#8b949e; margin:5px 0 0 20px; font-size:0.9rem;'>
                    2-layer LSTM (128→64 hidden) trained on 60-day
                    sliding windows. Predicts: SHORT / HOLD / LONG
                </p>
            </div>
            <div style='margin-bottom:5px;'>
                <span style='background-color:#1a2d4d; color:#58a6ff;
                             border:1px solid #58a6ff; padding:3px 10px;
                             border-radius:20px; font-size:0.75rem;
                             font-weight:600;'>Stage 4</span>
                <strong style='margin-left:8px;'>DQN Execution Agent</strong>
                <p style='color:#8b949e; margin:5px 0 0 20px; font-size:0.9rem;'>
                    Deep Q-Network with experience replay and
                    epsilon-greedy exploration. Acts on LSTM signals
                    to maximize risk-adjusted returns
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='info-box'>
                <h3 style='color:#3fb950; margin-top:0;'>📊 Trading Pairs</h3>
            """, unsafe_allow_html=True)

            for _, row in final_pairs.iterrows():
                st.markdown(f"""
                <div style='display:flex; justify-content:space-between;
                            align-items:center; padding:10px;
                            border-bottom:1px solid #30363d;'>
                    <div>
                        <span class='badge badge-blue'>{row['sector']}</span>
                        <strong style='margin-left:8px;'>
                            {row['ticker1']} / {row['ticker2']}
                        </strong>
                    </div>
                    <div style='color:#8b949e; font-size:0.85rem;'>
                        HR: {row['hedge_ratio']:.3f} |
                        Coint p: {row['coint_pvalue']:.3f}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)


    
    # ═══════════════════════════════════════════════════
    # PAGE 2: HISTORICAL BACKTEST
    # ═══════════════════════════════════════════════════
    elif page == "📈 Historical Backtest":
        st.markdown("""
        <h1 style='font-size:2rem;'>📈 Historical Backtest Results</h1>
        <p style='color:#8b949e;'>
            Test set performance (2024) — held out during all training.
        </p>
        <hr style='border-color:#30363d;'>
        """, unsafe_allow_html=True)

        # Portfolio metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Portfolio Return", "+23.06%", "+2.45% vs SPY")
        with col2:
            st.metric("Portfolio Sharpe", "3.489")
        with col3:
            st.metric("Max Drawdown", "-2.54%")
        with col4:
            st.metric("vs SPY", "+2.45%", "Outperformed")

        st.markdown("<br>", unsafe_allow_html=True)

        # Per pair metrics charts
        st.markdown("### 📊 Per-Pair Performance")

        pairs      = backtest_summary['Pair'].tolist()
        returns    = [float(r.replace('%','').replace('+',''))
                      for r in backtest_summary['Return%']]
        sharpes    = [float(s) for s in backtest_summary['Sharpe']]
        win_rates  = [float(w.replace('%',''))
                      for w in backtest_summary['WinRate%']]

        col1, col2 = st.columns(2)

        with col1:
            ret_colors = [COLORS['green'] if r > 0 else COLORS['red']
                          for r in returns]
            fig = go.Figure(go.Bar(
                x=pairs, y=returns,
                marker_color=ret_colors,
                text=[f"{r:+.1f}%" for r in returns],
                textposition='auto'
            ))
            fig.add_hline(y=0, line_color=COLORS['muted'])
            fig.update_layout(**CHART_LAYOUT, title='Total Return by Pair (%)')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure(go.Bar(
                x=pairs, y=sharpes,
                marker_color=COLORS['blue'],
                text=[f"{s:.2f}" for s in sharpes],
                textposition='auto'
            ))
            fig.add_hline(y=1.0, line_dash='dash',
                          line_color=COLORS['orange'],
                          annotation_text='Sharpe = 1.0')
            fig.update_layout(**CHART_LAYOUT, title='Sharpe Ratio by Pair')
            st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)

        with col1:
            fig = go.Figure(go.Bar(
                x=pairs, y=win_rates,
                marker_color=COLORS['green'],
                text=[f"{w:.1f}%" for w in win_rates],
                textposition='auto'
            ))
            fig.add_hline(y=50, line_dash='dash',
                          line_color=COLORS['red'],
                          annotation_text='50% baseline')
            fig.update_layout(**CHART_LAYOUT, title='Win Rate by Pair (%)')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Scatter: Return vs Sharpe
            fig = go.Figure(go.Scatter(
                x=sharpes, y=returns,
                mode='markers+text',
                text=pairs,
                textposition='top center',
                marker=dict(
                    size=15,
                    color=returns,
                    colorscale='RdYlGn',
                    showscale=True
                )
            ))
            fig.add_hline(y=0, line_dash='dash', line_color=COLORS['muted'])
            fig.add_vline(x=1, line_dash='dash', line_color=COLORS['muted'])
            fig.update_layout(**CHART_LAYOUT,
                              title='Return vs Sharpe (ideal: top right)',
                              xaxis_title='Sharpe Ratio',
                              yaxis_title='Total Return (%)')
            st.plotly_chart(fig, use_container_width=True)

        # Full summary table
        st.markdown("### 📋 Full Results Table")
        st.dataframe(backtest_summary, use_container_width=True, hide_index=True)

        # Trade log
        st.markdown("### 🗒️ Historical Trade Log")
        st.dataframe(
            trade_log_hist.head(100),
            use_container_width=True,
            hide_index=True
        )

    # ═══════════════════════════════════════════════════
    # PAGE 4: MODEL ARCHITECTURE
    # ═══════════════════════════════════════════════════
    elif page == "🧠 Model Architecture":
        st.markdown("""
        <h1 style='font-size:2rem;'>🧠 Model Architecture</h1>
        <p style='color:#8b949e;'>
            Technical details of the LSTM signal generator and DQN execution agent.
        </p>
        <hr style='border-color:#30363d;'>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class='info-box'>
                <h3 style='color:#58a6ff; margin-top:0;'>
                    🔁 LSTM Signal Generator
                </h3>
                <table style='width:100%; color:#e6edf3; border-collapse:collapse;'>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Input Shape</td>
                        <td style='padding:8px;'>(batch, 60, 28)</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>LSTM Layer 1</td>
                        <td style='padding:8px;'>28 → 128 hidden</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>LSTM Layer 2</td>
                        <td style='padding:8px;'>128 → 64 hidden</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Dropout</td>
                        <td style='padding:8px;'>0.4</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>BatchNorm</td>
                        <td style='padding:8px;'>64 features</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>FC Layers</td>
                        <td style='padding:8px;'>64 → 32 → 3</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Output</td>
                        <td style='padding:8px;'>SHORT / HOLD / LONG</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Parameters</td>
                        <td style='padding:8px;'>132,867</td>
                    </tr>
                    <tr>
                        <td style='padding:8px; color:#8b949e;'>Accuracy</td>
                        <td style='padding:8px; color:#3fb950;'>68% (3-class)</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='info-box'>
                <h3 style='color:#f0883e; margin-top:0;'>
                    🤖 DQN Execution Agent
                </h3>
                <table style='width:100%; color:#e6edf3; border-collapse:collapse;'>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>State Space</td>
                        <td style='padding:8px;'>7 dimensions</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>State Features</td>
                        <td style='padding:8px;'>LSTM probs, z-score,
                        position, steps, unrealized PnL</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Action Space</td>
                        <td style='padding:8px;'>3 (SHORT / HOLD / LONG)</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Network</td>
                        <td style='padding:8px;'>7 → 128 → 128 → 64 → 3</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Algorithm</td>
                        <td style='padding:8px;'>DQN + Experience Replay</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Replay Buffer</td>
                        <td style='padding:8px;'>10,000 transitions</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Exploration</td>
                        <td style='padding:8px;'>ε-greedy (1.0 → 0.05)</td>
                    </tr>
                    <tr style='border-bottom:1px solid #30363d;'>
                        <td style='padding:8px; color:#8b949e;'>Discount γ</td>
                        <td style='padding:8px;'>0.95</td>
                    </tr>
                    <tr>
                        <td style='padding:8px; color:#8b949e;'>Training</td>
                        <td style='padding:8px; color:#3fb950;'>350 episodes</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        # Pipeline flow
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class='info-box'>
            <h3 style='color:#e6edf3; margin-top:0;'>🔄 Inference Pipeline</h3>
            <div style='display:flex; align-items:center;
                        justify-content:center; flex-wrap:wrap; gap:10px;
                        padding:20px 0;'>
                <div style='background:#1a2d4d; border:1px solid #58a6ff;
                            border-radius:8px; padding:12px 20px; text-align:center;'>
                    <div style='color:#58a6ff; font-size:1.5rem;'>📥</div>
                    <div style='color:#e6edf3; font-size:0.85rem;'>Live Prices</div>
                    <div style='color:#8b949e; font-size:0.75rem;'>yfinance API</div>
                </div>
                <div style='color:#8b949e; font-size:1.5rem;'>→</div>
                <div style='background:#1a3d1a; border:1px solid #3fb950;
                            border-radius:8px; padding:12px 20px; text-align:center;'>
                    <div style='color:#3fb950; font-size:1.5rem;'>⚙️</div>
                    <div style='color:#e6edf3; font-size:0.85rem;'>28 Features</div>
                    <div style='color:#8b949e; font-size:0.75rem;'>Spread + Technical</div>
                </div>
                <div style='color:#8b949e; font-size:1.5rem;'>→</div>
                <div style='background:#2d1a3d; border:1px solid #bc8cff;
                            border-radius:8px; padding:12px 20px; text-align:center;'>
                    <div style='color:#bc8cff; font-size:1.5rem;'>🔁</div>
                    <div style='color:#e6edf3; font-size:0.85rem;'>LSTM</div>
                    <div style='color:#8b949e; font-size:0.75rem;'>Signal Probs</div>
                </div>
                <div style='color:#8b949e; font-size:1.5rem;'>→</div>
                <div style='background:#3d2a1a; border:1px solid #f0883e;
                            border-radius:8px; padding:12px 20px; text-align:center;'>
                    <div style='color:#f0883e; font-size:1.5rem;'>🤖</div>
                    <div style='color:#e6edf3; font-size:0.85rem;'>DQN Agent</div>
                    <div style='color:#8b949e; font-size:0.75rem;'>Trade Decision</div>
                </div>
                <div style='color:#8b949e; font-size:1.5rem;'>→</div>
                <div style='background:#3d1a1a; border:1px solid #f85149;
                            border-radius:8px; padding:12px 20px; text-align:center;'>
                    <div style='color:#f85149; font-size:1.5rem;'>📊</div>
                    <div style='color:#e6edf3; font-size:0.85rem;'>Execution</div>
                    <div style='color:#8b949e; font-size:0.75rem;'>PnL Tracking</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Training details
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class='info-box'>
                <h4 style='color:#58a6ff; margin-top:0;'>📚 Dataset</h4>
                <p style='color:#8b949e; font-size:0.9rem;'>
                    • 90 tickers (S&P 500 + ETFs)<br>
                    • 5 years: 2019–2024<br>
                    • 1,509 trading days<br>
                    • 6 cointegrated pairs<br>
                    • 8,340 training sequences<br>
                    • 70/15/15 train/val/test split
                </p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='info-box'>
                <h4 style='color:#3fb950; margin-top:0;'>🎯 Pair Selection</h4>
                <p style='color:#8b949e; font-size:0.9rem;'>
                    • Stage 1: Correlation ≥ 0.60<br>
                    • Stage 2: Engle-Granger test<br>
                    • Stage 3: ADF stationarity<br>
                    • Top-10 ranked by p-value<br>
                    • 130 candidates → 6 final pairs<br>
                    • Within-sector grouping
                </p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class='info-box'>
                <h4 style='color:#f0883e; margin-top:0;'>⚡ Training</h4>
                <p style='color:#8b949e; font-size:0.9rem;'>
                    • LSTM: 22 epochs (early stop)<br>
                    • DQN: 350 episodes<br>
                    • ε decay: 1.0 → 0.05<br>
                    • Replay buffer: 10,000<br>
                    • Optimizer: Adam<br>
                    • Loss: Huber (SmoothL1)
                </p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()