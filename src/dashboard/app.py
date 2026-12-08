import sys
from pathlib import Path

# Streamlit may not put the repo root on sys.path (script lives under src/dashboard/).
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import pandas as pd
import json
import os
import time
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf

from src.dashboard.run_controls import RUN_STARTED_AT_KEY, render_run_controls
from src.engine.run_process import is_running, read_pid
from src.logic.run_period import RUN_MODE_FIXED, RUN_MODE_RANDOM, RUN_MODE_UNSPECIFIED
from src.metadata import APP_VERSION

# Config
st.set_page_config(
    page_title=f"모멘텀 전략 대시보드 {APP_VERSION}",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOG_FILE = str(_ROOT / "logs" / "simulation_state.json")
PID_FILE = str(_ROOT / "logs" / "sim.pid")

_RUN_MODE_KO = {RUN_MODE_RANDOM: "랜덤 기간", RUN_MODE_FIXED: "지정 날짜", RUN_MODE_UNSPECIFIED: "미지정"}

def load_data():
    if not os.path.exists(LOG_FILE):
        return None
    try:
        with open(LOG_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        return None

@st.cache_data(ttl=3600)
def fetch_vix_data(start_date, end_date):
    try:
        end_date_dt = pd.to_datetime(end_date) + pd.Timedelta(days=1)
        vix = yf.download('^VIX', start=start_date, end=end_date_dt, progress=False, auto_adjust=False)
        if not vix.empty:
            if isinstance(vix.columns, pd.MultiIndex):
                vix.columns = ['_'.join(c).strip() for c in vix.columns.values]
            vix = vix.reset_index()
            
            date_col = [c for c in vix.columns if 'Date' in c][0]
            close_col = [c for c in vix.columns if 'Close' in c][0]
            
            vix = vix.rename(columns={date_col: 'date', close_col: 'vix'})
            vix['date'] = pd.to_datetime(vix['date'])
            return vix[['date', 'vix']]
    except Exception:
        pass
    return pd.DataFrame()

# --- Sidebar CONTROLS ---
with st.sidebar:
    st.header("🎮 제어판")
    render_run_controls(root=str(_ROOT), pid_file=PID_FILE)
    
    st.markdown("---")
    
    # 2. Refresh Rate Selection
    refresh_options = {
        "1초": 1,
        "3초": 3,
        "5초": 5,
        "10초": 10,
        "30초": 30,
        "1분": 60
    }
    refresh_label = st.selectbox("자동 갱신 주기", list(refresh_options.keys()), index=0)
    refresh_rate = refresh_options[refresh_label]
    
    st.caption(f"갱신 주기: {refresh_rate}초")

# --- MAIN CONTENT ---
st.subheader(f"🚀 모멘텀 전략 실시간 대시보드 {APP_VERSION}")

data = load_data()

# Stale guard: after a start click, ignore a state file older than the click.
_started_at = st.session_state.get(RUN_STARTED_AT_KEY)
if data and _started_at and os.path.getmtime(LOG_FILE) < _started_at:
    if is_running(read_pid(PID_FILE)):
        st.info("새 실행 대기 중... (이전 실행 결과는 표시하지 않습니다)")
        time.sleep(refresh_rate)
        st.rerun()
    st.warning(
        "새 실행이 상태 파일을 쓰기 전에 종료되었습니다. 터미널 로그를 확인하세요. "
        "아래는 이전 실행 결과입니다."
    )

if not data:
    st.warning("시뮬레이션 대기 중... (로그 파일 없음)")
    time.sleep(refresh_rate)
    st.rerun()

history = data.get("history", [])
metadata = data.get("metadata", {})

if not history:
    st.info("데이터 로딩 중...")
    time.sleep(refresh_rate)
    st.rerun()

# --- STATUS METRICS ---
current_state = history[-1]
current_date = current_state.get("date")
equity = current_state.get("equity", 0)
cash = current_state.get("cash", 0)
pos_count = current_state.get("positions", 0)

initial_equity = metadata.get("initial_capital", 300000000)
total_return = (equity - initial_equity) / initial_equity * 100

m1, m2, m3, m4 = st.columns(4)
m1.metric("날짜", current_date)
m2.metric("총 자산", f"₩{equity:,.0f}", f"{total_return:.2f}%")
m3.metric("현금", f"₩{cash:,.0f}")
m4.metric("보유 종목", f"{pos_count} 개")

_mode = metadata.get("run_mode")
_period = metadata.get("run_period") or {}
if _mode is None:
    st.caption("실행 모드: 기록 없음 (v1.18.0 이전 실행)")
else:
    _text = (
        f"실행 모드: **{_RUN_MODE_KO.get(_mode, _mode)}** · 적용 기간 "
        f"{_period.get('applied_start', metadata.get('start_date'))} ~ "
        f"{_period.get('applied_end', metadata.get('end_date'))}"
    )
    if _period.get("decision_days"):
        _text += f" (시작일 포함 {_period['decision_days']} 의사결정일)"
    if _period.get("snap_reason"):
        _text += f" · 요청 시작 {_period.get('requested_start')} ({_period['snap_reason']})"
    st.caption(_text)

# Strategy strip from run metadata (_fms_meta written by Backtester).
_ah = metadata.get("accum_high_krw")
_am = metadata.get("accum_mid_krw")
_mp = metadata.get("max_positions")
_hs = metadata.get("hard_stop_mode")
_ts = metadata.get("trailing_stop_mode")
_fl = metadata.get("force_liq_on_cap")
_fid = metadata.get("fms_formula_id")
if any(x is not None for x in (_ah, _am, _mp, _hs)):
    def _krw(x):
        return f"{int(float(x)):,}" if x is not None else "?"

    st.caption(
        f"전략 설정 ({APP_VERSION}): ACCUM {_krw(_ah)}/{_krw(_am)} KRW · "
        f"슬롯 {_mp} · hard_stop={_hs} · trail={_ts} · "
        f"force_liq_on_cap={_fl} · formula={_fid or 'alive_pullback_v5'}"
    )

# --- CHARTS ---
# End-of-run PNG/HTML copies are also written by the engine to
# logs/chart_snapshots/<simulation_id>/run_<N>/ (see src/engine/chart_export.py).
_sim = metadata.get("simulation_id", "")
_run = metadata.get("run_id", "")
if _sim:
    st.caption(
        f"턴 종료 차트 스냅샷: `logs/chart_snapshots/{_sim}/run_{_run}/` "
        "(growth / portfolio · .png 또는 .html)"
    )
c1, c2 = st.columns([1, 1])

df_hist = pd.DataFrame(history)
df_hist['date'] = pd.to_datetime(df_hist['date'])

# 3. Fixed X-Axis Range
start_date_str = metadata.get("start_date")
end_date_str = metadata.get("end_date")
x_range = None
if start_date_str and end_date_str:
    x_range = [start_date_str, end_date_str]

with c1:
    # Prepare Data for Return Curve
    # Calculate Strategy Return
    initial_equity = metadata.get("initial_capital", 300000000)
    df_hist['strategy_return'] = (df_hist['equity'] / initial_equity) - 1.0
    
    # Calculate Benchmark (VOO) Return if available
    has_benchmark = 'benchmark_price' in df_hist.columns and df_hist['benchmark_price'].notnull().any()
    if has_benchmark:
        # Normalize VOO to start at 0%
        first_valid_idx = df_hist['benchmark_price'].first_valid_index()
        if first_valid_idx is not None:
             base_price = df_hist.loc[first_valid_idx, 'benchmark_price']
             df_hist['voo_return'] = (df_hist['benchmark_price'] / base_price) - 1.0
        else:
             df_hist['voo_return'] = 0.0
    
    # Plotting
    fig_eq = go.Figure()
    
    # Strategy Line
    fig_eq.add_trace(go.Scatter(x=df_hist['date'], y=df_hist['strategy_return'], 
                                mode='lines', name='전략 (My Strategy)'))
    
    # VOO Line
    if has_benchmark:
        fig_eq.add_trace(go.Scatter(x=df_hist['date'], y=df_hist['voo_return'], 
                                    mode='lines', name='VOO (Benchmark)', line=dict(dash='dot')))

    # Layout
    title_text = '수익률 추이 (Log Scale)'
    fig_eq.update_layout(title=title_text, height=350, margin=dict(l=20, r=20, t=40, b=20),
                         yaxis_tickformat='.1%', hovermode="x unified")
    
    # Log Scale Toggle or Hardcode? User requested Log Scale.
    # Log scale for Percentage data (which can be negative) is tricky with Plotly 'log'.
    # Standard practice for Log Returns is plotting ln(Wealth). 
    # Or just plotting Equity Value in Log Scale.
    # User asked for "Return Curve" AND "Log Scale".
    # Log scale on percentages (0.1, -0.05) is impossible if negative.
    # Interpretation: Plot "Growth of $1" or Index Value (100 base) in Log Scale.
    # Let's use Base 100 Index.
    
    df_hist['strategy_index'] = (1 + df_hist['strategy_return']) * 100
    if has_benchmark:
        df_hist['voo_index'] = (1 + df_hist['voo_return']) * 100
        
    vix_df = fetch_vix_data(df_hist['date'].min(), df_hist['date'].max())
    if not vix_df.empty:
        df_hist = pd.merge(df_hist, vix_df, on='date', how='left')
        df_hist['vix'] = df_hist['vix'].ffill()

    fig_eq = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig_eq.add_trace(go.Scatter(x=df_hist['date'], y=df_hist['strategy_index'], mode='lines', name='전략 (Base 100)'), secondary_y=False)
    
    if has_benchmark:
        fig_eq.add_trace(go.Scatter(x=df_hist['date'], y=df_hist['voo_index'], mode='lines', name='VOO (Base 100)', line=dict(dash='dot')), secondary_y=False)

    if not vix_df.empty and 'vix' in df_hist.columns:
        fig_eq.add_trace(go.Scatter(x=df_hist['date'], y=df_hist['vix'], mode='lines', name='VIX 지수', line=dict(color='red', width=1, dash='dash')), secondary_y=True)

    fig_eq.update_layout(title='성장 곡선 (Log Scale) & VIX', height=350, margin=dict(l=20, r=20, t=40, b=20), hovermode="x unified")
    fig_eq.update_yaxes(title_text="Base 100 (Log)", type='log', secondary_y=False)
    fig_eq.update_yaxes(title_text="VIX 지수", secondary_y=True, showgrid=False)

    if x_range:
        fig_eq.update_xaxes(range=x_range)
    st.plotly_chart(fig_eq, use_container_width=True, key=f"chart_eq_{len(history)}")

with c2:
    holdings_records = []
    for day_rec in history:
        d = day_rec['date']
        
        # Add Cash
        holdings_records.append({
            'date': d,
            'ticker': '현금(Cash)',
            'value': day_rec.get('cash', 0)
        })
        
        # Add Stocks
        for h in day_rec.get('holdings', []):
            holdings_records.append({
                'date': d,
                'ticker': h['ticker'],
                'value': h['invested']  # in backtester.py 'invested' is actually shares * current_price (daily value)
            })
    
    if holdings_records:
        df_holdings = pd.DataFrame(holdings_records)
        df_holdings['date'] = pd.to_datetime(df_holdings['date'])
        
        fig_hold = px.area(df_holdings, x='date', y='value', color='ticker', title='포트폴리오 구성 (누적)',
                           line_group='ticker')
        fig_hold.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20), showlegend=False)
        if x_range:
             fig_hold.update_xaxes(range=x_range)
        st.plotly_chart(fig_hold, use_container_width=True, key=f"chart_hold_{len(history)}")
    else:
        st.info("데이터 없음")

# --- DAILY EVENTS ---
st.markdown("##### 📝 금일 이벤트")
events = current_state.get("events", {})

ec1, ec2, ec3, ec4 = st.columns(4)

with ec1:
    buys = events.get("new_buys", [])
    if buys:
        st.caption(f"🔵 **매수 ({len(buys)})**")
        for b in buys:
            st.text(f"{b['ticker']}: ₩{b['amount']:,.0f}")

with ec2:
    liq = events.get("new_liquidating", [])
    if liq:
        st.caption(f"🟡 **청산 ({len(liq)})**")
        for l in liq:
            st.text(f"{l}")

with ec3:
    stops = events.get("hard_stops", [])
    if stops:
        st.caption(f"🔴 **손절 ({len(stops)})**")
        for s in stops:
            st.error(f"{s}")

with ec4:
    trails = events.get("trailing_stops", [])
    if trails:
        st.caption(f"📉 **트레일링 ({len(trails)})**")
        for t in trails:
            st.warning(f"{t['ticker']}")

# Auto-refresh
time.sleep(refresh_rate)
st.rerun()
