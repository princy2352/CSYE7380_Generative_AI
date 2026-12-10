"""📈 Backtest (Part II): the Long / Short picks against a benchmark, or an SMA crossover on one stock."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import ui
from state import load_prices

PAGE = 'views/backtests.py'
SC = ui.SIGNAL_COLORS

model = ui.model_page('Backtest', 'Backtest',
                      "Test the Long/Short picks as equal-weight portfolios against a benchmark, or "
                "a moving-average crossover on one stock.",
                      page=PAGE)
data, clus, res = model.data, model.clus, model.res


def _fmt_metrics(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for c in out.columns:
        fmt = '{:.2f}' if c == 'Sharpe' else '{:.1%}'
        out[c] = out[c].map(lambda v, f=fmt: f.format(v) if pd.notna(v) else None)   # None -> '—'
    return out


def _pct(v) -> str:
    return f'{v:+.1%}' if v == v else '–'


def backtest():
    with ui.card('bt_inputs', 'Backtest inputs'):
        mode = st.segmented_control('Strategy', ['Lynch model portfolio', 'Moving-average crossover'],
                                    default='Lynch model portfolio', key='bt_mode', required=True)
        c1, c2, c3 = st.columns(3)
        period = c1.selectbox('History', ['1y', '2y', '3y', '5y', '10y'], index=2, key='bt_period')
        rf = c2.number_input('Risk-free rate (annual, for Sharpe)', 0.0, 0.10, 0.04, 0.005,
                             format='%.3f', key='bt_rf')
        benchmark = c3.selectbox('Benchmark', ['DIA', 'SPY', 'QQQ', 'none'], key='bt_bench',
                                 help='DIA tracks the Dow Jones Industrial Average, SPY the S&P 500.')
        if mode == 'Lynch model portfolio':
            c4, c5 = st.columns(2)
            long_sel = c4.multiselect('Long portfolio', list(data.index), default=clus['long'])
            short_sel = c5.multiselect('Short portfolio', list(data.index), default=clus['short'])
            reb = st.select_slider('Rebalance to equal weight', ['D', 'M', 'Q', 'none'], value='M',
                                   format_func={'D': 'Daily', 'M': 'Monthly', 'Q': 'Quarterly',
                                                'none': 'Never (buy & hold)'}.get)
        else:
            c4, c5, c6, c7 = st.columns(4)
            pool = list(data.index)
            stock = c4.selectbox('Stock', pool, index=pool.index('NVDA') if 'NVDA' in pool else 0)
            fast = c5.number_input('Fast SMA (days)', 5, 150, 50, 5)
            slow = c6.number_input('Slow SMA (days)', 20, 300, 200, 10)
            cost = c7.number_input('Cost per trade (bps)', 0.0, 50.0, 5.0, 1.0)

    if mode == 'Lynch model portfolio':
        _lynch_backtest(long_sel, short_sel, reb, period, rf, benchmark)
    else:
        _sma_backtest(stock, int(fast), int(slow), cost, period, rf, benchmark)


def _lynch_backtest(long_sel, short_sel, reb, period, rf, benchmark):
    st.warning("**Look-ahead bias:** the default Long/Short lists come from *today's* "
               "fundamentals. Strong recent results improve today's ratios, so applying the "
               "picks to past prices flatters them. Read this as an illustration of how the "
               "picks have behaved, not as proof the screen works.", icon=':material/warning:')
    if not long_sel:
        st.info('Choose at least one stock for the Long portfolio.')
        return
    need = sorted(set(long_sel) | set(short_sel) | set(data.index)
                  | ({benchmark} if benchmark != 'none' else set()))
    try:
        with st.spinner('Downloading price history…'):
            px_all = load_prices(tuple(need), period)
    except Exception as e:
        st.error(f'Could not download prices: {e}')
        return
    series = {'Long picks': bt.equal_weight(px_all[[t for t in long_sel if t in px_all]], reb)}
    if short_sel:
        series['Short picks'] = bt.equal_weight(px_all[[t for t in short_sel if t in px_all]], reb)
        series['Long − Short'] = (series['Long picks'] - series['Short picks']).dropna()
    series['All selected (equal weight)'] = bt.equal_weight(px_all[[t for t in data.index if t in px_all]], reb)
    if benchmark != 'none' and benchmark in px_all:
        series[f'{benchmark} (benchmark)'] = px_all[benchmark].pct_change().dropna()
    rets = pd.DataFrame(series).dropna()
    curve = (1 + rets).cumprod() * 10_000
    mt = pd.DataFrame({n: bt.metrics(rets[n], rf) for n in rets.columns}).T

    lp = mt.loc['Long picks']
    bench_name = f'{benchmark} (benchmark)'
    excess = lp['Total return'] - mt.loc[bench_name, 'Total return'] if bench_name in mt.index else np.nan
    ui.stat_tiles([
        ('Long: total return', _pct(lp['Total return']), ui.tone(lp['Total return'])),
        ('Long: CAGR', _pct(lp['CAGR']), ui.tone(lp['CAGR'])),
        ('Long: Sharpe', f"{lp['Sharpe']:.2f}", ui.tone(lp['Sharpe'])),
        ('Long: max drawdown', f"{lp['Max drawdown']:.1%}", 'bad'),
        ('vs benchmark', _pct(excess) if excess == excess else '–', ui.tone(excess)),
    ])
    colors = {'Long picks': SC['Long'], 'Short picks': SC['Short'], 'Long − Short': '#6C5CE7',
              'All selected (equal weight)': '#9AA0A6'}
    with ui.card('equity', 'Growth of $10,000'):
        fig = go.Figure()
        for name in curve.columns:
            fig.add_trace(go.Scatter(x=curve.index, y=curve[name], name=name, mode='lines',
                                     line=dict(color=colors.get(name, '#3B82C4'),
                                               width=2.6 if name == 'Long picks' else 1.6,
                                               dash='dot' if 'benchmark' in name else None)))
        fig.update_layout(height=420, yaxis_title='Value of $10,000', hovermode='x unified',
                          legend=dict(orientation='h', y=1.1, x=0))
        ui.chart(fig, key='bt_curve')
    c1, c2 = st.columns([3, 2])
    with c1, ui.card('drawdown', 'Drawdown'):
        dd = rets.apply(bt.drawdown)
        fig_dd = go.Figure([go.Scatter(x=dd.index, y=dd[n] * 100, name=n, mode='lines',
                                       line=dict(color=colors.get(n, '#3B82C4'), width=1.3),
                                       fill='tozeroy' if n == 'Long picks' else None,
                                       fillcolor='rgba(47,158,86,.08)')
                            for n in dd.columns if n != 'Long − Short'])
        fig_dd.update_layout(height=280, yaxis_title='Drawdown (%)', hovermode='x unified',
                             showlegend=False)
        ui.chart(fig_dd, key='bt_dd')
    with c2, ui.card('perf', 'Performance'):
        st.dataframe(_fmt_metrics(mt[['Total return', 'CAGR', 'Volatility', 'Sharpe', 'Max drawdown']]),
                     width='stretch', placeholder='—')
        st.caption(f"{rets.index[0]:%Y-%m-%d} to {rets.index[-1]:%Y-%m-%d}, {len(rets)} trading days. "
                   'Adjusted closes (dividends reinvested), no trading costs.')
    with st.expander('Individual stock returns over the period'):
        tr = px_all.ffill().iloc[-1] / px_all.bfill().iloc[0] - 1
        tr = tr[[t for t in data.index if t in tr]].sort_values(ascending=False)
        fig_s = px.bar(x=tr.index, y=tr.values * 100, color=res.loc[tr.index, 'signal'],
                       color_discrete_map=SC,
                       labels={'x': '', 'y': f'Total return over {period} (%)', 'color': ''})
        fig_s.update_layout(height=320)
        ui.chart(fig_s, key='bt_stocks')


def _sma_backtest(stock, fast, slow, cost, period, rf, benchmark):
    if fast >= slow:
        st.error('The fast SMA must be shorter than the slow SMA.')
        return
    if period == '1y' and slow >= 200:
        st.info('With 1 year of history a 200-day SMA leaves few trading days; try 3y+.')
    try:
        with st.spinner('Downloading price history…'):
            need = {stock} | ({benchmark} if benchmark != 'none' else set())
            px_s = load_prices(tuple(sorted(need)), period)
    except Exception as e:
        st.error(f'Could not download prices: {e}')
        return
    df = bt.sma_crossover(px_s[stock], fast, slow, cost)
    if len(df) < 20:
        st.error('Not enough history for these moving averages; choose a longer period.')
        return
    rets = pd.DataFrame({f'SMA {fast}/{slow} strategy': df['strategy'], f'Buy & hold {stock}': df['ret']})
    if benchmark != 'none' and benchmark in px_s:
        rets[f'{benchmark} (benchmark)'] = px_s[benchmark].pct_change().reindex(df.index)
    rets = rets.dropna()
    mt = pd.DataFrame({n: bt.metrics(rets[n], rf) for n in rets.columns}).T
    mt['Time in market'] = [df['position'].mean()] + [1.0] * (len(mt) - 1)
    s, b = mt.iloc[0], mt.iloc[1]
    buys, sells = df[df['trade'] > 0], df[df['trade'] < 0]
    ui.stat_tiles([
        ('Strategy return', _pct(s['Total return']), ui.tone(s['Total return'])),
        ('Buy & hold return', _pct(b['Total return']), ui.tone(b['Total return'])),
        ('Strategy Sharpe', f"{s['Sharpe']:.2f}", ui.tone(s['Sharpe'] - b['Sharpe'])),
        ('Max drawdown', f"{s['Max drawdown']:.1%}", 'bad'),
        ('Trades', f'{len(buys)} buys · {len(sells)} sells'),
    ])
    with ui.card('sma_price', f'{stock} with SMA {fast} / {slow}'):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df['price'], name=stock, line=dict(color='#0B0B0D', width=1.4)))
        fig.add_trace(go.Scatter(x=df.index, y=df['fast'], name=f'SMA {fast}', line=dict(color=ui.ACCENT, width=1.4)))
        fig.add_trace(go.Scatter(x=df.index, y=df['slow'], name=f'SMA {slow}', line=dict(color='#6C5CE7', width=1.4)))
        fig.add_trace(go.Scatter(x=buys.index, y=buys['price'], mode='markers', name='Buy',
                                 marker=dict(symbol='triangle-up', size=12, color=SC['Long'])))
        fig.add_trace(go.Scatter(x=sells.index, y=sells['price'], mode='markers', name='Sell',
                                 marker=dict(symbol='triangle-down', size=12, color=SC['Short'])))
        fig.update_layout(height=420, yaxis_title='Adjusted price ($)', hovermode='x unified',
                          legend=dict(orientation='h', y=1.1, x=0))
        ui.chart(fig, key='sma_price_fig')
    c1, c2 = st.columns([3, 2])
    with c1, ui.card('sma_curve', 'Growth of $10,000'):
        curve = (1 + rets).cumprod() * 10_000
        fig2 = px.line(curve, labels={'value': 'Value of $10,000', 'index': '', 'variable': ''})
        fig2.update_layout(height=300, hovermode='x unified', legend=dict(orientation='h', y=1.15, x=0))
        ui.chart(fig2, key='sma_curve_fig')
    with c2, ui.card('sma_perf', 'Performance'):
        st.dataframe(_fmt_metrics(mt[['Total return', 'CAGR', 'Sharpe', 'Max drawdown', 'Time in market']]),
                     width='stretch', placeholder='—')
        st.caption(f'{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}. The signal is computed on '
                   'the close and traded the next day (no look-ahead). Lynch himself ignored '
                   'charts; this is here as a contrast to the fundamental screen.')


backtest()
ui.next_up(PAGE)
