"""📊 Analytics: fundamentals dashboard, K-Means Long/Short screen, backtests (Part II)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import ui
from lynch_core import TIE_MARGIN, notebook_fin_data_df
from state import PRESETS, get_model, load_prices, ss

SC = ui.SIGNAL_COLORS
VIEWS = ['Fundamentals', 'Long / Short', 'Backtest']
INTRO = {
    'Fundamentals': "Key ratios from Yahoo Finance's <code>financial_data</code> (the notebook's "
                    "<code>fin_data_df</code>), plus the Lynch metrics: PEG, dividend-adjusted PEG, FCF yield "
                    "and net cash.",
    'Long / Short': "K-Means clustering on value and quality, starting from the course notebook. "
                    "The best cluster is the Long shortlist, the weakest the Short shortlist.",
    'Backtest': "Test the Long/Short picks as equal-weight portfolios against a benchmark, or "
                "a moving-average crossover on one stock.",
}


def model_settings():
    """Clustering settings (popover in the Long/Short view)."""
    with st.popover('Model settings', icon=':material/tune:'):
        st.radio('Preset', PRESETS, key='preset', horizontal=True,
                 help="'Original notebook' reproduces the assignment code exactly: NaN→0, "
                      "financial_data features only, k=4, cluster 3 = Long, cluster 2 = Short.")
        orig = ss.preset == 'Original notebook'
        st.segmented_control('Number of clusters', ['Auto', 'Manual'], key='k_mode', disabled=orig,
                             required=True,
                             help='Auto tries k = 3…6 and keeps the best silhouette score among '
                                  'the k values that give Long and Short lists of 3+ stocks.')
        if ss.k_mode == 'Manual':
            st.slider('k', 2, 7, key='k_manual', disabled=orig)
        st.selectbox('Cluster on', ['scores', 'fundamentals'], key='space', disabled=orig,
                     format_func={'scores': 'Value & Quality scores (2-D)',
                                  'fundamentals': 'All scaled fundamentals (notebook)'}.get,
                     help='Clustering ~24 Min-Max-scaled fundamentals is sensitive to outliers '
                          '(huge cash piles, buyback-inflated ROE). The two composite scores '
                          'match the plot and are more stable.')
        st.selectbox('Missing values', ['median', 'zero'], key='fill', disabled=orig,
                     format_func={'zero': 'Fill with 0 (notebook)', 'median': 'Column median'}.get)
        st.checkbox('Add Lynch valuation features (P/E, PEG, dividend & FCF yield)',
                    key='include_val', disabled=orig)
        st.selectbox('Long / Short rule', ['rank', 'notebook'], key='rule', disabled=orig,
                     format_func={'rank': 'Best / worst cluster by Value+Quality',
                                  'notebook': 'Cluster 3 = Long, 2 = Short'}.get)


ui.page_header('Analytics')
view = ui.segmented(VIEWS, key='analytics_view')
ui.page_head({'Fundamentals': 'Financial dashboard', 'Long / Short': 'Long / Short screen',
              'Backtest': 'Backtest'}[view], INTRO[view])

model = get_model()
data, clus, res = model.data, model.clus, model.res
if model.failed:
    st.warning(f"No Yahoo data for: {', '.join(model.failed)}. They are left out of the analysis.",
               icon=':material/warning:')


# --------------------------------------------------------------------------- #
# Fundamentals
# --------------------------------------------------------------------------- #
DISPLAY = [  # column, label, kind
    ('name', 'Company', 'text'), ('lynchCategory', 'Lynch category', 'text'),
    ('currentPrice', 'Price', 'usd'), ('marketCap', 'Market cap ($B)', 'bn'),
    ('trailingPE', 'P/E', 'x'), ('forwardPE', 'Fwd P/E', 'x'), ('peg', 'PEG', 'x2'),
    ('lynchPEG', 'Lynch PEG (trailing)', 'x2'), ('divAdjPEG', 'Div-adj. PEG', 'x2'),
    ('dividendYield', 'Div. yield', 'pct'), ('fcfYield', 'FCF yield', 'pct'),
    ('earningsGrowth', 'Earnings growth', 'pct'), ('revenueGrowth', 'Revenue growth', 'pct'),
    ('returnOnEquity', 'ROE', 'pct'), ('returnOnAssets', 'ROA', 'pct'),
    ('grossMargins', 'Gross margin', 'pct'), ('operatingMargins', 'Operating margin', 'pct'),
    ('profitMargins', 'Profit margin', 'pct'), ('debtToEquity', 'Debt/Equity (%)', 'x'),
    ('currentRatio', 'Current ratio', 'x2'), ('quickRatio', 'Quick ratio', 'x2'),
    ('freeCashflow', 'Free cash flow ($B)', 'bn'), ('netCash', 'Net cash ($B)', 'bn'),
    ('recommendationKey', 'Analyst rating', 'text'), ('targetMeanPrice', 'Target price', 'usd'),
]

GLOSSARY = """
| Ratio | Meaning | Lynch's rule of thumb |
|---|---|---|
| **P/E** | Price ÷ earnings per share | Only meaningful next to the growth rate |
| **PEG** | P/E ÷ earnings growth % | < 1 attractive, < 0.5 very attractive, > 2 expensive |
| **Div-adj. PEG** | P/E ÷ (growth % + dividend yield %) | For slow growers & stalwarts |
| **Earnings / Revenue growth** | YoY change | Defines the category: slow 2-4%, stalwart 10-12%, fast 20%+ |
| **ROE / ROA** | Profit ÷ equity / assets | High and steady = quality; check leverage behind high ROE |
| **Margins** | Gross / operating / net profit ÷ sales | Compare within an industry; high margin survives downturns |
| **Debt/Equity** | Total debt ÷ equity (Yahoo, in %) | Prefer low; "a company with no debt can't go bankrupt" |
| **Current / Quick ratio** | Short-term assets ÷ liabilities | > 1 comfortable |
| **Free cash flow / FCF yield** | Cash left after capex | Positive and growing; FCF yield = FCF ÷ market cap |
| **Net cash** | Cash − total debt | A cushion under the share price |

The **Lynch category** comes from earnings growth (< 0 turnaround/cyclical, < 8% slow grower,
8-20% stalwart, ≥ 20% fast grower). Blank cells are missing data: banks (JPM, GS, AXP, TRV) have
no EBITDA / current ratio and companies with negative equity have no debt-to-equity.
"""


def fundamentals():
    peg = data['peg'].where(data['peg'] > 0)
    ui.stat_tiles([
        ('Stocks', len(data)),
        ('Median P/E', f"{data['trailingPE'].median():.1f}"),
        ('Median PEG', f"{peg.median():.2f}", 'good' if peg.median() < 1 else ''),
        ('PEG < 1', f"{int((peg < 1).sum())} stocks", 'good'),
        ('Median ROE', f"{data['returnOnEquity'].median() * 100:.1f}%"),
        ('Fast growers', f"{(data['lynchCategory'] == 'Fast Grower').mean() * 100:.0f}%"),
    ])
    table = pd.DataFrame(index=data.index)
    cfg = {}
    for col, label, kind in DISPLAY:
        v = data[col]
        if kind == 'pct':
            v = v * 100
            cfg[label] = st.column_config.NumberColumn(label, format='%.1f%%')
        elif kind == 'bn':
            v = v / 1e9
            cfg[label] = st.column_config.NumberColumn(label, format='%.1f')
        elif kind == 'usd':
            cfg[label] = st.column_config.NumberColumn(label, format='$%.2f')
        elif kind in ('x', 'x2'):
            cfg[label] = st.column_config.NumberColumn(label, format='%.1f' if kind == 'x' else '%.2f')
        table[label] = v
    table.insert(2, 'Signal', res['signal'])
    table.index.name = 'Ticker'

    with ui.card('ratios', 'Key financial ratios', 'Click a column header to sort. Signal = the '
                 'K-Means screen on the Long / Short view.'):
        st.dataframe(table.style.apply(
            lambda s: [f"color: {SC.get(x, '')}; font-weight: 600" for x in s], subset=['Signal']),
            column_config=cfg, height=min(36 * len(table) + 40, 600), width='stretch', placeholder='—')
        st.download_button('Download CSV', table.to_csv().encode(), 'lynch_dashboard.csv',
                           'text/csv', icon=':material/download:')

    with ui.card('heat', 'Ratio heatmap', 'Each cell is the stock\'s percentile among your '
                 'stocks (green = better, red = worse; for P/E, PEG and debt lower is better). '
                 'Rows are sorted by the combined value + quality score.'):
        heat_cols = [  # column, label, higher_is_better, kind
            ('trailingPE', 'P/E', False, 'x'), ('peg', 'PEG', False, 'x2'),
            ('dividendYield', 'Div. yield', True, 'pct'), ('fcfYield', 'FCF yield', True, 'pct'),
            ('returnOnEquity', 'ROE', True, 'pct'), ('profitMargins', 'Margin', True, 'pct'),
            ('earningsGrowth', 'EPS growth', True, 'pct'), ('revenueGrowth', 'Sales growth', True, 'pct'),
            ('debtToEquity', 'Debt/Eq.', False, 'x'), ('currentRatio', 'Current ratio', True, 'x2')]
        order = res['lynchScore'].sort_values(ascending=True).index      # best ends up on top
        z, txt = [], []
        for t in order:
            zr, tr = [], []
            for col, _, hib, kind in heat_cols:
                v = data[col].where(data[col] > 0) if col in ('trailingPE', 'peg') else data[col]
                pctl = v.rank(pct=True, ascending=hib).get(t)
                x = v.get(t)
                zr.append(None if pctl != pctl else pctl * 100)
                tr.append('–' if x != x or x is None else f"{x * 100:.0f}%" if kind == 'pct'
                          else f"{x:.1f}" if kind == 'x' else f"{x:.2f}")
            z.append(zr)
            txt.append(tr)
        fig = go.Figure(go.Heatmap(
            z=z, x=[c[1] for c in heat_cols], y=[f"{t} · {res.loc[t, 'signal'][0]}" for t in order],
            text=txt, texttemplate='%{text}', textfont=dict(size=10.5), xgap=2, ygap=2,
            colorscale=[[0, '#E57373'], [.5, '#F7F7F8'], [1, '#4CC47A']], zmin=0, zmax=100,
            colorbar=dict(title='pctl', thickness=10, len=.5),
            hovertemplate='%{y} · %{x}: %{text} (%{z:.0f}th pctl)<extra></extra>'))
        fig.update_layout(height=26 * len(order) + 80, xaxis=dict(side='top'),
                          margin=dict(l=10, r=10, t=40, b=10))
        ui.chart(fig, key='ratio_heat')

    with ui.card('compare', 'Compare one ratio across stocks'):
        num_cols = [l for _, l, k in DISPLAY if k != 'text']
        pick = st.selectbox('Ratio', num_cols, index=num_cols.index('PEG'),
                            label_visibility='collapsed')
        s = table[pick].dropna().sort_values(ascending=False)
        fig = px.bar(x=s.index, y=s.values, color=table.loc[s.index, 'Signal'],
                     color_discrete_map=SC, labels={'x': '', 'y': pick, 'color': ''})
        if pick == 'PEG':
            fig.add_hline(y=1, line_dash='dash', line_color='#5F5F66',
                          annotation_text="PEG = 1 (Lynch's fair value)")
        fig.update_traces(marker_line_width=0)
        fig.update_layout(height=360, legend=dict(orientation='h', y=1.12, x=0), bargap=.25)
        ui.chart(fig, key='ratio_bar')

    with ui.card('glossary', "What do these ratios mean? (Lynch's view)"):
        st.markdown(GLOSSARY)
    with st.expander('Raw `fin_data_df` (as in the notebook: metrics × tickers)'):
        st.dataframe(notebook_fin_data_df(data).astype(str), width='stretch')


# --------------------------------------------------------------------------- #
# Long / Short
# --------------------------------------------------------------------------- #
def long_short():
    with st.container(horizontal=True, vertical_alignment='center'):
        preset = ss.preset if ss.preset == 'Original notebook' else (
            f"Improved · k={'auto' if ss.k_mode == 'Auto' else ss.k_manual}")
        st.markdown(f"<span class='chip'>Preset: {ui.esc(preset)}</span>", unsafe_allow_html=True)
        st.space('stretch')
        model_settings()
    neutral = int((res['signal'] == 'Neutral').sum())
    ui.stat_tiles([
        ('Long picks', len(clus['long']), 'good'),
        ('Short picks', len(clus['short']), 'bad'),
        ('Neutral', neutral),
        ('Clusters (k)', f"{clus['k']}{' · auto' if clus.get('auto') else ''}"),
        ('Silhouette', f"{clus['silhouette']:.2f}" if clus['silhouette'] == clus['silhouette'] else '–'),
    ])
    for t in clus.get('tie_breaks', []):
        score, peg = dict(zip(t['clusters'], t['scores'])), dict(zip(t['clusters'], t['pegs']))
        won = t['chosen']
        lost = next(c for c in t['clusters'] if c != won)
        st.info(f"**Near-tie decided by PEG.** Clusters {won} and {lost} scored almost the same on "
                f"value + quality ({score[won]:.1f} vs {score[lost]:.1f}, under {TIE_MARGIN:g} points "
                f"apart), so Lynch's yardstick decides: the cluster with the "
                f"{'lower' if t['side'] == 'Long' else 'higher'} median PEG is **{t['side']}**. "
                f"Cluster {won}: PEG {peg[won]:.2f}, cluster {lost}: PEG {peg[lost]:.2f}.",
                icon=':material/balance:')

    plot = res.join(data[['name', 'peg', 'lynchCategory']])
    plot['label'] = plot.apply(lambda r: f"Cluster {r['cluster']} · {r['signal']}", axis=1)
    order = sorted(plot['label'].unique(), key=lambda s: int(s.split()[1]))
    shades = {'Long': ['#2F9E56', '#4CC47A'], 'Short': ['#D14444', '#E57373'],
              'Neutral': ['#8F8F97', '#B9B9C0', '#6C5CE7', '#3B82C4', '#E08A2C', '#5F5F66']}
    used: dict[str, int] = {}
    cmap = {}
    for lbl in order:
        sig = lbl.split('· ')[1]
        cmap[lbl] = shades[sig][used.get(sig, 0) % len(shades[sig])]
        used[sig] = used.get(sig, 0) + 1

    with ui.card('scatter', 'Value-quality clustering (K-Means)',
                 'Axes are composite percentile scores (0-100). Value = earnings yield, 1/PEG, '
                 'dividend yield, FCF yield. Quality = ROE, ROA, margins, growth, current ratio, '
                 'equity-to-debt. Colours/shapes are the clusters, computed on '
                 + ('these two scores.' if model.settings['space'] == 'scores'
                    else f"{len(clus['features'])} Min-Max-scaled fundamentals.")):
        fig = px.scatter(plot.reset_index(names='ticker'), x='valueScore', y='qualityScore',
                         color='label', symbol='label', text='ticker', color_discrete_map=cmap,
                         symbol_sequence=['circle', 'diamond', 'square', 'triangle-up', 'cross',
                                          'star', 'hexagon'],
                         category_orders={'label': order},
                         hover_data={'name': True, 'peg': ':.2f', 'lynchCategory': True,
                                     'valueScore': ':.0f', 'qualityScore': ':.0f', 'label': False},
                         labels={'valueScore': 'Value score (cheaper →)',
                                 'qualityScore': 'Quality score (stronger →)', 'label': ''})
        fig.update_traces(textposition='top center', textfont=dict(size=11, color='#5F5F66'),
                          marker=dict(size=13, line=dict(width=1.5, color='white')))
        fig.add_hline(y=50, line_dash='dot', line_color='#D7D7DA')
        fig.add_vline(x=50, line_dash='dot', line_color='#D7D7DA')
        # Axes run a little past 0-100 so markers and labels at the edges are not clipped.
        for x, y, t in ((101, 107, 'Cheap & strong'), (-1, 107, 'Expensive & strong'),
                        (101, -5, 'Cheap & weak'), (-1, -5, 'Expensive & weak')):
            fig.add_annotation(x=x, y=y, text=t, showarrow=False, font=dict(color='#8F8F97', size=11),
                               xanchor='right' if x > 50 else 'left')
        fig.update_layout(height=540, xaxis=dict(range=[-3, 103]), yaxis=dict(range=[-8, 110]),
                          legend=dict(orientation='h', y=1.08, x=0))
        ui.chart(fig, key='cluster_scatter')

    cl, cs = st.columns(2)
    for col, label, kind in ((cl, 'Long', 'long'), (cs, 'Short', 'short')):
        sub = plot[plot['signal'] == label].sort_values('lynchScore', ascending=label == 'Short')
        with col, ui.card(f'list_{kind}', f"{'🟢' if label == 'Long' else '🔴'} {label} stocks ({len(sub)})"):
            if sub.empty:
                st.info('No stocks in this group for the current settings.')
                continue
            ui.chips(list(sub.index), kind)
            st.dataframe(sub[['name', 'lynchCategory', 'peg', 'valueScore', 'qualityScore']]
                         .rename(columns={'name': 'Company', 'lynchCategory': 'Category',
                                          'peg': 'PEG', 'valueScore': 'Value', 'qualityScore': 'Quality'}),
                         column_config={'PEG': st.column_config.NumberColumn(format='%.2f'),
                                        'Value': st.column_config.NumberColumn(format='%.0f'),
                                        'Quality': st.column_config.NumberColumn(format='%.0f')},
                         width='stretch', placeholder='—')
    st.markdown(f"<div class='code-line'>Long Stocks:  {clus['long']}\nShort Stocks: {clus['short']}</div>",
                unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1, ui.card('profiles', 'Cluster profiles'):
        summ = clus['summary'].copy()
        summ.index = [f'Cluster {i}' for i in summ.index]
        summ['members'] = [', '.join(plot.index[plot['cluster'] == i]) for i in clus['summary'].index]
        st.dataframe(summ.rename(columns={'valueScore': 'Avg value', 'qualityScore': 'Avg quality',
                                          'lynchScore': 'Avg combined', 'size': 'Size',
                                          'medianPEG': 'Median PEG', 'signal': 'Signal',
                                          'members': 'Members'})
                     .round({'Avg value': 1, 'Avg quality': 1, 'Avg combined': 1, 'Median PEG': 2}),
                     width='stretch', placeholder='—')
    with c2, ui.card('silhouette', 'Choosing k', 'Silhouette score by k (higher = better separated). '
                     f"Auto mode only accepts k = 3…6 with Long and Short lists of ≥ {clus['min_group']} stocks."):
        ks = clus['k_scores']
        colors = [ui.ACCENT if k == clus['k'] else ('#FFC6B2' if e else '#E6E6E8')
                  for k, e in zip(ks['k'], ks['eligible'])]
        fig = go.Figure(go.Bar(x=ks['k'].astype(str), y=ks['silhouette'], marker_color=colors,
                               text=[f"L{l}/S{s}" for l, s in zip(ks['long'], ks['short'])],
                               textposition='outside', hovertemplate='k=%{x}<br>silhouette %{y:.3f}<extra></extra>'))
        fig.update_layout(height=250, yaxis_title='Silhouette', xaxis_title='k',
                          yaxis=dict(range=[0, max(ks['silhouette'].max() * 1.25, .1)]))
        ui.chart(fig, key='sil_bar')

    with st.expander('Original notebook plot (first two scaled features)'):
        X = clus['X']
        f0, f1 = clus['features'][0], clus['features'][1]
        fig2 = go.Figure()
        for c in sorted(res['cluster'].unique()):
            m = (res['cluster'] == c).to_numpy()
            fig2.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode='markers+text', text=res.index[m],
                                      textposition='top center', name=f'Cluster {c}'))
        fig2.update_layout(height=400, xaxis_title=f"{f0} (scaled), labelled 'Value' in the notebook",
                           yaxis_title=f"{f1} (scaled), labelled 'Quality' in the notebook")
        ui.chart(fig2, key='nb_plot')
        st.caption('The notebook plots `X[:, 0]` vs `X[:, 1]` (totalCash and totalCashPerShare in '
                   'the notebook setting) rather than value and quality, so this app uses composite '
                   'scores for the axes instead. Same clusters, different view.')

    with ui.card('howto', 'How to read this (Lynch-style)'):
        st.markdown("K-Means groups stocks with similar fundamentals. The cluster with the best "
                    "average value + quality is the **Long** shortlist; the weakest is the "
                    "**Short** shortlist. If the top two clusters are within "
                    f"{TIE_MARGIN:g} points, the one with the lower median PEG is Long and the "
                    "other stays Neutral; at the bottom, the higher median PEG is Short. That way "
                    "a small data refresh can't swap the lists. Lynch "
                    "would research each name's story before acting: ask the chat-bot for a "
                    "two-minute drill on any ticker.")


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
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


{'Fundamentals': fundamentals, 'Long / Short': long_short, 'Backtest': backtest}[view]()
