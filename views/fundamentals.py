"""📊 Fundamentals (Part II): the notebook's fin_data_df with Lynch metrics, a heatmap and a glossary."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from lynch_core import notebook_fin_data_df

PAGE = 'views/fundamentals.py'
SC = ui.SIGNAL_COLORS

model = ui.model_page('Fundamentals', 'Financial dashboard',
                      "Key ratios from Yahoo Finance's <code>financial_data</code> (the notebook's "
                      "<code>fin_data_df</code>), plus the Lynch metrics: PEG, dividend-adjusted PEG, FCF yield "
                      "and net cash.",
                      page=PAGE)
data, clus, res = model.data, model.clus, model.res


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


fundamentals()
ui.next_up(PAGE)
