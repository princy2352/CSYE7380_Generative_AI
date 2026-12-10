"""📁 Portfolio: choose the stocks to analyse (Part II, stock selection)."""
from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from lynch_core import DOW30
from state import add_tickers, get_model, parse_tickers, portfolio_label, set_portfolio, ss


def _add_from_box():
    new = [t for t in re.split(r'[,\s;]+', ss.add_box.upper()) if t]
    add_tickers(new)
    ss.add_box = ''


def _reset():
    ss.selected = DOW30.copy()


def _clear():
    ss.selected = []


def _on_upload():
    up = ss.get('pf_upload')
    if up is None:
        return
    tickers = parse_tickers(up.getvalue().decode('utf-8', errors='ignore'))
    if len(tickers) >= 3:
        set_portfolio(tickers)
        ss.pf_msg = ('ok', f'Portfolio set to {len(tickers)} tickers from {up.name}.')
    else:
        ss.pf_msg = ('err', "Couldn't find at least 3 tickers in that file (use a `ticker` or "
                            "`symbol` column, or a list like `AAPL, MSFT, KO`).")


ui.page_header('Portfolio', page='views/portfolio.py')
ui.page_head('Your portfolio',
             'The Dow Jones 30 is the default. Add any Yahoo Finance ticker, remove stocks with ×, '
             'or upload a CSV. Every page (chat, dashboard, Long/Short screen and backtests) uses '
             'this list.')

with ui.card('picker', 'Select stocks', f"{len(ss.selected)} selected · {portfolio_label()}"):
    c1, c2 = st.columns([3, 1], vertical_alignment='bottom')
    c1.text_input('Add tickers (comma separated)', key='add_box', placeholder='e.g. TSLA, COST, GOOGL',
                  on_change=_add_from_box)
    c2.button('Add', icon=':material/add:', on_click=_add_from_box, width='stretch', type='primary')
    st.multiselect('Selected stocks (click × to remove)', options=list(dict.fromkeys(DOW30 + ss.custom + ss.selected)),
                   key='selected')
    with st.container(horizontal=True, vertical_alignment='center'):
        st.button('Reset to Dow 30', icon=':material/restart_alt:', on_click=_reset)
        st.button('Clear all', icon=':material/delete_sweep:', on_click=_clear)
        st.file_uploader('Upload a ticker list (CSV with a ticker/symbol column, or TXT)',
                         type=['csv', 'txt'], key='pf_upload', on_change=_on_upload)
    msg = ss.pop('pf_msg', None)
    if msg:
        (st.success if msg[0] == 'ok' else st.error)(msg[1])

model = get_model()
data, res = model.data, model.res
if model.failed:
    st.warning(f"No Yahoo data for: {', '.join(model.failed)}. They are left out of the analysis "
               "(check the symbol).", icon=':material/warning:')

cats = data['lynchCategory'].value_counts()
ui.stat_tiles([
    ('Stocks analysed', len(data)),
    ('Total market cap', f"${data['marketCap'].sum() / 1e12:,.1f}T"),
    ('Fast growers', int(cats.get('Fast Grower', 0)), 'good'),
    ('Stalwarts', int(cats.get('Stalwart', 0))),
    ('Slow growers', int(cats.get('Slow Grower', 0))),
    ('Turnaround / cyclical', int(cats.get('Turnaround / Cyclical', 0)), 'bad'),
])

CAT_COLORS = {'Fast Grower': '#2F9E56', 'Stalwart': '#3B82C4', 'Slow Grower': '#E08A2C',
              'Turnaround / Cyclical': '#D14444', 'Unknown': '#B9B9C0'}
c1, c2 = st.columns([3, 2], gap='medium')
with c1, ui.card('treemap', 'Portfolio map', 'Box size = market cap, colour = K-Means signal. '
                 'Click a group to zoom in.'):
    tm = pd.DataFrame({'ticker': data.index, 'cap': data['marketCap'] / 1e9, 'signal': res['signal'],
                       'name': data['name'], 'category': data['lynchCategory']}).dropna(subset=['cap'])
    fig = px.treemap(tm, path=['signal', 'ticker'], values='cap',
                     color='signal', color_discrete_map=ui.SIGNAL_COLORS,
                     hover_data={'name': True, 'category': True, 'cap': ':,.0f'})
    fig.update_traces(texttemplate='<b>%{label}</b><br>$%{value:,.0f}B', textfont=dict(color='white'),
                      marker=dict(line=dict(color='white', width=2)),
                      hovertemplate='<b>%{label}</b><br>$%{value:,.0f}B market cap<extra></extra>')
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=0, b=0))
    ui.chart(fig, key='pf_treemap')
with c2, ui.card('cats', "Lynch's six categories", 'From earnings growth. Lynch: know which kind '
                 'of stock you own before you decide what to expect from it.'):
    cnt = data['lynchCategory'].value_counts()
    fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.62, sort=False,
                           marker=dict(colors=[CAT_COLORS.get(c, '#B9B9C0') for c in cnt.index],
                                       line=dict(color='white', width=3)),
                           textinfo='value', hovertemplate='%{label}: %{value} stocks<extra></extra>'))
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=0, b=0), showlegend=True,
                      legend=dict(orientation='h', y=-0.05, x=0.5, xanchor='center'),
                      annotations=[dict(text=f"<b>{len(data)}</b><br>stocks", showarrow=False,
                                        font=dict(size=18, color='#0B0B0D'))])
    ui.chart(fig, key='pf_donut')

with ui.card('holdings', 'Holdings', 'Lynch category comes from earnings growth; the signal from '
             'the K-Means screen on the Long / Short page.'):
    t = pd.DataFrame({
        'Company': data['name'], 'Lynch category': data['lynchCategory'],
        'Signal': res['signal'], 'Price': data['currentPrice'],
        'Market cap ($B)': data['marketCap'] / 1e9, 'P/E': data['trailingPE'], 'PEG': data['peg'],
        'Div. yield': data['dividendYield'] * 100,
    })
    t.index.name = 'Ticker'
    st.dataframe(
        t.style.apply(lambda s: [f"color: {ui.SIGNAL_COLORS.get(x, '')}; font-weight: 600" for x in s],
                      subset=['Signal']),
        width='stretch', height=min(36 * len(t) + 40, 560), placeholder='—',
        column_config={'Price': st.column_config.NumberColumn(format='$%.2f'),
                       'Market cap ($B)': st.column_config.NumberColumn(format='%.0f'),
                       'P/E': st.column_config.NumberColumn(format='%.1f'),
                       'PEG': st.column_config.NumberColumn(format='%.2f'),
                       'Div. yield': st.column_config.NumberColumn(format='%.2f%%')})

ui.next_up('views/portfolio.py')
