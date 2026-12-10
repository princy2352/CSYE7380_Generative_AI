"""🔎 Stock drill: Lynch's "two-minute drill" for one stock (Part II, fundamentals for a decision)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import ui
from lynch_core import lynch_checklist
from state import ask_in_chat, get_model, load_prices, portfolio_prices, quotes, ss

ICON = {'pass': '✓', 'warn': '!', 'fail': '✕', 'na': '–'}
RADAR = [  # column, label (higher = better for all of them)
    ('earningsYield', 'Earnings yield'), ('invPEG', '1 / PEG'), ('dividendYield', 'Dividend yield'),
    ('fcfYield', 'FCF yield'), ('returnOnEquity', 'ROE'), ('profitMargins', 'Profit margin'),
    ('earningsGrowth', 'Earnings growth'), ('revenueGrowth', 'Revenue growth'),
    ('equityToDebt', 'Equity / debt'),
]


def _set_ticker(t: str):
    ss.drill_ticker = t


def _fmt(v, kind: str) -> str:
    if v is None or v != v:
        return '–'
    return {'pct': f"{v * 100:.1f}%", 'x': f"{v:.1f}", 'x2': f"{v:.2f}",
            'usd': f"${v:,.2f}", 'bn': f"${v / 1e9:,.0f}B"}[kind]


ui.page_header('Stock drill', page='views/stock.py')
model = get_model()
data, res = model.data, model.res
tickers = list(data.index)
if ss.get('drill_ticker') not in tickers:
    ss.drill_ticker = (model.clus['long'] or tickers)[0]

ui.page_head('Two-minute drill',
             'Lynch wanted every investor to explain, in two minutes, why they own a stock: what '
             'the company does, which of his six categories it falls in, and whether the numbers '
             'back the story. This page does the numbers for one stock of your portfolio.')

with st.container(horizontal=True, vertical_alignment='bottom', key='drill_pick'):
    st.selectbox('Stock', tickers, key='drill_ticker', width=340,
                 format_func=lambda t: f"{t} · {data.loc[t, 'name']}")
    st.space('stretch')

t = ss.drill_ticker
d, r = data.loc[t], res.loc[t]
chk = lynch_checklist(data, t)
q = quotes(portfolio_prices('1y'))
day = q['day'].get(t, float('nan'))
year = q['year'].get(t, float('nan'))
signal = r['signal']
score_pct = 0 if chk['score'] != chk['score'] else round(chk['score'] * 100)

# ---------------------------------------------------------------- hero
chg = ' · '.join(x for x in (
    f"<span class='{ui.tone(day)}'>{day * 100:+.2f}% today</span>" if day == day else '',
    f"<span class='{ui.tone(year)}'>{year * 100:+.1f}% 1y</span>" if year == year else '') if x)
st.markdown(f"""
<div class='drill-hero {signal.lower()}'>
  <div class='drill-avatar'>{ui.esc(t[:4])}</div>
  <div class='drill-id'>
    <div class='drill-name'>{ui.esc(d['name'])}</div>
    <div class='drill-sub'><span class='pill {signal.lower()}'>{signal}</span>
      <span class='drill-cat'>{ui.esc(d['lynchCategory'])}</span>
      <span class='drill-cat'>Cluster {r['cluster']}</span></div>
  </div>
  <div class='drill-price'><div class='px'>{_fmt(d['currentPrice'], 'usd')}</div>
    <div class='chg'>{chg}</div></div>
  <div class='score-ring' style='--p:{score_pct}'>
    <div><b>{chk['passed']}/{chk['applicable']}</b><small>Lynch checks</small></div></div>
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- chart + checklist
c1, c2 = st.columns([3, 2], gap='medium')
with c1, ui.card('drill_chart', 'Price and trend', '50- and 200-day moving averages: Lynch '
                 'ignored short-term swings, so look at the trend, not the wiggles.'):
    period = st.segmented_control('Period', ['1y', '3y', '5y'], default='1y', key='drill_period',
                                  label_visibility='collapsed') or '1y'
    try:
        px_ = load_prices((t,), '5y' if period == '5y' else '3y')[t].dropna()
        need = {'1y': 252, '3y': 756, '5y': 1260}[period]
        sma50, sma200 = px_.rolling(50).mean(), px_.rolling(200).mean()
        px_, sma50, sma200 = px_.iloc[-need:], sma50.iloc[-need:], sma200.iloc[-need:]
        lo, hi = px_.min() * .96, px_.max() * 1.03
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=px_.index, y=[lo] * len(px_), line=dict(width=0),
                                 hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=px_.index, y=px_, name=t, line=dict(color=ui.ACCENT, width=2.2),
                                 fill='tonexty', fillcolor='rgba(255,88,50,.08)',
                                 hovertemplate='%{x|%b %d, %Y}<br>$%{y:,.2f}<extra></extra>'))
        fig.add_trace(go.Scatter(x=sma50.index, y=sma50, name='SMA 50',
                                 line=dict(color='#6C5CE7', width=1.3), hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=sma200.index, y=sma200, name='SMA 200',
                                 line=dict(color='#8F8F97', width=1.3, dash='dot'), hoverinfo='skip'))
        fig.update_layout(height=330, yaxis=dict(range=[lo, hi], tickprefix='$'),
                          legend=dict(orientation='h', y=1.1, x=0), hovermode='x unified')
        ui.chart(fig, key='drill_price')
    except Exception as e:
        st.info(f"Price history unavailable ({type(e).__name__}).", icon=':material/cloud_off:')

with c2, ui.card('drill_checks', 'Lynch checklist', f"<b>{chk['verdict']}</b> · "
                 f"{chk['passed']} of {chk['applicable']} applicable checks pass"):
    rows = ''.join(
        f"<div class='chk-row {c['status']}'><span class='chk-icon'>{ICON[c['status']]}</span>"
        f"<div class='chk-body'><div class='chk-top'><span class='chk-name'>{ui.esc(c['name'])}</span>"
        f"<span class='chk-val'>{ui.esc(c['value'])}</span></div>"
        f"<div class='chk-rule'>{ui.esc(c['rule'])}</div></div></div>" for c in chk['checks'])
    st.markdown(f"<div class='chk-list'>{rows}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- radar + ratios
c3, c4 = st.columns([2, 3], gap='medium')
with c3, ui.card('drill_radar', 'Where it ranks in your portfolio',
                 'Percentile among the selected stocks (100 = best). The dotted ring is the median.'):
    ranks = data[[c for c, _ in RADAR]].rank(pct=True).loc[t] * 100
    pts = [(lbl, ranks[c]) for c, lbl in RADAR if ranks[c] == ranks[c]]
    if pts:
        labels = [p[0] for p in pts] + [pts[0][0]]
        vals = [p[1] for p in pts] + [pts[0][1]]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[50] * len(labels), theta=labels, mode='lines',
                                      line=dict(color='#B9B9C0', dash='dot'), hoverinfo='skip',
                                      name='Median'))
        fig.add_trace(go.Scatterpolar(r=vals, theta=labels, fill='toself', name=t,
                                      line=dict(color=ui.ACCENT, width=2),
                                      fillcolor='rgba(255,88,50,.18)',
                                      hovertemplate='%{theta}: %{r:.0f}th percentile<extra></extra>'))
        fig.update_layout(height=340, showlegend=False, margin=dict(l=80, r=80, t=24, b=24),
                          polar=dict(bgcolor='rgba(0,0,0,0)',
                                     radialaxis=dict(range=[0, 100], showticklabels=False,
                                                     gridcolor='#EFEFF1'),
                                     angularaxis=dict(gridcolor='#EFEFF1',
                                                      tickfont=dict(size=11, color='#5F5F66'))))
        ui.chart(fig, key='drill_radar_chart')

with c4, ui.card('drill_ratios', 'Key numbers'):
    tgt, cur = d.get('targetMeanPrice'), d.get('currentPrice')
    upside = tgt / cur - 1 if tgt == tgt and cur else float('nan')
    ui.stat_tiles([
        ('P/E', _fmt(d['trailingPE'], 'x')), ('Forward P/E', _fmt(d['forwardPE'], 'x')),
        ('PEG', _fmt(d['peg'], 'x2'), 'good' if d['peg'] == d['peg'] and d['peg'] < 1 else ''),
        ('Dividend yield', _fmt(d['dividendYield'], 'pct')),
        ('ROE', _fmt(d['returnOnEquity'], 'pct')), ('Profit margin', _fmt(d['profitMargins'], 'pct')),
        ('Market cap', _fmt(d['marketCap'], 'bn')),
        ('Analyst target', _fmt(tgt, 'usd'), ui.tone(upside),
         f"{upside * 100:+.0f}% vs price" if upside == upside else ''),
    ])
    peers = [p for p in res.index[res['cluster'] == r['cluster']] if p != t]
    if peers:
        st.markdown(f"<p class='card-sub' style='margin-top:10px'>Same K-Means cluster "
                    f"({signal}): click a peer to drill into it</p>", unsafe_allow_html=True)
        with st.container(horizontal=True, key='drill_peers', gap='small'):
            for p in peers[:12]:
                st.button(p, key=f'peer_{p}', on_click=_set_ticker, args=(p,), type='tertiary')

# ---------------------------------------------------------------- ask the chat-bot
with ui.card('drill_ask', f'Ask Lynch about {t}',
             'Opens the chat with the question; answers cite the books and the live stock data.'):
    asks = [
        (':material/timer:', f'Two-minute drill on {t}',
         f"Give me a two-minute drill on {t}: what kind of company is it in Lynch's categories, "
         "what do its numbers say, and would Lynch buy it?"),
        (':material/warning:', 'What would Lynch worry about?',
         f"What would Peter Lynch worry about before buying {t}?"),
        (':material/compare_arrows:', f'Compare with {peers[0]}' if peers else 'Compare',
         f"Compare {t} vs {peers[0]}" if peers else f"Tell me about {t}"),
    ]
    with st.container(horizontal=True, gap='small'):
        for i, (icon, label, prompt) in enumerate(asks):
            if st.button(label, icon=icon, key=f'drill_ask_{i}'):
                ask_in_chat(prompt)

ui.next_up('views/stock.py')
