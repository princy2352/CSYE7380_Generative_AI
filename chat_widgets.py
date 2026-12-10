"""Part II inside the chat: live cards attached to answers, portfolio commands, ticker tape.

The chat-bot's text comes from the RAG chain; these widgets add the live numbers next to it:
- a question about one stock gets a stock card (price, sparkline, Lynch checklist score);
- two or more stocks get a 1-year performance comparison;
- "which stocks should I long?" gets the current Long / Short lists;
- "how did the picks perform?" gets a 1-year mini backtest against the Dow ETF;
- "add TSLA to my portfolio" / "remove BA from my portfolio" change the portfolio directly.
It also holds the question gallery shown on the chat page.
"""
from __future__ import annotations

import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import ui
from lynch_core import DOW30, lynch_checklist
from state import add_tickers, load_prices, open_drill, portfolio_prices, quotes, ss

# --------------------------------------------------------------------------- #
# Intent detection (deterministic: the LLM never changes the portfolio)
# --------------------------------------------------------------------------- #
_PICKS = re.compile(r"\b(long|short|buy|sell|picks?|recommend\w*|shortlist|screen)\b", re.I)
_BACKTEST = re.compile(r"\b(backtest\w*|perform\w*|outperform\w*|beat\w*|returns?|track record|made money)\b", re.I)
_PORTFOLIO = r"(?:my\s+)?(?:portfolio|watch\s?list|list|selection)"
_ADD = re.compile(rf"^\s*(?:please\s+)?(?:add|include|put)\s+(.+?)\s+(?:to|into|in)\s+{_PORTFOLIO}\W*$", re.I)
_REMOVE = re.compile(rf"^\s*(?:please\s+)?(?:remove|drop|delete|take)\s+(?:out\s+)?(.+?)\s+"
                     rf"(?:from|out of)\s+{_PORTFOLIO}\W*$", re.I)
_RESET = re.compile(rf"^\s*(?:please\s+)?reset\s+{_PORTFOLIO}(?:\s+to\s+(?:the\s+)?dow(?:\s*30)?)?\W*$", re.I)
_STOP = {'AND', 'OR', 'THE', 'ALSO', 'STOCK', 'STOCKS', 'SHARES', 'PLUS', 'A', 'AN', 'OF', 'TOO'}


def detect_attachments(prompt: str, tickers: list[str]) -> list[dict]:
    """Which live cards to show under an answer."""
    if len(tickers) == 1:
        return [{'type': 'stock', 'ticker': tickers[0]}]
    if len(tickers) >= 2:
        return [{'type': 'compare', 'tickers': tickers[:4]}]
    if _BACKTEST.search(prompt) and (_PICKS.search(prompt) or re.search(r'portfolio|model', prompt, re.I)):
        return [{'type': 'backtest'}]
    if _PICKS.search(prompt):
        return [{'type': 'picks'}]
    return []


def _symbols(text: str, names: dict[str, str]) -> list[str]:
    out = []
    for tok in re.split(r'[\s,;/&+]+', text.strip()):
        tok = tok.strip('.!?"\'()$')
        if not tok:
            continue
        sym = names.get(tok.lower()) or tok.upper()
        if sym not in _STOP and re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,9}', sym):
            out.append(sym)
    return list(dict.fromkeys(out))


def portfolio_command(prompt: str, names: dict[str, str]) -> str | None:
    """Run 'add X to my portfolio' / 'remove X from my portfolio' / 'reset my portfolio'.

    Returns the reply text, or None when the prompt is not a portfolio command.
    """
    if _RESET.match(prompt):
        ss.selected = DOW30.copy()
        return "Done: your portfolio is back to the **Dow 30** (30 stocks). The screen and my stock data now use it."
    m = _ADD.match(prompt)
    if m:
        new = [s for s in _symbols(m.group(1), names) if s not in ss.selected]
        if not new:
            return "Those stocks are already in your portfolio (or I couldn't read a ticker symbol)."
        add_tickers(new)
        return (f"Added **{', '.join(new)}**. Your portfolio now has **{len(ss.selected)} stocks**; the "
                "fundamentals, the K-Means screen and my stock profiles are re-run with them. Symbols "
                "Yahoo doesn't know are skipped and listed on the Portfolio page.")
    m = _REMOVE.match(prompt)
    if m:
        gone = [s for s in _symbols(m.group(1), names) if s in ss.selected]
        if not gone:
            return "None of those tickers is in your portfolio."
        if len(ss.selected) - len(gone) < 3:
            return "The screen needs at least 3 stocks, so I left the portfolio as it is."
        ss.selected = [s for s in ss.selected if s not in gone]
        return (f"Removed **{', '.join(gone)}**. Your portfolio now has **{len(ss.selected)} stocks**.")
    return None


# --------------------------------------------------------------------------- #
# Small charts
# --------------------------------------------------------------------------- #
def _spark(series: pd.Series, key: str, height: int = 64):
    s = series.dropna()
    if len(s) < 2:
        return
    up = s.iloc[-1] >= s.iloc[0]
    color = '#2F9E56' if up else '#D14444'
    lo = s.min() - (s.max() - s.min()) * .08
    fig = go.Figure([
        go.Scatter(x=s.index, y=[lo] * len(s), line=dict(width=0), hoverinfo='skip'),
        go.Scatter(x=s.index, y=s, line=dict(color=color, width=1.8), fill='tonexty',
                   fillcolor='rgba(47,158,86,.10)' if up else 'rgba(209,68,68,.10)',
                   hovertemplate='%{x|%b %d}: $%{y:,.2f}<extra></extra>')])
    fig.update_layout(height=height, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False, range=[lo, s.max() * 1.01]))
    st.plotly_chart(fig, theme=None, width='stretch', key=key, config={'displayModeBar': False})


def _pct(v, digits=1) -> str:
    return '–' if v != v else f"{v * 100:+.{digits}f}%"


# --------------------------------------------------------------------------- #
# Attachments
# --------------------------------------------------------------------------- #
def _stock_card(i: int, t: str, model):
    data, res = model.data, model.res
    if t not in data.index:
        return
    d, sig = data.loc[t], res.loc[t, 'signal']
    chk = lynch_checklist(data, t)
    prices = portfolio_prices('1y')
    q = quotes(prices)
    day, year = q['day'].get(t, float('nan')), q['year'].get(t, float('nan'))
    peg = d['peg']
    html = f"""<div class='att-row'>
<div class='att-id'><div class='att-avatar {sig.lower()}'>{ui.esc(t[:4])}</div>
<div><div class='att-name'>{ui.esc(d['name'])}</div>
<div class='att-sub'><span class='pill {sig.lower()}'>{sig}</span> {ui.esc(d['lynchCategory'])}</div></div></div>
<div class='att-px'><div class='px'>${d['currentPrice']:,.2f}</div>
<div class='chg'><span class='{ui.tone(day)}'>{_pct(day, 2)}</span> today ·
<span class='{ui.tone(year)}'>{_pct(year)}</span> 1y</div></div>
<div class='att-kv'><span>PEG <b>{'–' if peg != peg else f'{peg:.2f}'}</b></span>
<span>P/E <b>{'–' if d['trailingPE'] != d['trailingPE'] else f"{d['trailingPE']:.1f}"}</b></span>
<span>Lynch checks <b>{chk['passed']}/{chk['applicable']}</b></span></div></div>"""
    with st.container(key=f'att_stock_{i}'):
        c_info, c_spark, c_btn = st.columns([6, 2, 1], vertical_alignment='center', gap='small')
        c_info.markdown(html, unsafe_allow_html=True)
        if prices is not None and t in prices.columns:
            with c_spark:
                _spark(prices[t], key=f'spark_{i}')
        if c_btn.button('Drill', icon=':material/query_stats:', key=f'drillbtn_{i}',
                        help=f'Open the two-minute drill for {t}'):
            open_drill(t)


def _compare_card(i: int, tickers: list[str], model):
    prices = portfolio_prices('1y')
    cols = [t for t in tickers if prices is not None and t in prices.columns]
    if len(cols) < 2:
        return
    p = prices[cols].dropna(how='all').ffill().bfill()
    rebased = p / p.iloc[0] * 100
    fig = go.Figure()
    for t, color in zip(cols, [ui.ACCENT, '#6C5CE7', '#2F9E56', '#3B82C4']):
        fig.add_trace(go.Scatter(x=rebased.index, y=rebased[t], name=f"{t} {rebased[t].iloc[-1] - 100:+.0f}%",
                                 line=dict(color=color, width=2),
                                 hovertemplate=f'{t}: %{{y:.1f}}<extra></extra>'))
    fig.add_hline(y=100, line_dash='dot', line_color='#D7D7DA')
    fig.update_layout(height=250, hovermode='x unified', legend=dict(orientation='h', y=1.15, x=0),
                      yaxis_title='Growth of 100', margin=dict(l=10, r=10, t=36, b=10))
    with st.container(key=f'att_cmp_{i}'):
        st.markdown("<div class='att-title'>📈 One-year performance, rebased to 100</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(fig, theme=None, width='stretch', key=f'cmp_{i}',
                        config={'displayModeBar': False})


def _go_analytics(view: str):
    st.switch_page({'Long / Short': 'views/long_short.py', 'Backtest': 'views/backtests.py'}[view])


def _picks_card(i: int, model):
    clus = model.clus
    with st.container(key=f'att_picks_{i}'):
        st.markdown(
            "<div class='att-title'>🎯 Current K-Means screen</div>"
            "<div class='att-lists'><div><span class='att-lab long'>Long</span>"
            + ''.join(f"<span class='chip long'>{ui.esc(t)}</span>" for t in clus['long'])
            + "</div><div><span class='att-lab short'>Short</span>"
            + ''.join(f"<span class='chip short'>{ui.esc(t)}</span>" for t in clus['short'])
            + "</div></div>", unsafe_allow_html=True)
        if st.button('Open the Long / Short screen', icon=':material/scatter_plot:',
                     key=f'lsopen_{i}', type='tertiary'):
            _go_analytics('Long / Short')


def _pick_curves(model, with_all: bool = False) -> dict[str, pd.Series]:
    """Growth of $10,000 over the last year: Long, Short (and all selected) vs DIA."""
    clus = model.clus
    prices = portfolio_prices('1y')
    if prices is None:
        return {}
    groups = [('Long picks', clus['long']), ('Short picks', clus['short'])]
    if with_all:
        groups.append(('All selected', list(prices.columns)))
    curves = {}
    for name, names in groups:
        cols = [t for t in names if t in prices.columns]
        if cols:
            curves[name] = (1 + bt.equal_weight(prices[cols], 'M')).cumprod() * 10_000
    try:
        bench = load_prices(('DIA',), '1y')['DIA'].dropna()
        curves['DIA (Dow ETF)'] = (1 + bench.pct_change().dropna()).cumprod() * 10_000
    except Exception:
        pass
    return curves


def picks_performance(model) -> dict | None:
    """Numbers for the chat-bot's live 'performance' document (same backtest as the card)."""
    curves = _pick_curves(model, with_all=True)
    if 'Long picks' not in curves:
        return None
    series = {n: {'ret': c.iloc[-1] / 10_000 - 1, 'mdd': float((c / c.cummax() - 1).min())}
              for n, c in curves.items()}
    prices = portfolio_prices('1y')
    longs = [t for t in model.clus['long'] if t in prices.columns]
    yr = (prices[longs].ffill().iloc[-1] / prices[longs].bfill().iloc[0] - 1).sort_values()
    c = curves['Long picks']
    return dict(series=series, start=f"{c.index[0]:%Y-%m-%d}", end=f"{c.index[-1]:%Y-%m-%d}",
                best=', '.join(f"{t} {v:+.0%}" for t, v in yr[::-1].head(3).items()),
                worst=', '.join(f"{t} {v:+.0%}" for t, v in yr.head(3).items()))


def _backtest_card(i: int, model):
    curves = _pick_curves(model)
    if not curves:
        return
    colors = {'Long picks': '#2F9E56', 'Short picks': '#D14444', 'DIA (Dow ETF)': '#3B82C4'}
    fig = go.Figure()
    for name, c in curves.items():
        fig.add_trace(go.Scatter(x=c.index, y=c, name=f"{name} {c.iloc[-1] / 10_000 - 1:+.1%}",
                                 line=dict(color=colors[name], width=2,
                                           dash='dot' if name.startswith('DIA') else None),
                                 hovertemplate=f'{name}: $%{{y:,.0f}}<extra></extra>'))
    fig.update_layout(height=250, hovermode='x unified', legend=dict(orientation='h', y=1.15, x=0),
                      yaxis=dict(tickprefix='$'), margin=dict(l=10, r=10, t=36, b=10))
    with st.container(key=f'att_bt_{i}'):
        st.markdown("<div class='att-title'>🧪 Growth of $10,000 over the last year "
                    "(equal weight, monthly rebalance)</div>", unsafe_allow_html=True)
        st.plotly_chart(fig, theme=None, width='stretch', key=f'bt_{i}',
                        config={'displayModeBar': False})
        st.markdown("<div class='att-note'>Look-ahead bias: today's picks applied to past prices. "
                    "An illustration, not proof.</div>", unsafe_allow_html=True)
        if st.button('Open the full backtest', icon=':material/science:', key=f'btfull_{i}',
                     type='tertiary'):
            _go_analytics('Backtest')


def render_attachments(i: int, attach: list[dict] | None, model):
    for a in attach or []:
        try:
            if a['type'] == 'stock':
                _stock_card(i, a['ticker'], model)
            elif a['type'] == 'compare':
                _compare_card(i, a['tickers'], model)
            elif a['type'] == 'picks':
                _picks_card(i, model)
            elif a['type'] == 'backtest':
                _backtest_card(i, model)
        except Exception as e:      # a missing price series must never break the chat
            st.caption(f"(live card unavailable: {type(e).__name__})")


# --------------------------------------------------------------------------- #
# Welcome screen: ticker tape + "today in your portfolio"
# --------------------------------------------------------------------------- #
def ticker_tape():
    q = quotes(portfolio_prices('1y'))
    if q.empty:
        return
    items = ''.join(
        f"<span class='tape-item'><b>{ui.esc(t)}</b> ${r['last']:,.2f} "
        f"<span class='{ui.tone(r['day'])}'>{'▲' if r['day'] >= 0 else '▼'} {abs(r['day']) * 100:.2f}%</span></span>"
        for t, r in q.iterrows())
    st.markdown(f"<div class='tape'><div class='tape-track'>{items}{items}</div></div>",
                unsafe_allow_html=True)


def pulse_cards(model) -> list[dict]:
    """Three clickable 'today in your portfolio' cards: top Long pick, cheapest PEG, movers."""
    data, res = model.data, model.res
    cards = []
    longs = res[res['signal'] == 'Long'].sort_values('lynchScore', ascending=False)
    if len(longs):
        t = longs.index[0]
        c = lynch_checklist(data, t)
        cards.append(dict(key='top', tag='Top Long pick', big=t, sub=f"{data.loc[t, 'name']} · "
                          f"{c['passed']}/{c['applicable']} Lynch checks", ticker=t))
    peg = data['peg'].where(data['peg'] > 0).dropna()
    if len(peg):
        t = peg.idxmin()
        cards.append(dict(key='peg', tag='Cheapest for its growth', big=t,
                          sub=f"PEG {peg.min():.2f} · {data.loc[t, 'lynchCategory']}", ticker=t))
    q = quotes(portfolio_prices('1y'))
    if len(q):
        best, worst = q['day'].idxmax(), q['day'].idxmin()
        cards.append(dict(key='move', tag="Today's movers", big=f"{best} {q.loc[best, 'day'] * 100:+.1f}%",
                          sub=f"Weakest: {worst} {q.loc[worst, 'day'] * 100:+.1f}%", ticker=best))
    return cards


# --------------------------------------------------------------------------- #
# Question gallery: one card per kind of question the chat-bot handles
# --------------------------------------------------------------------------- #
GALLERY = [
    dict(key='ideas', tint='orange', icon='📖', title="Lynch's ideas", tag='Books · RAG',
         desc='Answered from our 2,000 Q&A pairs, with sources.',
         questions=['What is growth at a reasonable price?',
                    'The market fell 20% this month, what should I do?',
                    'Why is a boring company name a good sign?']),
    dict(key='stock', tint='green', icon='🔎', title='One stock', tag='Stock card',
         desc='Live ratios, checklist score and a 1-year sparkline.',
         questions=['Tell me about NVDA', "Is KO a good buy by Lynch's standards?",
                    'How much debt does BA have?']),
    dict(key='compare', tint='blue', icon='⚖️', title='Compare & rank', tag='Chart',
         desc='Side-by-side ratios and one-year performance.',
         questions=['Compare KO vs PG. Which would Lynch prefer?',
                    'Compare AAPL, MSFT and NVDA on PEG and growth',
                    'Which stocks have the lowest PEG?']),
    dict(key='picks', tint='purple', icon='🎯', title='Long / Short picks', tag='K-Means',
         desc="Today's screen on your portfolio.",
         questions=['Which stocks should I long?', 'What are the current short picks?',
                    'How did you pick the long and short stocks?']),
    dict(key='backtest', tint='pink', icon='📈', title='Backtest', tag='1 year',
         desc='How the picks did against the Dow.',
         questions=['How did the long picks perform?', 'Did the short picks beat the Dow?',
                    "Did the model's picks outperform the market?"]),
    dict(key='portfolio', tint='yellow', icon='🗂️', title='Change the portfolio', tag='Action',
         desc='Plain commands, handled without the LLM.',
         questions=['Add TSLA and COST to my portfolio', 'Remove BA from my portfolio',
                    'Reset my portfolio']),
]


def _gallery_head(g: dict) -> str:
    return (f"<div><div class='feat-top'><span class='feat-icon'>{g['icon']}</span>"
            f"<span class='feat-tag'>{ui.esc(g['tag'])}</span></div>"
            f"<p class='q-title'>{ui.esc(g['title'])}</p><p class='q-desc'>{ui.esc(g['desc'])}</p></div>")


def question_cards(on_pick):
    """Welcome screen: six cards, one per kind of question, three clickable questions each."""
    for row in (GALLERY[:3], GALLERY[3:]):
        for col, g in zip(st.columns(3, gap='small'), row):
            with col, st.container(key=f"qcard_{g['tint']}"):
                st.markdown(_gallery_head(g), unsafe_allow_html=True)
                for j, q in enumerate(g['questions']):
                    st.button(q, key=f"q_{g['key']}_{j}", on_click=on_pick, args=(q,),
                              icon=':material/arrow_outward:', width='stretch')


def question_tabs(on_pick):
    """Under a conversation: the same questions in a collapsed panel, ready for the next one."""
    with st.expander('Questions to try', icon=':material/lightbulb:'):
        for tab, g in zip(st.tabs([f"{g['icon']} {g['title']}" for g in GALLERY]), GALLERY):
            with tab, st.container(key=f"qtab_{g['key']}", horizontal=True, gap='small'):
                for j, q in enumerate(g['questions']):
                    st.button(q, key=f"qx_{g['key']}_{j}", on_click=on_pick, args=(q,))
