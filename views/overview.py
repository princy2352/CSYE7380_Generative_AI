"""🏠 Overview: what we built, how it maps to the brief, and the order we present it in."""
from __future__ import annotations

import streamlit as st

import ui
from agenda import PAGES, SEGMENTS, initials
from state import get_model, get_rag, ss

PAGE = 'views/overview.py'

# Course brief -> what we built -> where it is in the app
BRIEF = [
    ('Part I', 'A chat-bot built with RAG on our own data',
     "LangChain RAG over our 2,000 Q&A pairs from <i>One Up on Wall Street</i> and <i>Beating the "
     "Street</i>: MiniLM embeddings, FAISS + BM25 retrieval, a Groq LLM, cited sources.",
     ['views/chat.py', 'views/how_it_works.py']),
    ('Part I', 'A UI where users type questions',
     'Streamlit chat with streamed answers, sources, live stock cards and saved conversations.',
     ['views/chat.py', 'views/history.py']),
    ('Part II · 1', 'Let users select stocks',
     'Dow 30 by default. Add, remove or upload tickers, or type <i>add TSLA to my portfolio</i> '
     'in the chat.',
     ['views/portfolio.py']),
    ('Part II · 2', 'Present firm fundamentals',
     "The notebook's <code>fin_data_df</code> plus Lynch metrics (PEG, FCF yield, net cash), a "
     'ratio heatmap and a two-minute drill for each stock.',
     ['views/fundamentals.py', 'views/stock.py']),
    ('Part II · 2', 'Backtest a trading strategy',
     'A K-Means Long/Short screen on value and quality, backtested against the Dow (DIA), plus a '
     'moving-average crossover for contrast.',
     ['views/long_short.py', 'views/backtests.py']),
]

LANES = [
    ('Part I · the chat-bot', 'purple', [
        ('📚', 'Our data', '2,000 Lynch Q&A pairs'), ('🔢', 'Embed', 'MiniLM, 384 numbers'),
        ('🗂️', 'Retrieve', 'FAISS + BM25, top-k'), ('🧠', 'Generate', 'Groq LLM, LangChain'),
        ('💬', 'Answer', 'with cited sources')]),
    ('Part II · the stock tools', 'green', [
        ('🌐', 'Market data', 'Yahoo Finance'), ('📐', 'Lynch metrics', 'PEG, FCF yield, net cash'),
        ('🎯', 'Screen', 'K-Means Long / Short'), ('📈', 'Backtest', 'vs the Dow (DIA)'),
        ('🃏', 'In the chat', 'stock, compare, picks cards')]),
]


def _flow_html() -> str:
    rows = []
    for name, tint, steps in LANES:
        cells = ''.join(f"<div class='flow-step'><span class='flow-ic'>{ic}</span>"
                        f"<b>{ui.esc(t)}</b><span>{ui.esc(d)}</span></div>" for ic, t, d in steps)
        rows.append(f"<div class='flow-lane {tint}'><div class='flow-name'>{ui.esc(name)}</div>"
                    f"<div class='flow-steps'>{cells}</div></div>")
    return "<div class='flow'>" + ''.join(rows) + "</div>"


ui.page_header('Overview', page=PAGE)
model = get_model()
rag = get_rag(ss.embed_model)

stats = [(f'{rag.n_book:,}', 'Q&amp;A pairs from the books'),
         (str(len(model.data)), 'stocks in the portfolio'),
         (f"{len(model.clus['long'])} / {len(model.clus['short'])}", 'Long / Short picks today'),
         ('8', 'point Lynch checklist per stock'),
         (f'{rag.n_vectors:,}', 'vectors in FAISS')]
st.markdown(
    "<div class='ov-hero'>"
    f"<div class='ov-mark'>{ui.svg('mark.svg')}</div>"
    "<p class='ov-kicker'>Final project · GenAI for trading</p>"
    "<h1 class='ov-title'>Invest like <span class='grad'>Peter Lynch</span>, with a chat-bot "
    "that shows its sources.</h1>"
    "<p class='ov-sub'>Lynch Advisor answers questions from our own 2,000 Q&amp;A pairs on "
    "Lynch's books (Part I), and connects them to live stock tools: choose stocks, read their "
    "fundamentals, screen them Long or Short with K-Means and backtest the picks (Part II).</p>"
    "<div class='ov-stats'>"
    + ''.join(f"<div><b>{v}</b><span>{label}</span></div>" for v, label in stats)
    + "</div></div>", unsafe_allow_html=True)

st.markdown("<p class='section-head'>The team</p>", unsafe_allow_html=True)
for col, s in zip(st.columns(len(SEGMENTS), gap='small'), SEGMENTS):
    with col, st.container(key=f"agenda_{s['tint']}"):
        st.markdown(f"<div class='ag-body'><div class='ag-top'>"
                    f"<span class='ag-av'>{initials(s['who'])}</span>"
                    f"<div><p class='ag-who'>{ui.esc(s['who'])}</p>"
                    f"<p class='ag-part'>{ui.esc(s['part'])}</p></div></div>"
                    f"<p class='ag-title'>{ui.esc(s['title'])}</p>"
                    f"<p class='ag-blurb'>{ui.esc(s['blurb'])}</p></div>", unsafe_allow_html=True)
        for p in s['pages']:
            st.page_link(p, label=PAGES[p][0], icon=PAGES[p][1])

with ui.card('brief', 'What the brief asked for, and where it is',
             'Every requirement from the project guidelines, the feature that meets it, and '
             'the page that shows it.'):
    for i, (part, ask, built, pages) in enumerate(BRIEF):
        with st.container(key=f'brief_{i}'):
            left, right = st.columns([5, 1.5], vertical_alignment='center')
            left.markdown(f"<div class='brief-row'><span class='brief-part'>{part}</span>"
                          f"<p class='brief-ask'>{ui.esc(ask)}</p><p class='brief-built'>{built}</p></div>",
                          unsafe_allow_html=True)
            with right:
                for p in pages:
                    st.page_link(p, label=PAGES[p][0], icon=PAGES[p][1])

with ui.card('flow', 'How it fits together',
             'Live stock documents (profiles, rankings, the picks and their backtest) are '
             're-indexed into the same FAISS store, so the chat-bot can answer questions about '
             "today's data as well as Lynch's books."):
    st.markdown(_flow_html(), unsafe_allow_html=True)

st.space('small')
ui.next_up(PAGE)
st.caption('Educational project. Nothing here is investment advice.')
