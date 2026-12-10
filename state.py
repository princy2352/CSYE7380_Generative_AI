"""Session state, cached data loading and model objects shared by all pages."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import pandas as pd
import streamlit as st

import backtest as bt
import history_store as hs
from chatbot import LynchBot
from lynch_core import DOW30, fetch_data, run_clustering
from rag import EMBED_MODEL, GROQ_MODELS, FlanT5, RagEngine, groq_chat_models, make_groq

ENGINES = ['Groq', 'FLAN-T5 (local)', 'Retrieval only']
PRESETS = ['Improved', 'Original notebook']
PERSIST = ('selected', 'engine', 'groq_model', 'embed_model', 'top_k', 'groq_key_input', 'preset',
           'k_mode', 'k_manual', 'space', 'fill', 'include_val', 'rule', 'analytics_view',
           'drill_ticker')

ss = st.session_state


def init_state():
    defaults = dict(
        selected=DOW30.copy(), custom=[], messages=[], chat_id=None,
        # clustering
        preset='Improved', k_mode='Auto', k_manual=4, space='scores', fill='median',
        include_val=True, rule='rank',
        # chat engine
        engine='Groq', groq_model=GROQ_MODELS[0], embed_model=EMBED_MODEL, top_k=4,
        groq_key_input='',
    )
    for k, v in defaults.items():
        ss.setdefault(k, v)
    # Widget-backed values must survive page switches: Streamlit drops a widget's state when
    # the widget isn't on the current page, unless the key is re-saved at the top of the run.
    for k in PERSIST:
        if k in ss:
            ss[k] = ss[k]
    if not groq_key() and 'engine_set' not in ss:
        ss.engine = 'FLAN-T5 (local)'
    ss.engine_set = True


# --------------------------------------------------------------------------- #
# Groq key: .streamlit/secrets.toml (GROQ_API_KEY or groq_api_key), env var, or typed in
# --------------------------------------------------------------------------- #
def groq_key() -> str:
    key = ss.get('groq_key_input', '') or os.environ.get('GROQ_API_KEY', '')
    if not key:
        try:
            key = st.secrets.get('GROQ_API_KEY', '') or st.secrets.get('groq_api_key', '')
        except Exception:      # no secrets.toml
            key = ''
    return str(key).strip()


@st.cache_data(ttl=3600, show_spinner=False)
def groq_models(api_key: str) -> list[str]:
    return groq_chat_models(api_key)


# --------------------------------------------------------------------------- #
# Market data + clustering
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=3600, show_spinner=False)
def load_fundamentals(tickers: tuple[str, ...]):
    return fetch_data(list(tickers))


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    return bt.load_prices(list(tickers), period)


def clustering_settings() -> dict:
    if ss.preset == 'Original notebook':
        return dict(k=4, space='fundamentals', fill='zero', include_valuation=False, rule='notebook')
    return dict(k='auto' if ss.k_mode == 'Auto' else int(ss.k_manual), space=ss.space,
                fill=ss.fill, include_valuation=ss.include_val, rule=ss.rule)


@dataclass
class Model:
    data: pd.DataFrame
    failed: list[str]
    clus: dict
    bot: LynchBot
    settings: dict

    @property
    def res(self) -> pd.DataFrame:
        return self.clus['result']


@st.cache_data(ttl=3600, show_spinner=False)
def _cluster(tickers: tuple[str, ...], settings_items: tuple):
    data, failed = load_fundamentals(tickers)
    if len(data) < 3:
        return data, failed, None
    return data, failed, run_clustering(data, **dict(settings_items))


def get_model(stop_on_error: bool = True) -> Model | None:
    """Download fundamentals for the selected stocks and run the clustering screen."""
    tickers = tuple(sorted(ss.selected))
    if len(tickers) < 3:
        if stop_on_error:
            st.warning("Select at least 3 stocks on the **Portfolio** page to run the screen.",
                       icon=':material/info:')
            st.page_link('views/portfolio.py', label='Open Portfolio', icon=':material/folder_open:')
            st.stop()
        return None
    settings = clustering_settings()
    try:
        with st.spinner(f"Downloading fundamentals for {len(tickers)} stocks from Yahoo Finance…"):
            data, failed, clus = _cluster(tickers, tuple(sorted(settings.items())))
    except Exception as e:     # network / Yahoo errors
        if stop_on_error:
            st.error(f"Could not download data from Yahoo Finance: {e}")
            st.stop()
        return None
    if clus is None:
        if stop_on_error:
            st.error("Fewer than 3 of the selected stocks have Yahoo data; add more stocks.")
            st.stop()
        return None
    # the LynchBot settings text needs the k that was actually used
    used = dict(settings, k=clus['k'])
    return Model(data, failed, clus, LynchBot(data, clus, used), used)


def portfolio_prices(period: str = '1y') -> pd.DataFrame | None:
    """Daily closes for the selected stocks (cached hourly); None if Yahoo fails."""
    try:
        return load_prices(tuple(sorted(ss.selected)), period)
    except Exception:
        return None


def quotes(prices: pd.DataFrame | None) -> pd.DataFrame:
    """Last close, 1-day and 1-year change per ticker, from a price table."""
    if prices is None or len(prices) < 2:
        return pd.DataFrame(columns=['last', 'day', 'year'])
    p = prices.ffill()
    return pd.DataFrame({'last': p.iloc[-1], 'day': p.iloc[-1] / p.iloc[-2] - 1,
                         'year': p.iloc[-1] / p.bfill().iloc[0] - 1}).dropna(subset=['last'])


# --------------------------------------------------------------------------- #
# Cross-page actions (call from the main script flow, not from a widget callback)
# --------------------------------------------------------------------------- #
def ask_in_chat(prompt: str):
    """Send a question to the chat page and open it."""
    ss.pending_prompt = prompt
    st.switch_page('views/chat.py')


def open_drill(ticker: str):
    ss.drill_ticker = ticker
    st.switch_page('views/stock.py')


# --------------------------------------------------------------------------- #
# RAG engine + LLMs
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the embedding model and the FAISS index…")
def get_rag(model_name: str) -> RagEngine:
    return RagEngine(model_name)


@st.cache_resource(show_spinner="Loading FLAN-T5 (first time downloads ~1 GB)…")
def _flan() -> FlanT5:
    return FlanT5()


@st.cache_resource(show_spinner=False)
def _groq(key: str, model: str):
    return make_groq(key, model)


def get_llm():
    """The LLM for the selected engine, or None for retrieval only (or Groq without a key)."""
    if ss.engine == 'Groq':
        key = groq_key()
        return _groq(key, ss.groq_model) if key else None
    if ss.engine.startswith('FLAN'):
        return _flan()
    return None


# --------------------------------------------------------------------------- #
# Conversations
# --------------------------------------------------------------------------- #
def save_chat():
    if ss.messages and any(m['role'] == 'user' for m in ss.messages):
        if not ss.chat_id:
            ss.chat_id = hs.new_id()
        hs.save(ss.chat_id, ss.messages)


def new_chat():
    save_chat()
    ss.messages, ss.chat_id = [], None


def open_chat(chat_id: str) -> bool:
    d = hs.load(chat_id)
    if not d:
        return False
    save_chat()
    ss.messages, ss.chat_id = d.get('messages', []), chat_id
    return True


# --------------------------------------------------------------------------- #
# Portfolio helpers
# --------------------------------------------------------------------------- #
_TICKER = re.compile(r'^[A-Z][A-Z0-9.\-]{0,9}$')


def parse_tickers(text: str) -> list[str]:
    """Tickers from free text or a CSV (uses a 'ticker'/'symbol' column when present)."""
    lines = [ln for ln in text.replace('\r', '\n').split('\n') if ln.strip()]
    if lines:
        head = [h.strip().strip('"').lower() for h in re.split(r'[,;\t]', lines[0])]
        for name in ('ticker', 'tickers', 'symbol', 'symbols'):
            if name in head:
                i = head.index(name)
                vals = [re.split(r'[,;\t]', ln)[i].strip().strip('"').upper()
                        for ln in lines[1:] if len(re.split(r'[,;\t]', ln)) > i]
                return list(dict.fromkeys(v for v in vals if _TICKER.match(v)))
    toks = [t.strip().strip('"').upper() for t in re.split(r'[\s,;\t]+', text)]
    return list(dict.fromkeys(t for t in toks if _TICKER.match(t)))


def add_tickers(tickers: list[str]):
    for t in tickers:
        if t not in DOW30 and t not in ss.custom:
            ss.custom.append(t)
    ss.selected = list(dict.fromkeys(ss.selected + tickers))


def set_portfolio(tickers: list[str]):
    for t in tickers:
        if t not in DOW30 and t not in ss.custom:
            ss.custom.append(t)
    ss.selected = list(dict.fromkeys(tickers))


def portfolio_label() -> str:
    sel = ss.selected
    if sorted(sel) == sorted(DOW30):
        return 'Dow 30'
    if set(DOW30) <= set(sel):
        return f'Dow 30 + {len(sel) - 30}'
    return 'Custom'
