"""💬 Chat with Lynch: the RAG chat-bot (Part I)."""
from __future__ import annotations

import re

import streamlit as st

import ui
from chat_widgets import (detect_attachments, picks_performance, portfolio_command, pulse_cards,
                          render_attachments, ticker_tape)
from rag import EMBED_MODELS, GROQ_MODELS
from state import (ENGINES, get_llm, get_model, get_rag, groq_key, groq_models, open_drill,
                   parse_tickers, save_chat, set_portfolio, ss)

FEATURES = [
    dict(tint='orange', tag='Ask', icon='📖', title="Ask about Lynch's rules",
         desc='Tenbaggers, the six categories, when to sell.',
         prompt="What are Peter Lynch's six stock categories?"),
    dict(tint='purple', tag='Screen', icon='🎯', title='Long / Short picks',
         desc='K-Means value-quality screen on your portfolio.',
         prompt='Which stocks should I long?'),
    dict(tint='green', tag='Research', icon='🔎', title='Two-minute drill',
         desc='Ratios, Lynch checklist and story for one stock.',
         prompt='Tell me about NVDA'),
    dict(tint='blue', tag='Rank', icon='📊', title='Cheapest vs growth',
         desc='Rank the portfolio by PEG, ROE, margins and more.',
         prompt='Which stocks have the lowest PEG?'),
]
KIND_LABEL = {'book': 'Lynch books', 'qa': 'App guide', 'stock': 'Stock profile',
              'ranking': 'Ranking', 'picks': 'Model picks', 'method': 'Model method',
              'compare': 'Comparison', 'performance': 'Backtest'}


# --------------------------------------------------------------------------- #
# Input handling (callbacks run before the page reruns)
# --------------------------------------------------------------------------- #
def _queue(text: str | None = None, files=None):
    if text and text.strip():
        ss.pending_prompt = text.strip()
    if files:
        ss.pending_files = files


def _on_submit(key: str):
    v = ss.get(key)
    if v is None:
        return
    _queue(getattr(v, 'text', None) if not isinstance(v, str) else v, getattr(v, 'files', None))


def _escape_dollars(text: str) -> str:
    return re.sub(r'(?<!\\)\$', r'\\$', text)   # "$94" would otherwise start LaTeX


def _stream_escaped(chunks):
    for c in chunks:
        yield _escape_dollars(c)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _sources_html(hits: list[dict]) -> str:
    items = []
    for i, h in enumerate(hits, 1):
        meta = ' · '.join(x for x in (KIND_LABEL.get(h['kind'], h['kind']), h.get('label'),
                                      h.get('source'), h['id'] if h['kind'] == 'book' else '') if x)
        items.append(
            f"<li class='src-item'><div class='src-head'><span class='src-title'>[{i}] "
            f"{ui.esc(h['title'])}</span><span class='src-score'>{max(h['cosine'], 0) * 100:.0f}% match"
            f"</span></div><div class='src-meta'>{ui.esc(meta)}</div>"
            f"<div class='src-text'>{ui.esc(h['text'][:320])}{'…' if len(h['text']) > 320 else ''}</div></li>")
    return f"<ol class='src-list'>{''.join(items)}</ol>"


def _head_html(badges: list[str]) -> str:
    b = ''.join(f"<span class='skill-badge'>⚡ {ui.esc(x)}</span>" for x in badges)
    return ("<div class='msg-role'><span class='msg-avatar'>L</span>Lynch Advisor</div>"
            + (f"<div class='skill-badges'>{b}</div>" if b else ''))


def _meta_html(msg: dict) -> str:
    if not msg.get('engine'):
        return ''
    if msg.get('error'):
        return (f"<div class='msg-meta warn'>Answered by: {ui.esc(msg['engine'])}. The LLM failed "
                f"({ui.esc(msg['error'][:140])}), so this is the best-matching source.</div>")
    return f"<div class='msg-meta'>Answered by: {ui.esc(msg['engine'])}</div>"


def render_user(i: int, text: str):
    with st.container(key=f'umsg_{i}'):
        st.markdown(f"<div class='bubble-user'>{ui.esc(text)}</div>", unsafe_allow_html=True)


def render_assistant(i: int, msg: dict, model):
    with st.container(key=f'amsg_{i}'):
        st.markdown(_head_html(msg.get('badges', [])), unsafe_allow_html=True)
        st.markdown(_escape_dollars(msg['content']))
        render_attachments(i, msg.get('attach'), model)
        st.markdown(_meta_html(msg), unsafe_allow_html=True)
        if msg.get('hits'):
            with st.expander(f"Sources ({len(msg['hits'])})", icon=':material/menu_book:'):
                st.markdown(_sources_html(msg['hits']), unsafe_allow_html=True)


def _hit_dict(h) -> dict:
    md = h.doc.metadata
    return dict(title=md['title'], kind=md['kind'], id=md['id'], label=md.get('label', ''),
                source=md.get('source', ''), text=h.doc.page_content[:600],
                score=round(h.score, 3), cosine=round(h.cosine, 3))


def answer(prompt: str, model):
    """Run the RAG chain for `prompt`, streaming into a new assistant bubble."""
    rag = get_rag(ss.embed_model)
    try:
        model.bot.perf = picks_performance(model)     # live 1-year backtest document
    except Exception:
        model.bot.perf = None
    rag.set_live(model.bot)
    history = [m for m in ss.messages[:-1] if m['role'] in ('user', 'assistant')]
    i = len(ss.messages)
    msg = {'role': 'assistant', 'content': '', 'engine': '', 'error': None}
    with st.container(key=f'amsg_{i}'):
        head = st.empty()
        head.markdown(_head_html([]), unsafe_allow_html=True)
        try:
            llm = get_llm()
        except Exception as e:
            llm, msg['error'] = None, f'{type(e).__name__}: {e}'
        with st.spinner('Searching the knowledge base…'):
            r = rag.answer(prompt, llm, ss.top_k, history)
        msg.update(engine=r['engine'], badges=r['badges'], hits=[_hit_dict(h) for h in r['hits']])
        head.markdown(_head_html(msg['badges']), unsafe_allow_html=True)
        if 'stream' in r:
            body = st.empty()
            try:
                with body.container():
                    text = st.write_stream(_stream_escaped(r['stream']))
                msg['content'] = (text if isinstance(text, str) else ''.join(map(str, text))
                                  ).replace('\\$', '$')
                if not msg['content'].strip():
                    raise RuntimeError('the model returned an empty answer')
            except Exception as e:   # network / quota / key errors -> best source instead
                msg.update(content=r['fallback'], engine='Retrieval only',
                           error=f'{type(e).__name__}: {e}')
                body.markdown(_escape_dollars(msg['content']))
        else:
            msg['content'] = r['text']
            st.markdown(_escape_dollars(msg['content']))
        if ss.engine == 'Groq' and not groq_key() and not msg['error']:
            msg['engine'] = 'Retrieval only (no Groq key)'
        msg['attach'] = detect_attachments(prompt, r.get('tickers', []))
        render_attachments(i, msg['attach'], model)
        st.markdown(_meta_html(msg), unsafe_allow_html=True)
        if msg['hits']:
            with st.expander(f"Sources ({len(msg['hits'])})", icon=':material/menu_book:'):
                st.markdown(_sources_html(msg['hits']), unsafe_allow_html=True)
    ss.messages.append(msg)
    first_save = not ss.chat_id
    save_chat()
    if first_save:
        st.rerun()          # so the new chat appears under "Recent chats" in the sidebar


def engine_popover():
    llm_label = {'Groq': f"Groq · {ss.groq_model.split('/')[-1]}",
                 'FLAN-T5 (local)': 'FLAN-T5 · local', 'Retrieval only': 'Retrieval only'}[ss.engine]
    with st.popover(llm_label, icon=':material/neurology:'):
        st.markdown("**Answer engine**")
        st.radio('Engine', ENGINES, key='engine', label_visibility='collapsed',
                 captions=['Hosted LLM via LangChain + Groq (best answers)',
                           'google/flan-t5-base on this computer, no key',
                           'Shows the best-matching document verbatim'])
        if ss.engine == 'Groq':
            key = groq_key()
            if not key:
                st.text_input('Groq API key', type='password', key='groq_key_input',
                              help='Free key at console.groq.com. Or put GROQ_API_KEY in '
                                   '.streamlit/secrets.toml.')
            options = groq_models(key) if key else GROQ_MODELS[:3]
            if ss.groq_model not in options:
                ss.groq_model = options[0]
            st.selectbox('Groq model', options, key='groq_model')
        st.selectbox('Embedding model', EMBED_MODELS, key='embed_model',
                     format_func=lambda m: m.split('/')[-1],
                     help='paraphrase-MiniLM-L6-v2 is the course baseline.')
        st.slider('Documents retrieved (top-k)', 2, 8, key='top_k')


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
ui.page_header('Chat', right=engine_popover)
model = get_model()

files = ss.pop('pending_files', None)
prompt = ss.pop('pending_prompt', None)
if files:
    tickers = []
    for f in files:
        tickers += parse_tickers(f.getvalue().decode('utf-8', errors='ignore'))
    tickers = list(dict.fromkeys(tickers))
    ss.messages.append({'role': 'user', 'content': f"📎 {', '.join(f.name for f in files)}"})
    if len(tickers) >= 3:
        set_portfolio(tickers)
        reply = (f"Portfolio updated from your file: **{len(tickers)} tickers** "
                 f"({', '.join(tickers[:12])}{'…' if len(tickers) > 12 else ''}). "
                 "The dashboard, Long/Short screen and my stock documents now use this list.")
    else:
        reply = ("I couldn't find at least 3 ticker symbols in that file. Upload a CSV with a "
                 "`ticker` or `symbol` column, or a text file like `AAPL, MSFT, KO`.")
    ss.messages.append({'role': 'assistant', 'content': reply, 'engine': 'Portfolio upload'})
    save_chat()
    st.rerun()

if prompt:
    ss.messages.append({'role': 'user', 'content': prompt})
    reply = portfolio_command(prompt, model.bot.names)
    if reply is not None:          # "add TSLA to my portfolio": handled here, not by the LLM
        ss.messages.append({'role': 'assistant', 'content': reply, 'engine': 'Portfolio action',
                            'badges': ['portfolio']})
        save_chat()
        st.rerun()

if not ss.messages:
    # ---------------------------------------------------------------- welcome
    ticker_tape()
    with st.container(key='welcome'):
        st.markdown(
            f"<div class='hero-mark'>{ui.svg('mark.svg')}</div>"
            "<p class='hero-greet'>Hello, Investor</p>"
            "<p class='hero-heading'>Let's make your <span class='grad'>research</span> easier.</p>"
            "<p class='hero-sub'>Ask Peter Lynch about his rules, screen your portfolio, "
            "or get a two-minute drill on any stock.</p>", unsafe_allow_html=True)
        st.chat_input('Ask a question or attach a ticker list…', key='welcome_box',
                      accept_file=True, file_type=['csv', 'txt'],
                      on_submit=_on_submit, args=('welcome_box',))
    st.space('medium')
    for col, f in zip(st.columns(4, gap='small'), FEATURES):
        with col, st.container(key=f"feat_{f['tint']}"):
            st.markdown(f"<div class='feat-top'><span class='feat-icon'>{f['icon']}</span>"
                        f"<span class='feat-tag'>{f['tag']}</span></div>"
                        f"<p class='feat-title'>{f['title']}</p><p class='feat-desc'>{f['desc']}</p>",
                        unsafe_allow_html=True)
            st.button(f['title'], key=f"featbtn_{f['tint']}", on_click=_queue, args=(f['prompt'],))
    st.markdown("<p class='pulse-head'>Today in your portfolio</p>", unsafe_allow_html=True)
    cards = pulse_cards(model)
    for col, c in zip(st.columns(len(cards) or 1, gap='small'), cards):
        with col, st.container(key=f"pulse_{c['key']}"):
            st.markdown(f"<span class='pulse-tag'>{ui.esc(c['tag'])}</span>"
                        f"<p class='pulse-big'>{ui.esc(c['big'])}</p>"
                        f"<p class='pulse-sub'>{ui.esc(c['sub'])}</p>", unsafe_allow_html=True)
            if st.button(c['tag'], key=f"pulsebtn_{c['key']}"):
                open_drill(c['ticker'])
    st.markdown("<p style='text-align:center;color:#8F8F97;font-size:12px;margin-top:18px'>"
                f"{len(model.data)} stocks loaded · answers cite the team's 2,000 Lynch Q&amp;A pairs "
                "· educational use only, not investment advice</p>", unsafe_allow_html=True)
else:
    # ---------------------------------------------------------------- conversation
    st.chat_input('Ask a follow-up, or attach a ticker list…', key='chat_box', accept_file=True,
                  file_type=['csv', 'txt'], on_submit=_on_submit, args=('chat_box',))
    pending = prompt is not None
    shown = ss.messages[:-1] if pending else ss.messages
    for i, m in enumerate(shown):
        if m['role'] == 'user':
            render_user(i, m['content'])
        else:
            render_assistant(i, m, model)
    if pending:
        render_user(len(ss.messages) - 1, prompt)
        answer(prompt, model)
