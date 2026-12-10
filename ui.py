"""Shared UI pieces: theme CSS, page header, cards, stat tiles, chips and the Plotly theme."""
from __future__ import annotations

import html
from contextlib import contextmanager
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ASSETS = Path(__file__).parent / 'assets'
SIGNAL_COLORS = {'Long': '#2F9E56', 'Short': '#D14444', 'Neutral': '#9AA0A6'}
ACCENT = '#FF5832'

# --------------------------------------------------------------------------- #
# Plotly theme matching the app (white, Inter, orange accent, light grid)
# --------------------------------------------------------------------------- #
pio.templates['lynch'] = go.layout.Template(layout=dict(
    font=dict(family='Inter, -apple-system, Segoe UI, sans-serif', size=12, color='#0B0B0D'),
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    colorway=[ACCENT, '#2F9E56', '#D14444', '#6C5CE7', '#3B82C4', '#E08A2C', '#8F8F97'],
    xaxis=dict(gridcolor='#F0F0F2', zerolinecolor='#E6E6E8', linecolor='#E6E6E8',
               tickfont=dict(color='#5F5F66')),
    yaxis=dict(gridcolor='#F0F0F2', zerolinecolor='#E6E6E8', linecolor='#E6E6E8',
               tickfont=dict(color='#5F5F66')),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=12)),
    hoverlabel=dict(bgcolor='#FFFFFF', bordercolor='#E6E6E8', font=dict(color='#0B0B0D')),
    margin=dict(l=10, r=10, t=30, b=10),
))
pio.templates.default = 'plotly_white+lynch'


def chart(fig, key: str | None = None):
    st.plotly_chart(fig, theme=None, width='stretch', key=key,
                    config={'displayModeBar': False, 'displaylogo': False})


# --------------------------------------------------------------------------- #
# CSS + layout helpers
# --------------------------------------------------------------------------- #
def _css() -> str:
    return (ASSETS / 'style.css').read_text(encoding='utf-8')   # small file, read every run


def inject_css():
    st.html(f"<style>{_css()}</style>")


@st.cache_data(show_spinner=False)
def svg(name: str) -> str:
    return (ASSETS / name).read_text(encoding='utf-8')


def esc(s) -> str:
    return html.escape(str(s))


def _segment_tag(page: str | None) -> str:
    """Speaker tag next to the page title: their initials, the section topic and their name."""
    from agenda import initials, segment_of
    s = segment_of(page) if page else None
    if not s:
        return ''
    return (f"<span class='seg-tag {s['tint']}'><span class='seg-av'>{initials(s['who'])}</span>"
            f"{esc(s['title'])}<span class='seg-who'>{esc(s['who'])}</span></span>")


def page_header(title: str, right=None, page: str | None = None):
    """Top bar: page title (+ speaker tag) on the left, optional controls + '＋ New Chat' on the right."""
    from state import new_chat
    with st.container(horizontal=True, key='page_header', vertical_alignment='center'):
        st.markdown(f"<p class='page-title'>{esc(title.upper())}{_segment_tag(page)}</p>",
                    unsafe_allow_html=True)
        st.space('stretch')
        if right:
            right()
        if st.button('New Chat', icon=':material/add:', key='new_chat'):
            new_chat()
            st.switch_page('views/chat.py')


def page_head(title: str, intro: str = ''):
    st.markdown(f"<div class='page-head'><h1>{esc(title)}</h1>"
                + (f"<p>{intro}</p>" if intro else '') + "</div>", unsafe_allow_html=True)


def model_page(title: str, heading: str, intro: str, page: str):
    """Header for the pages built on the clustered market data; returns the model."""
    from state import get_model
    page_header(title, page=page)
    page_head(heading, intro)
    model = get_model()
    if model.failed:
        st.warning(f"No Yahoo data for: {', '.join(model.failed)}. They are left out of the analysis.",
                   icon=':material/warning:')
    return model


def next_up(page: str):
    """Hand-off card at the bottom of a page: the next page of the walkthrough and who presents it."""
    from agenda import PAGES, initials, next_page, segment_of
    nxt = next_page(page)
    if not nxt:
        target, label = 'views/overview.py', 'Back to the overview'
        line = ("<span class='next-k'>End of the walkthrough</span>"
                "<span class='next-t'>Thank you. Questions?</span>")
        av = ''
    else:
        target, label = nxt, f'Open {PAGES[nxt][0]}'
        here, there = segment_of(page), segment_of(nxt)
        if here is there:
            line = (f"<span class='next-k'>Next</span>"
                    f"<span class='next-t'>{esc(PAGES[nxt][0])}</span>")
            av = ''
        else:
            line = (f"<span class='next-k'>Up next · {esc(there['who'])}</span>"
                    f"<span class='next-t'>{esc(there['title'])}</span>")
            av = f"<span class='next-av {there['tint']}'>{initials(there['who'])}</span>"
    with st.container(key='next_up', horizontal=True, vertical_alignment='center'):
        st.markdown(f"<div class='next-line'>{av}<div>{line}</div></div>", unsafe_allow_html=True)
        st.space('stretch')
        if st.button(label, icon=':material/arrow_forward:', key='next_up_btn', type='primary'):
            st.switch_page(target)


@contextmanager
def card(name: str, title: str = '', sub: str = ''):
    with st.container(key=f'card_{name}'):
        if title:
            st.markdown(f"<p class='card-h'>{esc(title)}</p>"
                        + (f"<p class='card-sub'>{sub}</p>" if sub else ''), unsafe_allow_html=True)
        yield


def stat_tiles(items: list[tuple]):
    """items: (label, value, tone='', note='') with tone in '', 'good', 'bad', 'accent'."""
    tiles = []
    for it in items:
        label, value = it[0], it[1]
        tone = it[2] if len(it) > 2 else ''
        note = it[3] if len(it) > 3 else ''
        tiles.append(f"<div class='stat-tile'><span class='stat-label'>{esc(label)}</span>"
                     f"<span class='stat-value {tone}'>{esc(value)}</span>"
                     + (f"<span class='stat-note'>{esc(note)}</span>" if note else '') + "</div>")
    st.markdown(f"<div class='stats-grid'>{''.join(tiles)}</div>", unsafe_allow_html=True)


def chips(tickers, kind: str = ''):
    if not tickers:
        st.markdown("<span class='chip'>none</span>", unsafe_allow_html=True)
        return
    st.markdown("<div class='chips'>" + ''.join(f"<span class='chip {kind}'>{esc(t)}</span>"
                                                 for t in tickers) + "</div>",
                unsafe_allow_html=True)


def tone(v, good_if_positive: bool = True) -> str:
    try:
        if v != v:   # NaN
            return ''
        return 'good' if (v > 0) == good_if_positive else 'bad'
    except TypeError:
        return ''


def segmented(options: list[str], key: str, default: str | None = None) -> str:
    with st.container(key='seg_wrap'):
        if key not in st.session_state:
            st.session_state[key] = default or options[0]
        val = st.segmented_control('View', options, key=key, label_visibility='collapsed',
                                   required=True)
    return val or options[0]
