"""The Peter Lynch Approach: RAG chat-bot + stock screen + backtests.

Run:  streamlit run app.py
"""
from __future__ import annotations

import warnings

import streamlit as st

warnings.filterwarnings('ignore', category=DeprecationWarning)

st.set_page_config(page_title='Lynch Advisor · The Peter Lynch Approach', page_icon='assets/mark.svg',
                   layout='wide', initial_sidebar_state='expanded')

import agenda  # noqa: E402
import history_store as hs  # noqa: E402
import ui  # noqa: E402
from state import init_state, open_chat, portfolio_label, ss  # noqa: E402

init_state()
ui.inject_css()
st.logo('assets/logo.svg', size='large', icon_image='assets/mark.svg')

def _page(path: str) -> st.Page:
    title, icon = agenda.PAGES[path]
    return st.Page(path, title=title, icon=icon, default=path == agenda.ORDER[0])


# Sidebar sections follow the presentation: one section per presenter, then "More".
NAV = {agenda.section_label(s): [_page(p) for p in s['pages']] for s in agenda.SEGMENTS}
NAV['More'] = [_page(p) for p in agenda.MORE]
page = st.navigation(NAV, position='sidebar', expanded=True)

# --------------------------------------------------------------------------- #
# Sidebar below the navigation: search + recent chats + portfolio summary
# --------------------------------------------------------------------------- #
with st.sidebar:
    query = st.text_input('Search chats', placeholder='Search chats…', key='sb_search',
                          label_visibility='collapsed', icon=':material/search:')
    chats = hs.list_chats(query)
    st.markdown("<div class='sb-label'>Recent chats</div>", unsafe_allow_html=True)
    with st.container(key='sb_history'):
        if not chats:
            st.markdown("<div class='sb-date' style='font-style:italic;font-weight:500'>"
                        + ('No matches' if query else 'No conversations yet') + "</div>",
                        unsafe_allow_html=True)
        left = 5                                     # keep the sidebar short; History has the rest
        for group, items in hs.grouped(chats):
            if left <= 0:
                break
            st.markdown(f"<div class='sb-date'>{group}</div>", unsafe_allow_html=True)
            for c in items[:left]:
                left -= 1
                if st.button(c['title'], key=f"hist_{c['id']}", width='stretch'):
                    if open_chat(c['id']):
                        st.switch_page('views/chat.py')
    st.space('small')
    n = len(ss.selected)
    st.markdown(f"<div class='sb-portfolio'>Portfolio: <b>{portfolio_label()}</b> · {n} stocks<br>"
                "Data: Yahoo Finance · refreshed hourly</div>", unsafe_allow_html=True)
    if st.button('Refresh market data', icon=':material/refresh:', width='stretch', type='tertiary'):
        from state import _cluster, load_fundamentals, load_prices
        for fn in (load_fundamentals, _cluster, load_prices):
            fn.clear()
        st.toast('Market data will be downloaded again.', icon=':material/refresh:')

page.run()
