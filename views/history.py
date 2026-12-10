"""🕘 History: saved conversations."""
from __future__ import annotations

from datetime import datetime

import streamlit as st

import history_store as hs
import ui
from state import open_chat, ss


def _when(iso: str) -> str:
    try:
        d = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return ''
    return d.strftime('%H:%M') if hs.bucket(iso) == 'Today' else d.strftime('%d %b %Y, %H:%M')


ui.page_header('History')
ui.page_head('Conversation history', 'Every chat is saved on this computer (data/history/). '
             'Open one to continue where you left off.')

query = st.text_input('Search', placeholder='Search conversations…', icon=':material/search:',
                      label_visibility='collapsed', key='hist_search')
chats = hs.list_chats(query)
if not chats:
    with ui.card('hist_empty'):
        st.markdown('No conversations match.' if query else
                    'No conversations yet. Start one on the **Chat** page.')
for group, items in hs.grouped(chats):
    st.markdown(f"<div class='h-group'>{group}</div>", unsafe_allow_html=True)
    for c in items:
        with st.container(key=f"hrow_{c['id']}", horizontal=True, vertical_alignment='center'):
            current = ' · <b>open now</b>' if c['id'] == ss.get('chat_id') else ''
            st.markdown(f"<div class='h-title'>{ui.esc(c['title'])}</div>"
                        f"<div class='h-meta'>{_when(c['updatedAt'])} · {c['questions']} "
                        f"question{'s' if c['questions'] != 1 else ''}{current}</div>",
                        unsafe_allow_html=True)
            st.space('stretch')
            if st.button('Open', key=f"open_{c['id']}", icon=':material/chat:'):
                if open_chat(c['id']):
                    st.switch_page('views/chat.py')
            if st.button('', key=f"del_{c['id']}", icon=':material/delete:', help='Delete'):
                hs.delete(c['id'])
                if ss.get('chat_id') == c['id']:
                    ss.messages, ss.chat_id = [], None
                st.rerun()
