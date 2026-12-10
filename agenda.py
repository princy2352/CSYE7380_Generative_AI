"""The presentation plan: the app's pages, grouped into one section per team member.

The sidebar sections, the Overview's team outline, the speaker tag in each page header and the
"Up next" card at the bottom of each page all read from here, so the order is set in one place.
"""
from __future__ import annotations

# path: (title in the sidebar, icon)
PAGES = {
    'views/overview.py': ('Overview', ':material/home:'),
    'views/chat.py': ('Chat with Lynch', ':material/chat_bubble:'),
    'views/how_it_works.py': ('How the chat-bot works', ':material/hub:'),
    'views/portfolio.py': ('Portfolio', ':material/folder_open:'),
    'views/fundamentals.py': ('Fundamentals', ':material/table_chart:'),
    'views/long_short.py': ('Long / Short screen', ':material/scatter_plot:'),
    'views/backtests.py': ('Backtest', ':material/show_chart:'),
    'views/stock.py': ('Stock drill', ':material/query_stats:'),
    'views/history.py': ('History', ':material/history:'),
    'views/about.py': ('About & team', ':material/info:'),
}

# One section per speaker, in speaking order.
SEGMENTS = [
    dict(who='Priyesh Modi', title='Overview', part='The project', tint='purple',
         pages=['views/overview.py'],
         blurb='What we built and how each part of the brief is met, how Part I and Part II fit '
               'together, and who presents what.'),
    dict(who='Princy Patel', title='The chat-bot', part='Part I · RAG chat-bot', tint='orange',
         pages=['views/chat.py', 'views/how_it_works.py'],
         blurb='The chat-bot live, with the questions it answers and the cards it shows, then how '
               'it works: the RAG pipeline, the retriever and the evaluation.'),
    dict(who='Prajwal Prakash', title='Stocks & fundamentals', part='Part II · select stocks',
         tint='green', pages=['views/portfolio.py', 'views/fundamentals.py'],
         blurb="Choosing the stocks (Dow 30 by default), then their fundamentals: the notebook's "
               'fin_data_df, Lynch metrics and the ratio heatmap.'),
    dict(who='Rajatkumar Puli', title='Long / Short strategy', part='Part II · strategy', tint='blue',
         pages=['views/long_short.py'],
         blurb='K-Means on value and quality scores, k chosen by silhouette, the PEG tie-break '
               'and the notebook vs improved settings.'),
    dict(who='Jingyao Yuan', title='Backtest & stock drill', part='Part II · backtest', tint='teal',
         pages=['views/backtests.py', 'views/stock.py'],
         blurb='The Long and Short picks against the Dow, then a two-minute drill and Lynch '
               'checklist on one stock.'),
]
TEAM = [s['who'] for s in SEGMENTS]

MORE = ['views/history.py', 'views/about.py']
ORDER = [p for s in SEGMENTS for p in s['pages']]       # the walkthrough, page by page


def initials(name: str) -> str:
    return ''.join(w[0] for w in name.split()[:2]).upper()


def segment_of(page: str) -> dict | None:
    return next((s for s in SEGMENTS if page in s['pages']), None)


def next_page(page: str) -> str | None:
    i = ORDER.index(page) if page in ORDER else -1
    return ORDER[i + 1] if 0 <= i < len(ORDER) - 1 else None


def section_label(s: dict) -> str:
    """Sidebar section header: the topic, short enough to fit on one line."""
    return s['title']
