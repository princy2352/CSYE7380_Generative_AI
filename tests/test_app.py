"""Headless smoke test: every page renders and the chat answers without exceptions.

Run:  python -m pytest tests -q      (or)      python tests/test_app.py
Needs internet (Yahoo Finance). Uses Groq only if a key is configured, otherwise retrieval only.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('LYNCH_HISTORY_DIR', tempfile.mkdtemp(prefix='lynch_hist_'))  # keep real history clean

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
APP = str(ROOT / 'app.py')
QUESTIONS = ["What was Lynch's first stock?", 'Tell me about KO', 'Compare KO vs PG',
             'Which stocks have the lowest PEG?', 'How much debt does it have?']


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _chat() -> AppTest:
    at = _app()                        # the app opens on the Overview page
    at.switch_page('views/chat.py').run()
    _assert_ok(at)
    return at


def _assert_ok(at: AppTest):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_agenda_covers_every_page():
    """Each page is in exactly one place (a speaker's section or 'More') and exists on disk."""
    import agenda
    placed = agenda.ORDER + agenda.MORE
    assert sorted(placed) == sorted(agenda.PAGES) and len(set(placed)) == len(placed)
    assert all((ROOT / p).exists() for p in agenda.PAGES)
    assert len(agenda.SEGMENTS) == len(agenda.TEAM) == 5
    assert agenda.next_page('views/overview.py') == 'views/chat.py'
    assert agenda.next_page(agenda.ORDER[-1]) is None


def test_pages_render():
    import agenda
    at = _app()
    for page in agenda.PAGES:
        at.switch_page(page).run()
        _assert_ok(at)
    at.switch_page('views/backtests.py').run()
    at.segmented_control(key='bt_mode').set_value('Moving-average crossover').run()
    _assert_ok(at)


def test_chat_answers():
    at = _chat()
    for q in QUESTIONS:
        at.chat_input[0].set_value(q).run()
        _assert_ok(at)
    msgs = at.session_state['messages']
    assert sum(m['role'] == 'assistant' for m in msgs) == len(QUESTIONS)
    assert all(m['content'].strip() for m in msgs)
    # follow-up "it" after "Compare KO vs PG" / "lowest PEG" still answers something
    assert msgs[-1]['hits']


def test_clustering_default_has_real_lists():
    at = _app()
    at.switch_page('views/long_short.py').run()
    _assert_ok(at)
    from lynch_core import DOW30, fetch_data, run_clustering
    data, _ = fetch_data(DOW30)
    c = run_clustering(data, k='auto', space='scores', fill='median', include_valuation=True)
    assert len(c['long']) >= 3 and len(c['short']) >= 3


def test_peg_tie_break():
    """Near-tied clusters are labelled by median PEG; clear winners and huge clusters are not."""
    import pandas as pd
    from lynch_core import label_clusters

    def summary(rows):
        return pd.DataFrame(rows, columns=['lynchScore', 'medianPEG', 'size'])

    # top two 0.01 apart: the lower PEG (cluster 1) is Long, the worst cluster is Short
    long_c, short_c, ties = label_clusters(summary([[57.07, 2.46, 8], [57.08, 1.44, 12], [41.2, 6.7, 10]]))
    assert (long_c, short_c) == (1, 2) and ties[0]['side'] == 'Long'
    # same scores with the PEGs swapped: still decided by PEG, so the result follows PEG
    long_c, _, _ = label_clusters(summary([[57.07, 1.44, 8], [57.08, 2.46, 12], [41.2, 6.7, 10]]))
    assert long_c == 0
    # a clear score winner keeps Long whatever its PEG
    assert label_clusters(summary([[60, 3.0, 10], [50, 1.0, 10], [40, 2.0, 10]]))[:2] == (0, 2)
    # bottom near-tie: the higher PEG is Short
    _, short_c, ties = label_clusters(summary([[70, 1.0, 8], [41, 1.2, 8], [40, 3.0, 7], [40.5, 5.0, 7]]))
    assert short_c == 3 and ties[0]['side'] == 'Short'
    # a cluster holding most of the portfolio is never handed a label on PEG alone
    _, short_c, ties = label_clusters(summary([[80, 0.2, 1], [62, 2.9, 2], [50.1, 2.6, 24], [49.5, 1.4, 3]]))
    assert short_c == 3 and not ties
    # the notebook rule is untouched
    assert label_clusters(summary([[1, 1, 1]] * 4), rule='notebook')[:2] == (3, 2)


def test_chat_cards_and_portfolio_commands():
    """Answers about stocks carry live cards; 'add/remove X' changes the portfolio."""
    at = _chat()
    at.chat_input[0].set_value('add COST to my portfolio').run()
    _assert_ok(at)
    assert 'COST' in at.session_state['selected']
    assert at.session_state['messages'][-1]['engine'] == 'Portfolio action'
    for q, kind in (('Tell me about KO', 'stock'), ('Compare KO vs PG', 'compare'),
                    ('Which stocks should I long?', 'picks')):
        at.chat_input[0].set_value(q).run()
        _assert_ok(at)
        assert at.session_state['messages'][-1]['attach'][0]['type'] == kind, q
    at.chat_input[0].set_value('remove COST from my portfolio').run()
    _assert_ok(at)
    assert 'COST' not in at.session_state['selected']


def test_gallery_questions_route():
    """Every question in the chat's gallery gets the card its category promises."""
    from chat_widgets import _ADD, _REMOVE, _RESET, GALLERY, detect_attachments
    from chatbot import LynchBot
    from lynch_core import DOW30, fetch_data, run_clustering
    data, _ = fetch_data(DOW30)
    bot = LynchBot(data, run_clustering(data, k='auto', space='scores', fill='median',
                                        include_valuation=True), {})
    expect = {'ideas': None, 'stock': 'stock', 'compare': 'compare', 'picks': 'picks',
              'backtest': 'backtest'}
    for g in GALLERY:
        for q in g['questions']:
            if g['key'] == 'portfolio':
                assert any(r.match(q) for r in (_ADD, _REMOVE, _RESET)), q
                continue
            tickers = bot._find_tickers(q)
            kinds = [a['type'] for a in detect_attachments(q, tickers)]
            if g['key'] == 'ideas':
                assert not tickers and not kinds, (q, tickers, kinds)
            elif q != 'Which stocks have the lowest PEG?':      # a ranking: text answer only
                assert kinds and kinds[0] == expect[g['key']], (q, tickers, kinds)


def test_intent_detection_offline():
    from chat_widgets import detect_attachments
    assert detect_attachments('Tell me about KO', ['KO']) == [{'type': 'stock', 'ticker': 'KO'}]
    assert detect_attachments('KO vs PG', ['KO', 'PG'])[0]['type'] == 'compare'
    assert detect_attachments('Which stocks should I short?', [])[0]['type'] == 'picks'
    assert detect_attachments('How did the long picks perform?', [])[0]['type'] == 'backtest'
    assert detect_attachments('What is a tenbagger?', []) == []


def test_lynch_checklist_offline():
    import numpy as np
    import pandas as pd
    from lynch_core import lynch_checklist
    df = pd.DataFrame({
        'peg': [0.8, 2.5], 'earningsGrowth': [0.15, -0.05], 'debtToEquity': [30, 250],
        'netCash': [5e9, -2e10], 'freeCashflow': [3e9, -1e9], 'trailingPE': [15, 40],
        'profitMargins': [0.25, 0.05], 'dividendYield': [0.02, np.nan],
        'lynchCategory': ['Stalwart', 'Turnaround / Cyclical']}, index=['GOOD', 'BAD'])
    good, bad = lynch_checklist(df, 'GOOD'), lynch_checklist(df, 'BAD')
    assert good['passed'] == good['applicable'] == 8 and good['verdict'] == 'Strong Lynch fit'
    assert bad['passed'] == 0 and bad['verdict'] == 'Weak fit'
    assert next(c for c in bad['checks'] if c['name'] == 'Pays a dividend')['status'] == 'na'


if __name__ == '__main__':
    for fn in (test_peg_tie_break, test_intent_detection_offline, test_lynch_checklist_offline,
               test_agenda_covers_every_page, test_gallery_questions_route, test_pages_render,
               test_chat_answers, test_clustering_default_has_real_lists,
               test_chat_cards_and_portfolio_commands):
        fn()
        print('ok', fn.__name__)
