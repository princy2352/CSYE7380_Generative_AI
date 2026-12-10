"""🧠 How the chat-bot works (Part I): the RAG pipeline, a live look at retrieval, and the evaluation."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ui
from chat_widgets import picks_performance
from rag import BM25_WEIGHT, EMBED_MODEL, MIN_SCORE, SYSTEM_PROMPT, eval_summary, format_context
from state import get_model, get_rag, ss

PAGE = 'views/how_it_works.py'
KIND = {'book': 'Lynch books', 'qa': 'App guide', 'stock': 'Stock profile', 'ranking': 'Ranking',
        'picks': 'Model picks', 'method': 'Model method', 'compare': 'Comparison',
        'performance': 'Backtest'}
EXAMPLES = ['What is growth at a reasonable price?', 'Tell me about KO',
            'Which stocks have the lowest PEG?', 'How do I bake bread?']

STEPS = [
    ('📚', '1 · Knowledge base',
     "The team's 2,000 Q&amp;A pairs (book, chapter, record ID), 67 app-guide pairs, and live "
     'documents rebuilt from Yahoo data: a profile per stock, rankings, the picks and their backtest.'),
    ('🔢', '2 · Embeddings',
     f"<code>{EMBED_MODEL.split('/')[-1]}</code> turns each question, paraphrase and answer "
     'sentence into 384 numbers. Similar meaning, nearby vectors.'),
    ('🗂️', '3 · Retrieval',
     f'FAISS finds the closest vectors (cosine); BM25 adds {BM25_WEIGHT:g} × a keyword score. '
     "A ticker in the question pins that stock's profile."),
    ('🧠', '4 · Generation',
     'A LangChain LCEL chain (prompt | ChatGroq | parser) answers from the numbered sources only, '
     'cites them as [n] and remembers the last two turns.'),
    ('💬', '5 · Answer',
     f'Streamed into the chat with a Sources panel and live stock cards. Below {MIN_SCORE:.2f} '
     "cosine it says it doesn't know instead of guessing."),
]


@st.cache_data(show_spinner=False)
def run_guide_eval(model_name: str):
    rag = get_rag(model_name)
    return rag.evaluate(bm25_weight=0.0), rag.evaluate(), rag.evaluate_ensemble()


@st.cache_data(show_spinner=False)
def run_book_eval(model_name: str):
    rag = get_rag(model_name)
    return rag.evaluate_book(bm25_weight=0.0), rag.evaluate_book()


def _use_example():
    ss.rag_probe = ss.rag_example


ui.page_header('How the chat-bot works', page=PAGE)
ui.page_head('How the chat-bot works',
             'Part I of the brief: a chat-bot trained on our own data. We use retrieval-augmented '
             'generation (RAG) with LangChain: find the most relevant Q&amp;A pairs first, then let '
             'the LLM answer from those sources only.')

with ui.card('pipeline', 'The pipeline, one question at a time'):
    st.markdown("<div class='flow'><div class='flow-lane purple'><div class='flow-steps tall'>"
                + ''.join(f"<div class='flow-step'><span class='flow-ic'>{ic}</span><b>{t}</b>"
                          f"<span>{d}</span></div>" for ic, t, d in STEPS)
                + "</div></div></div>", unsafe_allow_html=True)

rag = get_rag(ss.embed_model)
model = get_model()
try:
    model.bot.perf = picks_performance(model)      # same live documents as the chat page
except Exception:
    model.bot.perf = None
rag.set_live(model.bot)

with ui.card('inside', "What's inside"):
    ui.stat_tiles([
        ('Team Q&A pairs', f'{rag.n_book:,}', 'accent', '6 topic labels'),
        ('App-guide Q&A', len(rag.kb) - rag.n_book, '', 'ratios, backtests, app'),
        ('Live documents', len(rag.live), '', 'stocks, rankings, picks'),
        ('Vectors in FAISS', f'{rag.n_vectors:,}', '', 'static KB + live docs'),
        ('LLM', 'Groq', '', 'GPT-OSS / Qwen; FLAN-T5 local'),
    ])

with ui.card('probe', 'Try the retriever',
             'Type any question to see the documents the chat-bot would read before answering, '
             'and how each one scored. This is step 3 of the pipeline, without the LLM.'):
    ss.setdefault('rag_probe', EXAMPLES[0])
    st.pills('Examples', EXAMPLES, key='rag_example', on_change=_use_example,
             label_visibility='collapsed')
    q = st.text_input('Question', key='rag_probe', icon=':material/search:',
                      label_visibility='collapsed')
    if q.strip():
        hits, tickers = rag.retrieve(q, ss.top_k)
        rows = [{'#': i, 'Source': KIND.get(h.doc.metadata['kind'], h.doc.metadata['kind']),
                 'Title': h.doc.metadata['title'],
                 'Cosine': h.cosine, 'BM25 boost': h.score - h.cosine, 'Score': h.score,
                 'Pinned': 'ticker' if h.doc.metadata['kind'] in ('stock', 'compare') and h.cosine == 1.0 else ''}
                for i, h in enumerate(hits, 1)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch',
                     column_config={c: st.column_config.ProgressColumn(c, format='%.2f', min_value=0,
                                                                       max_value=1 if c == 'Cosine' else 1.3)
                                    for c in ('Cosine', 'Score')}
                     | {'BM25 boost': st.column_config.NumberColumn(format='%+.2f')})
        best = max((h.cosine for h in hits), default=0)
        if tickers:
            st.caption(f"Tickers found: {', '.join(tickers)}. Their live profiles are pinned to the top.")
        if best < MIN_SCORE:
            st.warning(f'Best cosine is {best:.2f}, under the {MIN_SCORE:.2f} threshold: the chat-bot '
                       "would say it doesn't have that information rather than guess.",
                       icon=':material/block:')
        else:
            st.success(f'Best cosine {best:.2f} ≥ {MIN_SCORE:.2f}: these sources go to the LLM.',
                       icon=':material/check_circle:')
        with st.expander('What the LLM receives (system prompt + numbered sources)'):
            st.markdown('**System prompt**')
            st.code(SYSTEM_PROMPT, language=None, wrap_lines=True)
            st.markdown('**Context**')
            st.code(format_context(hits)[:4000], language=None, wrap_lines=True)

with ui.card('engines', 'Three answer engines',
             'Chosen in the chat header. The retriever is the same for all three.'):
    c1, c2, c3 = st.columns(3)
    for col, (name, what) in zip((c1, c2, c3), (
            ('Groq (default)', 'Hosted LLM (GPT-OSS 120B) through LangChain + Groq. Best answers, '
                               'needs a free API key.'),
            ('FLAN-T5 (local)', 'google/flan-t5-base on this computer. No key, but short answers '
                                'from one passage.'),
            ('Retrieval only', 'Shows the best-matching source as written. Used when the LLM fails.'))):
        col.markdown(f"<div class='engine-box{' on' if ss.engine.split(' ')[0] in name else ''}'>"
                     f"<b>{name}</b><span>{what}</span></div>", unsafe_allow_html=True)

with ui.card('eval', 'Evaluation: held-out test questions',
             'Retrieval quality on questions the index has never seen. Runs on demand (~5 s).'):
    if st.button('Run evaluation', icon=':material/science:', type='primary') or ss.get('eval_ran'):
        ss.eval_ran = True
        with st.spinner('Evaluating…'):
            b_dense, b_hybrid = run_book_eval(ss.embed_model)
            g_dense, g_hybrid, g_ens = run_guide_eval(ss.embed_model)
        st.markdown('**A. Team dataset: 2,000 Q&A pairs from the books.** A stratified 10% '
                    '(200 questions, seed 42) is removed from the index; each one retrieves the '
                    'closest pair from the other 1,800. *Label accuracy* = same topic label; '
                    '*Word F1* = word overlap with the reference answer (same metric as our '
                    'Transformer notebook); *Answer similarity* = MiniLM cosine of the two answers.')
        st.dataframe(pd.DataFrame([
            {'Retriever': n, 'Label accuracy': d['label_correct'].mean(), 'Word F1': d['word_f1'].mean(),
             'Answer similarity': d['answer_similarity'].mean()}
            for n, d in (('FAISS cosine only', b_dense), (f'FAISS + {BM25_WEIGHT} × BM25 (used)', b_hybrid))]),
            hide_index=True, width='stretch',
            column_config={c: st.column_config.NumberColumn(format='%.3f')
                           for c in ('Label accuracy', 'Word F1', 'Answer similarity')})
        by_label = (b_hybrid.groupby('label')[['label_correct', 'word_f1', 'answer_similarity']].mean()
                    .rename(columns={'label_correct': 'Label accuracy', 'word_f1': 'Word F1',
                                     'answer_similarity': 'Answer similarity'}))
        st.caption('Hybrid retriever by topic label (Strategy Development, Timing and Adaptability '
                   'overlap heavily in content):')
        st.dataframe(by_label, width='stretch',
                     column_config={c: st.column_config.NumberColumn(format='%.3f') for c in by_label.columns})

        st.markdown('**B. App guide: 67 curated Q&A on ratios, backtesting and this app.** 50 test '
                    'questions written separately (different wording, not used as paraphrases). '
                    '*hit@1* = right document ranked first, *hit@3* = in the top 3, *MRR* = mean '
                    'reciprocal rank.')
        rows = []
        for n, d in (('FAISS cosine only', g_dense),
                     ('LangChain EnsembleRetriever (BM25 + FAISS, RRF)', g_ens),
                     (f'FAISS + {BM25_WEIGHT} × BM25 (used)', g_hybrid)):
            s = eval_summary(d)
            rows.append({'Retriever': n, 'hit@1': s['hit@1'], 'hit@3': s['hit@3'], 'MRR': s['MRR']})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch',
                     column_config={c: st.column_config.NumberColumn(format='%.2f') for c in ('hit@1', 'hit@3', 'MRR')})
        with st.expander('Per-question results'):
            st.dataframe(g_hybrid, hide_index=True, width='stretch', height=260)
            st.dataframe(b_hybrid[['question', 'label', 'retrieved_label', 'reference',
                                   'retrieved_answer', 'word_f1', 'answer_similarity']],
                         hide_index=True, width='stretch', height=260)
        st.caption('The BM25 weight (0.3) was tuned on test set B, so the hybrid number there is '
                   'slightly optimistic.')

ui.next_up(PAGE)
