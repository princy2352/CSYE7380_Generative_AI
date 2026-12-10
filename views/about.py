"""ℹ️ About: how the app works, evaluation results, stack, team and disclaimer."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ui
from rag import BM25_WEIGHT, MIN_SCORE, eval_summary
from state import get_rag, ss

TEAM = ['Team member 1', 'Team member 2', 'Team member 3']   # TODO: replace with your names


@st.cache_data(show_spinner=False)
def run_guide_eval(model_name: str):
    rag = get_rag(model_name)
    return rag.evaluate(bm25_weight=0.0), rag.evaluate(), rag.evaluate_ensemble()


@st.cache_data(show_spinner=False)
def run_book_eval(model_name: str):
    rag = get_rag(model_name)
    return rag.evaluate_book(bm25_weight=0.0), rag.evaluate_book()


ui.page_header('About')
ui.page_head('About Lynch Advisor',
             "A GenAI trader's chat-bot for Peter Lynch's investing approach: retrieval-augmented "
             "generation over our team's 2,000 Q&amp;A pairs from <i>One Up on Wall Street</i> and "
             "<i>Beating the Street</i>, plus a K-Means value-quality stock screen and backtests.")

with ui.card('how', 'How it works'):
    st.markdown(f"""
**Part I: RAG chat-bot (LangChain).**

1. **Knowledge base.** Each source becomes a LangChain `Document`:
   - the team's 2,000 labelled Q&A pairs, with book chapter and record ID
   - 67 app-guide Q&A pairs on ratios and backtesting
   - live documents rebuilt from Yahoo data: one profile per stock, a ranking per metric, the current Long/Short picks and the clustering method
2. **Embeddings + vector store.**
   - `HuggingFaceEmbeddings` (`paraphrase-MiniLM-L6-v2`) feed a LangChain `FAISS` store using inner product, i.e. cosine similarity.
   - Each document is indexed as several vectors: its question, its paraphrases, each sentence of the answer (`RecursiveCharacterTextSplitter`) and the full Q+A.
3. **Retrieval.**
   - A custom LangChain `BaseRetriever` ranks documents by cosine + {BM25_WEIGHT} × the normalised BM25 keyword score.
   - Tickers or company names in the question pin that stock's profile; 2+ tickers add a comparison table.
   - Follow-ups ("how much debt does *it* have?") reuse the last ticker.
4. **Generation.**
   - An LCEL chain (`ChatPromptTemplate | ChatGroq | StrOutputParser`) streams the answer, cites sources as [n] and keeps the last two turns as memory.
   - If Groq fails, the app shows the best source instead. Below {MIN_SCORE:.2f} cosine it says it doesn't know rather than guessing.

**Part II: stock analysis, also inside the chat.**
- **Chat:** answers about stocks carry live cards (stock card with sparkline and Lynch checklist score, 1-year comparison, Long/Short lists, a 1-year backtest of the picks), and *add TSLA to my portfolio* changes the portfolio.
- **Portfolio page:** pick your stocks; market-cap treemap and Lynch-category donut.
- **Stock drill:** Lynch's two-minute drill: an 8-point checklist, price trend, percentile radar, peers.
- **Analytics page:**
  - the notebook's `fin_data_df` with Lynch metrics
  - the K-Means Long/Short screen, with k chosen by silhouette score
  - equal-weight Long/Short backtests against DIA/SPY/QQQ, plus an SMA-crossover backtest
""")

with ui.card('inside', "What's inside"):
    rag = get_rag(ss.embed_model)
    ui.stat_tiles([
        ('Team Q&A pairs', f'{rag.n_book:,}', 'accent', '6 topic labels'),
        ('App-guide Q&A', len(rag.kb) - rag.n_book, '', 'ratios, backtests, app'),
        ('Vectors in FAISS', f'{rag.n_vectors:,}', '', 'static KB + live docs'),
        ('LLM', 'Groq', '', 'GPT-OSS / Qwen; FLAN-T5 local'),
        ('Screen', 'K-Means', '', 'value × quality'),
    ])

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

c1, c2 = st.columns(2)
with c1, ui.card('stack', 'The stack'):
    st.markdown("""
- **UI:** Streamlit multipage app (`st.navigation`), custom light theme
- **RAG:** LangChain (`langchain-core`, `langchain-community` FAISS, `langchain-huggingface`, `langchain-groq`), rank-bm25
- **Models:** sentence-transformers MiniLM, Groq (GPT-OSS 120B default), google/flan-t5-base
- **Data & ML:** yahooquery, pandas, scikit-learn (K-Means, silhouette), Plotly
""")
with c2, ui.card('team', 'Team'):
    st.markdown('\n'.join(f'- {n}' for n in TEAM)
                + '\n\nFinal project: GenAI for trading. Data: Yahoo Finance.')

with ui.card('disclaimer'):
    st.markdown('**Disclaimer:** Nothing produced by this app is investment advice. It is an '
                'educational project. Always do your own research before making investment decisions.')
