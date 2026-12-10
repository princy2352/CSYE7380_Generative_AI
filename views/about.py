"""ℹ️ About & team: how the app works, the stack, who presents what, and the disclaimer."""
from __future__ import annotations

import streamlit as st

import ui
from agenda import SEGMENTS
from rag import BM25_WEIGHT, MIN_SCORE


ui.page_header('About & team')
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
- **Fundamentals:** the notebook's `fin_data_df` with Lynch metrics and a ratio heatmap.
- **Long / Short screen:** K-Means on value and quality, with k chosen by silhouette score.
- **Backtest:** equal-weight Long/Short backtests against DIA/SPY/QQQ, plus an SMA-crossover backtest.

The **How the chat-bot works** page shows the pipeline live and runs the retrieval evaluation.
""")

c1, c2 = st.columns(2)
with c1, ui.card('stack', 'The stack'):
    st.markdown("""
- **UI:** Streamlit multipage app (`st.navigation`), custom light theme
- **RAG:** LangChain (`langchain-core`, `langchain-community` FAISS, `langchain-huggingface`, `langchain-groq`), rank-bm25
- **Models:** sentence-transformers MiniLM, Groq (GPT-OSS 120B default), google/flan-t5-base
- **Data & ML:** yahooquery, pandas, scikit-learn (K-Means, silhouette), Plotly
""")
with c2, ui.card('team', 'Team', 'In presentation order.'):
    st.markdown('\n'.join(f"- **{s['who']}**: {s['title']}" for s in SEGMENTS)
                + '\n\nFinal project: GenAI for trading. Data: Yahoo Finance.')

with ui.card('disclaimer'):
    st.markdown('**Disclaimer:** Nothing produced by this app is investment advice. It is an '
                'educational project. Always do your own research before making investment decisions.')
