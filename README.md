# Lynch Advisor: The Peter Lynch Approach (GenAI Trader's Chat-Bot)

A Streamlit app with two parts:

- **Part I: a RAG chat-bot** that answers questions about Peter Lynch's investing approach and
  the stocks in your portfolio. It is built with LangChain, FAISS and Groq.
- **Part II: stock analysis.** You pick the stocks, view their fundamentals, get a K-Means
  Long/Short screen and backtest it.

Educational project, not investment advice.

## Quick start

Needs Python 3.10 or newer (tested on 3.12) and an internet connection (Yahoo Finance, Groq).

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your Groq key into it
streamlit run app.py
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then paste your Groq key into it
streamlit run app.py
```

The app opens at http://localhost:8501. If that port is busy, run `streamlit run app.py --server.port 8502`.

**First start.** The embedding model (about 90 MB) is downloaded and the FAISS index is built once,
which takes about 10 seconds. The index is saved in `knowledge/.index/` and reused after that. The
FLAN-T5 engine downloads `google/flan-t5-base` (about 1 GB) the first time you choose it.

### Groq API key
Get a free key at [console.groq.com](https://console.groq.com) and do one of the following:
- put it in `.streamlit/secrets.toml` as `GROQ_API_KEY = "gsk_..."` (this file is git-ignored);
- set the `GROQ_API_KEY` environment variable before starting; or
- paste it into the engine menu at the top right of the Chat page. It is then kept for that
  browser session only.

The key is never written into the code. Without a key the app starts on the local FLAN-T5 engine.

## Pages
The sidebar is grouped by speaker (see [Presenting](#presenting)).

| Page | What it does |
|---|---|
| **Overview** | Opening page. A hero with the key numbers, every requirement of the brief next to the feature and page that meets it, a two-lane diagram of how Part I and Part II fit together, and the team, each with their topic and pages. |
| **Chat with Lynch** | The RAG chat-bot. The welcome screen has a live ticker tape of your stocks, a **question gallery** (six cards: Lynch's ideas, one stock, compare & rank, Long/Short picks, backtest, portfolio commands; click a question to ask it) and three "today in your portfolio" cards (top Long pick, cheapest PEG, today's movers). Under a conversation the same questions sit in a *Questions to try* panel. Every answer has a coloured badge naming its source type, live cards for the stocks it mentions (see below) and a *Sources* panel with the retrieved documents and their scores. The engine menu (top right) picks the engine, the Groq model, the embedding model and top-k. |
| **How the chat-bot works** | Part I explained: the five-step RAG pipeline, what is in the index, **Try the retriever** (type a question and see the documents the chat-bot would read, with cosine, BM25 boost and final score, the 0.30 threshold and the exact prompt the LLM receives), the three answer engines and the retrieval evaluation (*Run evaluation*). |
| **Portfolio** | The Dow 30 is the default. Add any Yahoo ticker, remove stocks, upload a CSV/TXT list, or *Reset to Dow 30*. A market-cap treemap coloured by K-Means signal and a donut of Lynch's categories summarise the portfolio. |
| **Fundamentals** | Ratio table, CSV download, a percentile heatmap of ten key ratios, a ratio bar chart, glossary and the raw notebook `fin_data_df`. |
| **Long / Short screen** | The K-Means screen: value-quality scatter, Long and Short lists, cluster profiles, silhouette by k, the PEG tie-break note and *Model settings*. |
| **Backtest** | The Lynch Long/Short portfolios against DIA/SPY/QQQ, and an SMA crossover on one stock. |
| **Stock drill** | Lynch's "two-minute drill" for one stock: signal, category and a score ring; price with 50/200-day averages; an 8-point **Lynch checklist** (PEG, earnings growth, debt, net cash, free cash flow, P/E and margin vs the portfolio, dividend for slow growers and stalwarts) with pass / warn / fail; a percentile radar against the portfolio; key numbers; same-cluster peers; and buttons that ask the chat-bot about the stock. |
| **History** | Every chat is saved in `data/history/` on this computer, and you can search, reopen or delete it. The sidebar also lists the five most recent chats. |
| **About & team** | Under *More*, not part of the walkthrough: how the app works in writing, the tech stack, the team and the disclaimer. |

## Presenting
The sidebar is grouped into one section per speaker. Each page header shows the speaker's name
and topic, and an **Up next** card at the bottom of each page hands over to the next page.

| Speaker | Topic | Pages | What to show |
|---|---|---|---|
| Priyesh Modi | Overview | Overview | The brief and how we met it, how Part I and Part II fit together, the team |
| Princy Patel | The chat-bot | Chat with Lynch, How the chat-bot works | The question gallery live (one question from each card), then the RAG pipeline, *Try the retriever*, the three engines and *Run evaluation* |
| Prajwal Prakash | Stocks & fundamentals | Portfolio, Fundamentals | The Dow 30 default, adding/removing stocks, treemap and categories, then the ratio table and heatmap |
| Rajatkumar Puli | Long / Short strategy | Long / Short screen | The value-quality scatter, auto-k by silhouette, the PEG tie-break, notebook vs improved *Model settings* |
| Jingyao Yuan | Backtest & stock drill | Backtest, Stock drill | Long vs Short vs DIA and the SMA contrast, then a two-minute drill and Lynch checklist on one stock |

Names, topics and the page order live in `SEGMENTS` in `agenda.py`.

## Part II inside the chat
The guidelines ask to integrate the investment strategies into the chat-bot UI, so answers carry
live cards next to the RAG text (`chat_widgets.py`):

| You ask | The answer also shows |
|---|---|
| about one stock (*Tell me about KO*, *How much debt does it have?*) | a stock card: price, today and 1-year change, PEG, P/E, Lynch checklist score, a 1-year sparkline and a *Drill* button |
| about 2-4 stocks (*Compare KO vs PG*) | their 1-year performance, rebased to 100 |
| for picks (*Which stocks should I long?*) | the current Long / Short lists and a link to the screen |
| about performance (*How did the long picks perform?*) | a 1-year backtest of Long vs Short vs DIA; the same numbers are a live document, so the LLM's text and the chart agree |
| *add TSLA and COST to my portfolio*, *remove BA from my portfolio*, *reset my portfolio* | the portfolio changes directly (handled by code, not the LLM) and every page re-runs on the new list |

## Part I: RAG chat-bot (LangChain)
```
question ─► HuggingFaceEmbeddings (paraphrase-MiniLM-L6-v2) ─► FAISS (inner product = cosine) ─┐
         ├► BM25 keyword score (rank_bm25) ─────────────────────────────────────────────────┼► LynchRetriever: top-k Documents
         └► ticker / company-name match ─► pin that stock's profile ─────────────────────────┘
top-k Documents ─► ChatPromptTemplate │ ChatGroq │ StrOutputParser ─► streamed answer with [n] citations
```

**Knowledge base** (all LangChain `Document`s, about 2,100 documents and 4,500+ vectors with the Dow 30):
- **2,000 team Q&A pairs** (`knowledge/Peter_Lynch_2000_QA.csv`) from *One Up on Wall Street* and
  *Beating the Street*. There are 6 labels: Personal Life, Strategy Development, Timing, Risk
  Management, Adaptability and Psychology. Each answer shows its label, book chapter and record ID
  (e.g. `PL-0023`).
- **67 app-guide Q&A pairs** (`knowledge/lynch_qa.json`) on financial ratios, backtesting terms
  and how the app works.
- **Live documents** rebuilt from Yahoo data whenever the portfolio or model settings change:
  - one profile per stock
  - a ranking per metric (PEG, P/E, dividend yield, ROE, margins, growth, debt, FCF and others)
  - the current Long/Short picks and the clustering method

**Vector store.** The store is LangChain's `FAISS` with `DistanceStrategy.MAX_INNER_PRODUCT` over
normalised embeddings, which makes the score cosine similarity. It is saved with `save_local` and
loaded with `load_local`, keyed by a hash of the data and the model.

Each document is indexed as several vectors:
- **Team pairs:** the question, and the question + answer.
- **App-guide pairs:**
  - the question and its paraphrases
  - each sentence of the answer, split with `RecursiveCharacterTextSplitter`
  - the full Q+A

A document scores the best of its vectors.

**Retrieval.** `LynchRetriever` is a custom LangChain `BaseRetriever`. It scores each document as
cosine + 0.3 × the normalised BM25 keyword score. A ticker or company name in the question
(*apple*, *KO*) pins that stock's profile. Two or more tickers add a comparison table. Follow-ups
such as *"How much debt does it have?"* reuse the last ticker.

**Generation.** An LCEL chain does the generation. It is told to answer only from the retrieved
context and to cite sources as [n]. It keeps the last two turns as memory.

| Engine | Model | Notes |
|---|---|---|
| **Groq** (default) | `openai/gpt-oss-120b` (default), `qwen/qwen3.8-27b`, `openai/gpt-oss-20b` | Best answers, streamed, under 1 s. The list shows the chat models your key can use. Groq has retired its Llama 3 chat models; they reappear in the list if Groq offers them again. |
| **FLAN-T5 (local)** | `google/flan-t5-base` via a small LangChain `LLM` wrapper | Runs offline once downloaded. Gives short, mostly extractive answers, so answers under 8 words have their source passage quoted below. |
| **Retrieval only** | none | Shows the best-matching document word for word, with exact numbers. |

If Groq fails (network or quota), the app shows the best-matching source and says so. If no
document reaches a cosine similarity of 0.30, it says it doesn't know rather than guessing.

### Evaluation (How the chat-bot works → *Run evaluation*)
*A. Team dataset.* A stratified 10% of the pairs (200 questions, seed 42) is held out of the
index. Each held-out question retrieves the closest pair from the other 1,800, so the score
measures answers to questions the index has not seen.

| Retriever | Label accuracy | Word F1 | Answer similarity |
|---|---|---|---|
| FAISS cosine only | 0.400 | 0.130 | 0.374 |
| FAISS cosine + 0.3 × BM25 (used) | **0.415** | **0.139** | **0.384** |

Word F1 uses the team's from-scratch Transformer notebook's definition. That notebook scored 0.139
on its own 60-question split of the 600-pair data, so the two numbers are only roughly comparable.
The labels Strategy Development, Timing and Adaptability overlap a lot, and label accuracy is
lowest on those.

*B. App guide.* 50 held-out questions, written separately, scored against the 67 app-guide pairs.

| Retriever | hit@1 | hit@3 | MRR |
|---|---|---|---|
| FAISS cosine only | 0.66 | 0.78 | 0.746 |
| LangChain `EnsembleRetriever` (FAISS + BM25, reciprocal rank fusion) | 0.72 | 0.90 | 0.819 |
| FAISS cosine + 0.3 × BM25 (used) | **0.82** | **0.92** | **0.879** |

The BM25 weight was tuned on this same set, so the hybrid number is slightly optimistic.

## Part II: stock selection, fundamentals and backtesting
- **Fundamentals.** Yahoo Finance data (`yahooquery`) gives the notebook's `fin_data_df`. Lynch
  metrics are added to it: P/E, PEG, dividend-adjusted PEG, FCF yield, net cash and Lynch category.
- **Long / Short.** The K-Means screen. See *Clustering* below.
- **Backtest.**
  - *Lynch portfolio:* equal-weight Long, Short, Long − Short and all selected stocks, compared
    with DIA, SPY or QQQ. Rebalancing is daily, monthly, quarterly or buy & hold. It shows growth
    of $10,000, total return, CAGR, volatility, Sharpe ratio, max drawdown and per-stock returns.
    Because the picks use today's fundamentals, this has look-ahead bias: it illustrates the
    method and doesn't prove it works.
  - *SMA crossover:* any stock, with adjustable fast/slow windows and trading cost. Signals trade
    the next day, so there is no look-ahead.

## Clustering
Long / Short screen → *Model settings* offers two presets.

**Original notebook** reproduces the assignment code:
- NaN filled with 0
- the `financial_data` features, with debt-to-equity inverted
- `MinMaxScaler`
- `KMeans(n_clusters=4, random_state=100)`
- cluster 3 = Long, cluster 2 = Short

With the Dow 30 this gives only 2 Long stocks (GS, JPM). It also mislabels the mega-cap tech
stocks as Short, because their cash piles dominate the scaling.

**Improved** (the default) fixes the notebook's problems:
- **Meaningful axes.** It clusters on a *Value score* (earnings yield, 1/PEG, dividend yield, FCF
  yield) and a *Quality score* (ROE, ROA, margins, growth, current ratio, equity-to-debt). Both
  are built from percentile ranks, so outliers can't dominate. The notebook instead plotted
  totalCash against totalCashPerShare.
- **Stable labels.** The cluster with the best average Value + Quality is Long and the worst is
  Short. The notebook's hard-coded cluster IDs break whenever the portfolio changes.
- **PEG tie-break.** If two clusters' average scores are less than 2 points apart, a small data
  refresh could swap the whole list. So Lynch's own yardstick decides: the cluster with the lower
  median PEG is Long, and at the bottom the higher median PEG is Short. Both clusters must hold
  at most half the stocks for this to apply. The page and the chat-bot say when PEG decided.
- **Missing values** are filled with the column median, not 0.
- **k is chosen automatically.** The app picks the best silhouette score for k = 3…6, among the
  values of k that give at least 3 Long and 3 Short stocks. The page shows the score for every k.

With the Dow 30 this gives k = 3: 12 Long, 10 Short and 8 Neutral. The top two clusters are
tied on score (about 57 each), so median PEG decided: 1.44 for the 12 cheaper stocks vs 2.46 for
the 8 pricier, higher-quality ones. You can also choose k yourself,
cluster on all fundamentals, or switch back to the notebook's rule.

## Files
| File | Content |
|---|---|
| `app.py` | Entry point: page config, theme CSS, logo, sidebar (chat search, recent chats, portfolio summary) and navigation |
| `agenda.py` | The presentation plan: speakers, their topics and pages, page order, sidebar sections |
| `views/` | One file per page: `overview.py`, `chat.py`, `how_it_works.py`, `portfolio.py`, `fundamentals.py`, `long_short.py`, `backtests.py`, `stock.py` (Stock drill), `history.py`, `about.py` |
| `chat_widgets.py` | Live cards in chat answers, portfolio commands, the question gallery, ticker tape and "today in your portfolio" cards |
| `ui.py` | Shared UI pieces: page header with speaker tag, *Up next* card, cards, stat tiles, chips, Plotly theme |
| `state.py` | Session defaults, cached data loading, clustering, RAG engine and LLM selection |
| `rag.py` | LangChain RAG: documents, embeddings, FAISS store, `LynchRetriever`, Groq / FLAN-T5, prompts, evaluation |
| `lynch_core.py` | Yahoo fundamentals, Lynch metrics, the Lynch checklist, K-Means clustering with auto-k and the PEG tie-break |
| `backtest.py` | Price history, portfolio backtest, SMA crossover, performance metrics |
| `history_store.py` | Saves chats as JSON in `data/history/` |
| `chatbot.py` | The original rule-based bot, now used only to format stock profiles |
| `assets/` | `style.css` (theme), `logo.svg`, `mark.svg` |
| `.streamlit/config.toml` | Streamlit theme: colours, Inter font, sizes |
| `.streamlit/secrets.toml.example` | Template for your Groq key |
| `knowledge/` | Team dataset (`Peter_Lynch_2000_QA.csv`, `Peter_Lynch_2000_Source_Index.csv`), app guide (`lynch_qa.json`), test questions (`eval_questions.json`) |
| `tests/test_app.py` | Headless smoke test: every page renders, the chat answers, clustering gives non-empty lists, chat cards and portfolio commands work, every gallery question gets its card, the agenda covers every page; plus offline tests of the PEG tie-break and the Lynch checklist |
| `PeterLynch_Assignment.ipynb` | The original assignment notebook |

## Tests
```bash
python tests/test_app.py
```
This runs every page and five chat questions headlessly, using Streamlit's `AppTest`. It needs
internet access. It uses Groq if a key is configured and the retrieval-only engine otherwise.
`python -m pytest tests -q` also works once pytest is installed.
