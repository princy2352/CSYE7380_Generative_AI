# Peter Lynch Chat-Bot: Final Project Rebuild Plan

**Status:** draft for your approval. Nothing in the app has been changed yet.
Mark anything you disagree with (strike it out or add a note) and tell me "approved" when ready.

---

## 1. Goal

Turn the current working app into a polished final-project demo that:

- meets both parts of the course brief:
  - **Part I:** a RAG chat-bot trained on our own Q&A data, with a UI where the user types questions.
  - **Part II:** pick stocks, view fundamentals, see the K-Means Long/Short screen and run backtests.
- uses the **look and layout of the reference app** (`github.com/Gagancm/Soros-chatbot`), rebuilt in **Streamlit**.
- rebuilds the RAG pipeline on **LangChain** (your choice), with **Groq as the default LLM**.
- starts with one command, `streamlit run app.py`. **`run.bat` will be deleted.**

---

## 2. Audit: what's wrong today

The app runs: Yahoo data downloads, both clustering modes work, and the chat answers without crashing.
These are the problems I found:

| # | Problem | Where | Impact |
|---|---|---|---|
| 1 | Default "Improved" clustering puts **only NVDA** in the Long cluster (a cluster of 1) | `lynch_core.run_clustering`, k=4 on 2-D scores | Weak demo result: the "Long list" is a single stock |
| 2 | With no Groq key, **FLAN-T5 is the default** and its answers are poor. *"Tell me about KO"* repeats the raw context; *"What was Lynch's first stock?"* returns just "Flying Tiger Airlines" | `app.py` engine radio, `rag.FlanGenerator` | Chat looks broken in a demo |
| 3 | `use_container_width` is used **25 times**. Streamlit deprecated it, so every run prints a large block of warnings | `app.py` | Noisy terminal during the presentation |
| 4 | **Setup only works on Windows.** `run.bat` and the README use `.venv\Scripts\...`, but you're on macOS | `run.bat`, `README.md` | Teammates/graders on a Mac can't follow it |
| 5 | The folder is **not its own git repo**. It sits inside a git repo rooted at your home folder (`/Users/princypatel`, branch `princy`) | — | Risky; one `git add .` from home could stage your whole home folder |
| 6 | **No `.gitignore`**, so the 1.3 GB `.venv`, `__pycache__` and the embedding cache could get committed | project root | Bloated / broken repo |
| 7 | Both evaluations run on the **first page load** (≈400 embeddings), even when the panel is closed | `app.py` Evaluation expander | Slower first load |
| 8 | "Refresh market data" clears **all** caches, including the evaluation results | `app.py` sidebar | Evaluation recomputes needlessly |
| 9 | Everything is in one 686-line `app.py`; the sidebar mixes portfolio, clustering and chat settings | `app.py` | Hard to restyle; cluttered UI |
| 10 | The RAG is hand-coded (no LangChain), but the course's sample uses LangChain + FAISS + Groq | `rag.py` | You chose to switch (see §5) |
| 11 | `requirements.txt` has no LangChain packages and no Python version | `requirements.txt` | — |
| 12 | `groq_key_from_env()` is never used | `rag.py:555` | Dead code |

Things that are fine and will be kept:
- the 2,000-pair team dataset and source index
- the 67 app-guide Q&A pairs and the 50 held-out test questions
- the Lynch metrics (PEG, dividend-adjusted PEG, FCF yield, net cash, category)
- the backtest maths (no look-ahead in SMA; the bias warning on the Lynch portfolio)
- the original-notebook clustering mode

---

## 3. Your decisions

| Topic | Decision |
|---|---|
| UI reference | `https://github.com/Gagancm/Soros-chatbot`: copy its look, keep Streamlit |
| Default LLM | **Groq** (you have a key). FLAN-T5 local and Retrieval-only stay as fallbacks |
| RAG framework | **Switch to LangChain** |
| Clustering | **Fix "Improved" mode**: choose k automatically and never output a Long/Short list of 1 |
| Launch | `streamlit run app.py`; delete `run.bat` |

---

## 4. New UI: the reference design rebuilt in Streamlit

### 4.1 What the reference looks like
The reference is a **React + FastAPI** app with a light, "FLUX"-style theme:
- **Colours:** white surfaces, near-black text `#0B0B0D`, orange accent `#FF5832`
- **Font:** Inter
- **Shapes:** rounded cards (16 px radius), soft shadows
- **Left sidebar:**
  - bold brand name
  - search box
  - nav items, with the active one filled orange
  - recent chats grouped by *Today / Yesterday*
- **Top header:** page title in capitals on the left; a black **＋ New Chat** button on the right
- **Chat welcome screen:**
  - greeting ("Hello, Investor") and big headline
  - centred input box
  - 3 tinted feature cards (orange / purple / green) that send a starter prompt
- **Chat bubbles:**
  - user: dark, right side
  - assistant: white with a border, a role label, skill badges and a collapsible **Sources (n)** list with "% match"
- **Analytics:** a pill-shaped **segmented toggle** switches views, then a page title with an intro line, **stat tiles** (small grey label, big number, green/red for good/bad) and **page cards** for charts and tables
- **Other pages:** History (search, grouped list, delete) and About (cards: How it works / What's inside / Stack / Disclaimer)

### 4.2 How each piece maps to Streamlit

| Reference element | Streamlit implementation |
|---|---|
| Theme colours + Inter font | `.streamlit/config.toml` `[theme]` (primary `#FF5832`, Inter) + one injected CSS file `assets/style.css` |
| Sidebar nav with orange active item | `st.navigation()` + `st.Page()` with Material icons, restyled with CSS |
| Brand + search box | Sidebar header "LYNCH" + `st.text_input("search")` that filters saved chats |
| Recent chats (Today / Yesterday …) | Saved to `data/history/*.json`; listed under the nav, click to reopen |
| Header title + **＋ New Chat** | Custom header row (`st.columns` + styled button) at the top of every page |
| Welcome hero + feature cards | HTML hero + `st.container(key=…)` cards with CSS tints; clicking sends the prompt |
| Chat input with model picker | `st.chat_input(accept_file=True)` + a small **engine popover** (Groq model, FLAN-T5, Retrieval only, top-k) |
| "Attach" button | Attach a CSV/TXT of tickers → sets your portfolio (ties into Part II stock selection) |
| Dark user / white assistant bubbles | `st.chat_message` restyled with CSS (`.st-key-…` selectors) |
| Skill badges | Badges showing what the bot used: `stock profile · KO`, `ranking · PEG`, `model picks`, `comparison`, `book Q&A` |
| Sources (n) with % match | Collapsible list: title, % match, topic label, book chapter, record ID (`PL-0023`) |
| Streaming text | Groq answers stream token-by-token (`st.write_stream`) |
| Segmented toggle | `st.segmented_control` |
| Stat tiles / page cards | Small HTML components in `ui.py` (`stat_tiles()`, `card()`) |
| Charts (Recharts) | Plotly with a matching light template (orange / green / red, no gridline clutter) |

**Not copied:**
- the React/FastAPI code itself
- the hot-linked background video (it's someone else's asset; replaced by a soft animated orange gradient on the welcome screen)
- the Soros pixel-art images (replaced by our own simple logo mark)
- the ⌘K command palette (Streamlit can't capture keyboard shortcuts reliably; the sidebar search covers it)
- the disabled "Voice" button
- the mobile bottom nav

### 4.3 Pages

```
┌──────────────┬──────────────────────────────────────────────────────┐
│ LYNCH     ☰  │  CHAT                                  [＋ New Chat] │
│ 🔍 search    │                                                      │
│              │              (logo)  Hello, Investor                 │
│ 💬 Chat  ███ │        Let's make your research easier.              │
│ 📁 Portfolio │   Ask Peter Lynch, screen stocks, run a backtest.    │
│ 📊 Analytics │   ┌──────────────────────────────────────────────┐   │
│ 🕘 History   │   │ ✦ Ask a question…           [Groq ▾]   (➤)   │   │
│ ℹ️ About     │   │ 📎 Attach tickers                             │   │
│  │ Today     │   └──────────────────────────────────────────────┘   │
│  │ · Tell me…│   ┌──────────┐ ┌──────────┐ ┌──────────┐            │
│  │ Yesterday │   │ Ask      │ │ Screen   │ │ Backtest │  (tinted)  │
│  │ · Compare…│   │ Lynch's  │ │ Long /   │ │ the      │            │
│              │   │ rules    │ │ Short    │ │ picks    │            │
│ Portfolio:   │   └──────────┘ └──────────┘ └──────────┘            │
│ Dow 30 (30)  │                                                      │
└──────────────┴──────────────────────────────────────────────────────┘
```

1. **💬 Chat**
   - Welcome screen as above.
   - After the first message: the bubbles, badges and Sources list, and the input stays at the bottom.
   - The engine popover sits next to the input.
   - Follow-up questions (e.g. *"how much debt does it have?"*) remember the last ticker, as now.
2. **📁 Portfolio** (Part II: stock selection)
   - Dow 30 is the default.
   - Add any Yahoo ticker, remove with ×, "Reset to Dow 30", "Clear", or upload a CSV.
   - Stat tiles: number of stocks, sectors covered, stocks Yahoo couldn't find.
   - A compact "Portfolio: Dow 30 (30)" line also shows in the sidebar.
3. **📊 Analytics.** A segmented toggle switches between three views:
   - **Fundamentals**
     - stat tiles: median P/E, median PEG, % fast growers, median ROE
     - the ratio table with Signal pills and a CSV download
     - a ratio bar chart (with the PEG = 1 line)
     - a "What do these ratios mean?" card
     - the raw `fin_data_df` (as in the notebook) in an expander
   - **Long / Short**
     - stat tiles: Long count, Short count, chosen k, silhouette score
     - the Value-vs-Quality scatter
     - Long and Short cards, with the notebook-style `Long Stocks: [...]` line
     - cluster profiles and a silhouette-by-k chart
     - the original notebook plot in an expander
     - model settings in a ⚙ popover (preset, k / auto, features, missing values, rule)
   - **Backtest**
     - a "Backtest inputs" card: strategy, history, benchmark, risk-free rate, rebalance
     - stat tiles for the Long portfolio: total return, CAGR, Sharpe, max drawdown
     - cards for the equity curve, drawdown, metrics table and per-stock returns
     - the SMA-crossover strategy as the second option
     - the look-ahead warning stays
4. **🕘 History**
   - search box and chats grouped by Today / Yesterday / Previous 7 days / Older
   - click to reopen, 🗑 to delete
5. **ℹ️ About**
   - **How it works:** the LangChain RAG pipeline diagram
   - **What's inside:** tiles for the dataset, retriever, LLM and clustering
   - **Evaluation:** the two held-out tests, run on a button click (fixes #7)
   - **The stack**
   - **Team:** your names
   - **Disclaimer**

---

## 5. RAG rebuilt on LangChain

Same knowledge, same embedding model, now on the course's stack.

```
question ─► LynchRetriever (LangChain BaseRetriever)
              ├─ FAISS vector store (langchain_community) – paraphrase-MiniLM-L6-v2 via
              │   langchain_huggingface.HuggingFaceEmbeddings, cosine (normalised, inner product)
              ├─ BM25 keyword score (rank_bm25), hybrid = cosine + 0.3 × BM25
              └─ ticker / company-name pinning (+ comparison table for 2+ tickers)
        ─► ChatPromptTemplate (system rules + MessagesPlaceholder for last 2 turns + context)
        ─► ChatGroq (langchain_groq)  ──fallback──►  FLAN-T5 (HuggingFacePipeline) / retrieval only
        ─► StrOutputParser ─► streamed answer + sources + badges
```

- **Documents:**
  - Every Q&A pair and live stock/ranking doc becomes a LangChain `Document` with metadata: kind, title, label, book chapter, record ID.
  - Multi-vector indexing stays: one entry per question, paraphrase or answer chunk. Each points back to its parent document, and a document scores the best of its vectors.
  - App-guide answers are chunked with `RecursiveCharacterTextSplitter` (as in the course sample).
- **Index caching:** the static index (2,067 Q&A docs) is saved with `FAISS.save_local` to `knowledge/.index/`, so startup stays fast. Live stock docs are added on top when the portfolio changes.
- **Evaluation:**
  - Both tests are rerun on the new pipeline, and LangChain's built-in `EnsembleRetriever` (reciprocal-rank fusion) is shown as an extra row for comparison.
  - **Acceptance:** results must match or beat today's (book: label accuracy 0.415 / word F1 0.139; app guide: hit@1 0.82, MRR 0.88).
- **FLAN-T5 fix (#2):**
  - Stock and ranking questions in local mode show the formatted profile or table instead of FLAN's echo.
  - FLAN is used only for book / app-guide Q&A.
- **Groq model:**
  - The list comes live from your key.
  - Default: a **Llama 3.x** model if your key offers one (matches the course), otherwise the strongest chat model available.
- **No-answer guard:** stays. If nothing scores at least 0.30 cosine, the bot says it doesn't know instead of guessing.

## 6. Clustering fix (#1)

- **New default, "Auto k":**
  - Try k = 3…6 and keep the k with the best **silhouette score**.
  - Reject any k that leaves the Long or Short cluster with **fewer than 3 stocks**.
  - (k = 2 is excluded because it labels every stock Long or Short, with no Neutral.)
- **Today's Dow 30 data:**
  - this picks **k = 3: 12 Long / 10 Short / 8 Neutral**
  - instead of 1 Long (NVDA) / 9 Short
- **PEG tie-break (added during the build):**
  - With today's data the top two clusters tie on average Value + Quality (57.07 vs 57.08), so an hourly refresh could swap the whole Long list.
  - If two clusters are under 2 points apart, the lower median PEG is Long (the higher is Short at the bottom), as long as each holds at most half the stocks.
  - The Long/Short page and the chat-bot say when PEG decided.
- **Manual k** is still available in the ⚙ popover.
- The **"Original notebook"** preset is unchanged (the professor's exact algorithm: cluster 3 = Long, 2 = Short).
- A silhouette-by-k chart explains the choice in the demo.

## 7. Other improvements

- Replace all `use_container_width` with `width="stretch"`, so there are no deprecation warnings (#3).
- "Refresh market data" clears only market-data caches (#8).
- Split the code into modules (#9):

```
PeterLynch_App/
├── app.py                 # entry point: page config, theme CSS, sidebar, st.navigation
├── agenda.py              # presentation plan: speakers, topics, page order
├── views/                 # overview, chat, how_it_works, portfolio, fundamentals, long_short,
│                          # backtests, stock, history, about
├── chat_widgets.py        # live cards in chat answers, portfolio commands, ticker tape
├── ui.py                  # header, hero, cards, stat tiles, badges, Plotly template
├── rag.py                 # LangChain pipeline (retriever, chain, evaluation)
├── chatbot.py             # stock profile / ranking / comparison formatting (kept)
├── lynch_core.py          # Yahoo data, Lynch metrics, clustering (+ auto-k)
├── backtest.py            # unchanged maths
├── history_store.py       # save / list / delete chats (data/history/)
├── assets/style.css, assets/logo.svg
├── knowledge/             # datasets (unchanged)
├── tests/test_app.py      # headless smoke test (streamlit AppTest)
├── .streamlit/config.toml, .streamlit/secrets.toml.example
├── requirements.txt, .gitignore, README.md
└── PeterLynch_Assignment.ipynb   # original notebook, kept for reference
```

  (`views/` rather than `pages/`, so Streamlit's old auto-page feature doesn't interfere.)
- **Cleanup:**
  - delete `run.bat` and `__pycache__/`
  - remove the dead `groq_key_from_env()` (#12)
  - add a `.gitignore` covering `.venv/`, `__pycache__/`, `knowledge/.cache/`, `knowledge/.index/`, `data/history/` and `.streamlit/secrets.toml` (#6)
- **`requirements.txt`:**
  - add `langchain`, `langchain-core`, `langchain-community`, `langchain-huggingface`, `langchain-groq`, `rank-bm25`
  - set minimum versions; Python 3.12
  - I'll install them into your existing `.venv`
- **README:** rewritten with macOS and Windows setup and the new screenshots/feature list.

### 7b. Added after the first build (your request: "make it overall better, UI more creative")
Aimed at the guideline "integrate the stock trading / investment strategies into your Chat-Bot UI" and "present firm fundamentals to facilitate investment decisions":
- **Live cards in chat answers** (`chat_widgets.py`):
  - a stock card (price, sparkline, PEG, P/E, Lynch checklist score, *Drill* button)
  - a 1-year comparison chart for 2-4 stocks
  - the Long/Short lists for picks questions
  - a 1-year backtest of the picks, which is also fed to the LLM as a live document
- **Portfolio commands in chat:** "add TSLA to my portfolio", "remove BA from my portfolio" and "reset my portfolio" are handled by code, never by the LLM.
- **Stock drill page** (`views/stock.py`): Lynch's two-minute drill, with:
  - an 8-point checklist with pass / warn / fail (`lynch_checklist()` in `lynch_core.py`)
  - the price trend with 50/200-day averages
  - a percentile radar against the portfolio
  - same-cluster peers
  - buttons that ask the chat-bot about the stock
- **Visuals:**
  - ticker tape and "today in your portfolio" cards on the welcome screen
  - market-cap treemap and Lynch-category donut on Portfolio
  - percentile heatmap on Fundamentals
  - dot-grid background, gradient accents and hover motion

### 7c. Presentation layout (your request: one part per team member, little content change)
The analysis itself is unchanged; pages were split or added so each speaker has their own part:
- **Sidebar sections, one per speaker** (`agenda.py` holds the names, topics and order):
  - Priyesh Modi, *Overview*: new **Overview** page
  - Princy Patel, *The chat-bot*: **Chat with Lynch** and new **How the chat-bot works** page
  - Prajwal Prakash, *Stocks & fundamentals*: **Portfolio** and **Fundamentals**
  - Rajatkumar Puli, *Long / Short strategy*: **Long / Short screen**
  - Jingyao Yuan, *Backtest & stock drill*: **Backtest** and **Stock drill**
  - More: History, About & team (not presented)
- **Analytics split into three pages** (Fundamentals, Long / Short screen, Backtest); the code moved
  over unchanged, the segmented toggle is gone.
- **Overview** (opens first): hero with key numbers, the team, the brief → feature → page table and
  a two-lane diagram of Part I and Part II.
- **Chat:** the four starter cards became a six-card **question gallery**; under a conversation the
  same questions sit in a *Questions to try* panel.
- **How the chat-bot works:** the RAG pipeline, *Try the retriever*, the three engines, and the
  evaluation moved here from About.
- **Every page** shows the speaker's name and topic in the header and ends with an **Up next** card.

## 8. How you'll run it

```bash
cd ~/Downloads/PeterLynch_App
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # first time only
streamlit run app.py
```

**Groq key:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key there: `GROQ_API_KEY = "..."`.
- The file is git-ignored; I won't put the key in any code.
- Alternatively, run `export GROQ_API_KEY=...` before starting.

## 9. How I'll verify before handing back

- [ ] `streamlit run app.py` starts with no errors and no deprecation warnings
- [ ] `tests/test_app.py` (headless) loads every page and asks five sample questions without exceptions
- [ ] Groq answers stream, cite [n] sources, and fall back cleanly when the key is missing or wrong
- [ ] Default Long and Short lists each have at least 3 stocks; the "Original notebook" preset reproduces the notebook exactly
- [ ] Both evaluations rerun on the LangChain pipeline and are no worse than the numbers in §5
- [ ] Screenshots of each page checked in the browser against the reference look

---

## 10. Still need from you

Answer inline (or leave the default):

1. **Team names / project title** for the About page and header. *Default:* "The Peter Lynch Approach" with a placeholder team list.
2. **Logo / mascot.** *Default:* a simple chart-and-magnifier logo mark. If you want a Lynch-themed image, send me the file.
3. **Rule-based (v1) engine.** *Default:* removed from the engine menu (its code is kept for formatting stock profiles). Keep it visible for comparison?
4. **Git.** Create a separate repo inside `PeterLynch_App/` (with the `.gitignore`), so it's no longer under your home-folder repo? *Default:* add `.gitignore` only; no `git init`, no commits until you ask.
5. **Optional stretch: Groq tool calling.** The bot itself would decide to call `get_stock_profile`, `rank_stocks`, `get_picks` or `run_backtest`, like the reference's "skills". *Default:* not included (the badges in §4 come from retrieval instead).
6. **Dark mode.** *Default:* light theme only, matching the reference.
