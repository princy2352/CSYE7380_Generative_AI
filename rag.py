"""Retrieval-augmented generation (RAG) chat-bot for the Peter Lynch app, built on LangChain.

Pipeline
  1. Knowledge base -> LangChain `Document`s
       - knowledge/Peter_Lynch_2000_QA.csv: the team's 2,000 labelled Q&A pairs from
         One Up on Wall Street and Beating the Street (+ source index with book chapters)
       - knowledge/lynch_qa.json: 67 app-guide Q&A pairs on ratios, backtesting terms and
         this app (each with paraphrased alternative questions)
       - live documents built from the downloaded Yahoo data + clustering result:
         one profile per stock, one ranking per metric, the model's Long/Short picks
         and the current clustering method
  2. Embeddings: `HuggingFaceEmbeddings` with sentence-transformers/paraphrase-MiniLM-L6-v2
     (384-d, L2-normalised).
  3. Vector store: LangChain `FAISS` with inner-product distance (= cosine on unit vectors).
     Documents are multi-vector: the question, each paraphrase, each answer chunk
     (`RecursiveCharacterTextSplitter`) and the full Q+A are indexed as separate entries
     that point back to their parent document; a document scores the best of its vectors.
     The static index is saved with `FAISS.save_local` so later starts load in seconds.
  4. Retrieval: `LynchRetriever` (a LangChain `BaseRetriever`) ranks documents by
     cosine + 0.3 x normalised BM25 keyword score (rank_bm25). Tickers / company names in
     the question pin their stock documents; follow-ups reuse the previous ticker.
  5. Generation: LCEL chain `ChatPromptTemplate | LLM | StrOutputParser`, streamed.
       - Groq (`ChatGroq`, default)              - hosted, needs GROQ_API_KEY
       - FLAN-T5 (google/flan-t5-base, local)     - custom LangChain LLM wrapper
       - Retrieval only                           - shows the best document verbatim
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', message=r'.*langchain-community.*')
warnings.filterwarnings('ignore', category=DeprecationWarning, module=r'langchain_community.*')

from langchain_community.vectorstores import FAISS                      # noqa: E402
from langchain_community.vectorstores.utils import DistanceStrategy     # noqa: E402
from langchain_core.callbacks import CallbackManagerForRetrieverRun    # noqa: E402
from langchain_core.documents import Document                          # noqa: E402
from langchain_core.language_models.llms import LLM                    # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage            # noqa: E402
from langchain_core.output_parsers import StrOutputParser              # noqa: E402
from langchain_core.prompts import (ChatPromptTemplate,                # noqa: E402
                                    MessagesPlaceholder, PromptTemplate)
from langchain_core.retrievers import BaseRetriever                    # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter    # noqa: E402
from pydantic import ConfigDict, PrivateAttr                           # noqa: E402
from rank_bm25 import BM25Okapi                                        # noqa: E402

from chatbot import LynchBot, money, num, pct                          # noqa: E402

KB_DIR = Path(__file__).parent / 'knowledge'
INDEX_DIR = KB_DIR / '.index'
EMBED_MODEL = 'sentence-transformers/paraphrase-MiniLM-L6-v2'
EMBED_MODELS = [EMBED_MODEL, 'sentence-transformers/all-MiniLM-L6-v2']
FLAN_MODEL = 'google/flan-t5-base'
# Groq retires models often (its Llama 3 chat models are gone), so the app asks Groq which
# chat models the key can use; this list only sets the preferred order.
GROQ_MODELS = ['openai/gpt-oss-120b', 'qwen/qwen3.8-27b', 'openai/gpt-oss-20b',
               'llama-3.3-70b-versatile', 'llama-3.1-8b-instant']
_NON_CHAT = ('whisper', 'guard', 'orpheus', 'tts', 'safeguard', 'allam')

MIN_SCORE = 0.30     # below this cosine similarity the bot says it has no good source
BM25_WEIGHT = 0.30   # weight of the keyword score in the hybrid ranking

SYSTEM_PROMPT = (
    "You are a stock-research assistant that thinks like Peter Lynch (author of One Up on "
    "Wall Street). Answer the user's question using ONLY the numbered context documents. "
    "Quote numbers exactly as written in the context and cite sources like [1]. If the "
    "context does not contain the answer, say you don't have that information. Be concise "
    "(under 220 words), use Markdown, and add that this is educational, not investment "
    "advice, when you discuss buying or selling a specific stock."
)

TEAM_QA = KB_DIR / 'Peter_Lynch_2000_QA.csv'
TEAM_INDEX = KB_DIR / 'Peter_Lynch_2000_Source_Index.csv'


class Hit(NamedTuple):
    doc: Document     # parent document (metadata: id, kind, title, display, label, source, ...)
    score: float      # hybrid score used for ranking
    cosine: float     # best cosine similarity of the document's vectors


def make_doc(id: str, kind: str, title: str, text: str, display: str = '',
             embed: list[str] | None = None, keywords: str = '', label: str = '',
             source: str = '', answer: str = '') -> Document:
    """A parent document. `embed` lists the strings indexed as vectors for it."""
    return Document(id=id, page_content=text, metadata=dict(
        id=id, kind=kind, title=title, display=display or text, embed=embed or [text],
        keywords=keywords, label=label, source=source, answer=answer))


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
def load_team(qa_path: Path = TEAM_QA, index_path: Path = TEAM_INDEX) -> list[Document]:
    """The team's labelled dataset (2,000 Q&A pairs from Lynch's two books)."""
    if not qa_path.exists():
        return []
    qa = pd.read_csv(qa_path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    src = (pd.read_csv(index_path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
           if index_path.exists() else pd.DataFrame())
    ids = list(src['record_id']) if len(src) == len(qa) else [f"PL-{i:04d}" for i in range(1, len(qa) + 1)]
    sources = list(src['source']) if len(src) == len(qa) else [''] * len(qa)
    docs = []
    for rid, (q, a, lab), s in zip(ids, qa[['questions', 'answers', 'labels']].itertuples(index=False), sources):
        docs.append(make_doc(
            id=rid, kind='book', title=q,
            text=f"Q: {q}\nA: {a}\n(Topic: {lab}. Source: {s or 'Lynch books'})",
            display=f"**{q}**\n\n{a}\n\n📖 *{lab}* · {s or 'One Up on Wall Street / Beating the Street'} · `{rid}`",
            embed=[q, f"{q} {a}"], keywords=lab, label=lab, source=s, answer=a))
    return docs


# One chunk per sentence: sentence-level vectors gave the best held-out retrieval
# (hit@1 0.82 vs 0.78-0.80 for 120-220 character chunks).
_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=40, chunk_overlap=0, separators=[r'(?<=[.!?])\s+'], is_separator_regex=True,
    keep_separator=False)


def load_qa(path: Path = KB_DIR / 'lynch_qa.json') -> list[Document]:
    """App-guide Q&A. Answers are chunked with RecursiveCharacterTextSplitter."""
    docs = []
    for r in json.loads(path.read_text(encoding='utf-8')):
        chunks = [c.strip() for c in _SPLITTER.split_text(r['answer']) if len(c.strip()) > 20]
        docs.append(make_doc(
            id=r['id'], kind='qa', title=r['question'],
            text=f"Q: {r['question']}\nA: {r['answer']}",
            display=f"**{r['question']}**\n\n{r['answer']}",
            embed=[r['question'], *r.get('alt', []), *chunks, f"{r['question']} {r['answer']}"],
            keywords=' '.join([r.get('topic', ''), *r.get('alt', [])]),
            answer=r['answer']))
    return docs


RANKED = [  # column, title, formatter, extra search words
    ('peg', 'PEG ratio', num, 'cheapest relative to growth, price earnings to growth'),
    ('trailingPE', 'P/E ratio (trailing)', lambda v: num(v, 1), 'price to earnings, valuation multiple'),
    ('forwardPE', 'forward P/E', lambda v: num(v, 1), 'forward price to earnings'),
    ('dividendYield', 'dividend yield', pct, 'dividend payers, income'),
    ('returnOnEquity', 'return on equity (ROE)', pct, 'ROE profitability'),
    ('returnOnAssets', 'return on assets (ROA)', pct, 'ROA'),
    ('profitMargins', 'profit margin', pct, 'net margin, most profitable'),
    ('operatingMargins', 'operating margin', pct, 'operating profitability'),
    ('grossMargins', 'gross margin', pct, 'pricing power'),
    ('earningsGrowth', 'earnings growth', pct, 'fastest growing EPS, growth'),
    ('revenueGrowth', 'revenue growth', pct, 'sales growth'),
    ('debtToEquity', 'debt-to-equity (%)', lambda v: num(v, 1), 'leverage, most indebted, debt'),
    ('currentRatio', 'current ratio', num, 'liquidity'),
    ('freeCashflow', 'free cash flow', money, 'FCF cash generation'),
    ('fcfYield', 'free cash flow yield', pct, 'FCF yield'),
    ('netCash', 'net cash (cash minus debt)', money, 'cash pile, balance sheet strength'),
    ('marketCap', 'market capitalization', money, 'largest, biggest, smallest companies by size'),
    ('valueScore', 'Value score', lambda v: f"{v:.0f}", 'cheapest stocks, best value'),
    ('qualityScore', 'Quality score', lambda v: f"{v:.0f}", 'highest quality, strongest business'),
]


def _stock_text(t: str, d: pd.Series, r: pd.Series) -> str:
    de = d['debtToEquity']
    return (
        f"{t} ({d['name']}) stock profile. Lynch category: {d['lynchCategory']}. "
        f"Model signal: {r['signal']} (K-Means cluster {int(r['cluster'])}, Value score "
        f"{r['valueScore']:.0f}/100, Quality score {r['qualityScore']:.0f}/100). "
        f"Price ${num(d['currentPrice'])}, market cap {money(d['marketCap'])}. "
        f"Trailing P/E {num(d['trailingPE'], 1)}, forward P/E {num(d['forwardPE'], 1)}, "
        f"PEG {num(d['peg'])}, dividend-adjusted PEG {num(d['divAdjPEG'])}, "
        f"dividend yield {pct(d['dividendYield'])}, FCF yield {pct(d['fcfYield'])}. "
        f"Earnings growth {pct(d['earningsGrowth'])}, revenue growth {pct(d['revenueGrowth'])}. "
        f"ROE {pct(d['returnOnEquity'])}, ROA {pct(d['returnOnAssets'])}, gross margin "
        f"{pct(d['grossMargins'])}, operating margin {pct(d['operatingMargins'])}, profit margin "
        f"{pct(d['profitMargins'])}. Debt-to-equity "
        f"{num(de / 100) + 'x' if pd.notna(de) else 'n/a'}, current ratio {num(d['currentRatio'])}, "
        f"total cash {money(d['totalCash'])}, total debt {money(d['totalDebt'])}, net cash "
        f"{money(d['netCash'])}, free cash flow {money(d['freeCashflow'])}. Analyst consensus "
        f"{str(d.get('recommendationKey', 'n/a')).replace('_', ' ')}, mean target price "
        f"${num(d['targetMeanPrice'])}."
    )


def build_live_docs(bot: LynchBot) -> list[Document]:
    data, res = bot.data, bot.res
    docs = []
    for t in data.index:
        d, r = data.loc[t], res.loc[t]
        text = _stock_text(t, d, r)
        docs.append(make_doc(id=f'stock:{t}', kind='stock', title=f"{t} — {d['name']}",
                             text=text, display=bot.profile(t),
                             embed=[f"Tell me about {t} {d['name']} stock fundamentals", text]))

    long_, short_ = bot.clus['long'], bot.clus['short']

    def scored(ts):
        return ", ".join(f"{t} (value {res.at[t, 'valueScore']:.0f}, quality "
                         f"{res.at[t, 'qualityScore']:.0f})" for t in ts) or 'none'

    docs.append(make_doc(
        id='picks', kind='picks', title='Model Long / Short picks',
        text=(f"Current K-Means model recommendations for the {len(data)} selected stocks. "
              f"Long (buy) stocks: {scored(long_)}. Short (sell) stocks: {scored(short_)}. "
              "All other stocks are Neutral. Long = cluster with the best average Value+Quality "
              "score; Short = the worst."),
        display=bot.picks(''),
        embed=['Which stocks should I buy or long?', 'Which stocks should I short or sell?',
               'What are the model recommendations and picks?'],
        keywords='long short buy sell picks recommendations signal'))

    perf = getattr(bot, 'perf', None)     # 1-year backtest of the picks, set by the chat page
    if perf:
        def r(name):
            p = perf['series'].get(name)
            return 'n/a' if p is None else f"{p['ret']:+.1%} (max drawdown {p['mdd']:.1%})"
        text = (f"Backtest of the model picks over the last year ({perf['start']} to {perf['end']}), "
                "equal weight with monthly rebalancing. "
                f"Long picks returned {r('Long picks')}. Short picks returned {r('Short picks')}. "
                f"All selected stocks returned {r('All selected')}. The Dow ETF DIA returned "
                f"{r('DIA (Dow ETF)')}. Best Long stocks over the year: {perf['best']}. Weakest Long "
                f"stocks: {perf['worst']}. Caveat: the picks use today's fundamentals, so this "
                "backtest has look-ahead bias; it illustrates the screen, it does not prove it works.")
        docs.append(make_doc(
            id='performance', kind='performance', title='Backtest of the model picks (1 year)',
            text=text, display=text,
            embed=['How did the long picks perform?', 'What is the backtest return of the model '
                   'portfolio?', 'Did the long stocks beat the Dow?', 'How did the short picks do?',
                   'performance of the recommended stocks'],
            keywords='performance backtest return returns drawdown beat market long short picks'))

    method = bot.method_answer()
    plain = re.sub(r'[*_`]', '', method)
    docs.append(make_doc(id='method', kind='method', title='Current clustering method',
                         text=plain, display=method,
                         embed=['How does the clustering model work with the current settings?', plain]))

    for col, title, fmt, words in RANKED:
        s = (res[col] if col in res.columns else data[col]).replace([np.inf, -np.inf], np.nan)
        if col == 'peg':
            s = s.where(s > 0)
        s = s.dropna().sort_values(ascending=False)
        if len(s) < 2:
            continue
        hi, lo = s.head(5), s.sort_values().head(5)
        listing = ", ".join(f"{t} {fmt(v)}" for t, v in s.items())
        text = (f"Ranking of the selected stocks by {title}, highest to lowest: {listing}. "
                f"Median {fmt(s.median())}.")
        display = (f"**Ranking by {title}** (median {fmt(s.median())})\n\n"
                   "| Highest | | Lowest | |\n|---|---|---|---|\n" +
                   "\n".join(f"| {a} | {fmt(va)} | {b} | {fmt(vb)} |"
                             for (a, va), (b, vb) in zip(hi.items(), lo.items())))
        docs.append(make_doc(id=f'ranking:{col}', kind='ranking', title=f'Ranking by {title}',
                             text=text, display=display,
                             embed=[f"Which stocks have the highest or lowest {title}? {words}",
                                    f"Rank stocks by {title}"],
                             keywords=f"ranking rank highest lowest top best worst {words}"))
    return docs


# --------------------------------------------------------------------------- #
# Embeddings, BM25 and the LangChain FAISS stores
# --------------------------------------------------------------------------- #
def get_embeddings(name: str = EMBED_MODEL):
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=name, model_kwargs={'device': 'cpu'},
                                 encode_kwargs={'normalize_embeddings': True, 'batch_size': 64})


_STOP = set("a an the is are was were be been of to in on for and or not what how why do does "
            "did i me my should can could would it its this that these with by as at from "
            "about which who when than more most so if into you your".split())


def tokenize(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9/]+", s.lower()) if w not in _STOP]


def _bm25_text(d: Document) -> str:
    return f"{d.metadata['title']} {d.page_content} {d.metadata['keywords']}"


def _child_entries(docs: list[Document]) -> tuple[list[str], list[dict]]:
    texts, metas = [], []
    for d in docs:
        for s in d.metadata['embed']:
            texts.append(s)
            metas.append({'doc_id': d.metadata['id']})
    return texts, metas


def build_store(embeddings, docs: list[Document], vectors: np.ndarray | None = None) -> FAISS:
    """FAISS store with one entry per embedded string (multi-vector), inner-product metric."""
    texts, metas = _child_entries(docs)
    if vectors is None:
        vectors = np.asarray(embeddings.embed_documents(texts), dtype='float32')
    return FAISS.from_embeddings(list(zip(texts, vectors.tolist())), embeddings, metadatas=metas,
                                 distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)


def load_or_build_kb_store(embeddings, name: str, docs: list[Document]) -> FAISS:
    """Static knowledge-base index, cached on disk with FAISS.save_local / load_local."""
    texts, _ = _child_entries(docs)
    key = hashlib.sha256((name + '\x00' + '\x01'.join(texts)).encode()).hexdigest()[:16]
    path = INDEX_DIR / key
    if (path / 'index.faiss').exists():
        try:
            # Our own index files, written by save_local below; the docstore is a pickle.
            return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True,
                                    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
        except Exception:
            shutil.rmtree(path, ignore_errors=True)
    store = build_store(embeddings, docs)
    try:
        if INDEX_DIR.exists():
            for old in INDEX_DIR.iterdir():
                if old.is_dir() and old.name != key:
                    shutil.rmtree(old, ignore_errors=True)
        store.save_local(str(path))
    except OSError:
        pass
    return store


def store_vectors(store: FAISS) -> np.ndarray:
    return store.index.reconstruct_n(0, store.index.ntotal)


class LynchRetriever(BaseRetriever):
    """Hybrid LangChain retriever: FAISS cosine (best vector per document) + BM25.

    `invoke(question)` returns parent `Document`s with `score` and `cosine` in metadata.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    stores: list[Any]                     # LangChain FAISS stores (static KB + live docs)
    docs: list[Document]                  # parent documents covered by the stores
    k: int = 4
    bm25_weight: float = BM25_WEIGHT
    allowed: set | None = None            # restrict to these document ids (evaluation)

    _pos: dict = PrivateAttr(default_factory=dict)
    _bm25: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        if self.allowed is not None:
            self.docs = [d for d in self.docs if d.metadata['id'] in self.allowed]
        self._pos = {d.metadata['id']: i for i, d in enumerate(self.docs)}
        self._bm25 = BM25Okapi([tokenize(_bm25_text(d)) or ['_'] for d in self.docs],
                               k1=1.5, b=0.75)

    @property
    def embeddings(self):
        return self.stores[0].embeddings

    def search_by_vector(self, qvec, query: str, k: int | None = None,
                         bm25_weight: float | None = None) -> list[Hit]:
        k = self.k if k is None else k
        w = self.bm25_weight if bm25_weight is None else bm25_weight
        dense = np.full(len(self.docs), -1.0)
        for store in self.stores:
            n = store.index.ntotal
            if self.allowed is None:
                found = store.similarity_search_with_score_by_vector(list(qvec), k=n)
            else:
                found = store.similarity_search_with_score_by_vector(
                    list(qvec), k=n, fetch_k=n,
                    filter=lambda md: md['doc_id'] in self.allowed)
            for child, s in found:
                i = self._pos.get(child.metadata['doc_id'])
                if i is not None and s > dense[i]:
                    dense[i] = float(s)
        hybrid = dense.copy()
        if query and w:
            bm = self._bm25.get_scores(tokenize(query))
            if bm.max() > 0:
                hybrid += w * bm / bm.max()
        order = np.argsort(-hybrid)[:k]
        return [Hit(self.docs[i], float(hybrid[i]), float(dense[i])) for i in order]

    def search(self, query: str, k: int | None = None, bm25_weight: float | None = None) -> list[Hit]:
        return self.search_by_vector(self.embeddings.embed_query(query), query, k, bm25_weight)

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        out = []
        for h in self.search(query):
            d = h.doc.model_copy(deep=True)
            d.metadata.update(score=h.score, cosine=h.cosine)
            out.append(d)
        return out


# --------------------------------------------------------------------------- #
# LLMs and chains
# --------------------------------------------------------------------------- #
def format_context(hits: list[Hit], max_chars: int = 9000) -> str:
    out, used = [], 0
    for i, h in enumerate(hits, 1):
        block = f"[{i}] {h.doc.metadata['title']}\n{h.doc.page_content}"
        if used + len(block) > max_chars and out:
            break
        out.append(block)
        used += len(block)
    return "\n\n".join(out)


def groq_chat_models(api_key: str) -> list[str]:
    """Chat models available to this key, preferred ones first (GROQ_MODELS if listing fails)."""
    try:
        from groq import Groq
        ids = [m.id for m in Groq(api_key=api_key).models.list().data
               if getattr(m, 'active', True) and not any(w in m.id.lower() for w in _NON_CHAT)]
    except Exception:
        return GROQ_MODELS[:3]
    ordered = [m for m in GROQ_MODELS if m in ids]
    return ordered + sorted(m for m in ids if m not in ordered) or GROQ_MODELS[:3]


def make_groq(api_key: str, model: str = GROQ_MODELS[0]):
    from langchain_groq import ChatGroq
    kw: dict = dict(model=model, api_key=api_key, temperature=0.2, max_tokens=900,
                    max_retries=1, timeout=45)
    if 'gpt-oss' in model or 'qwen3' in model:
        kw['reasoning_format'] = 'hidden'          # keep the model's thinking out of the answer
    if 'gpt-oss' in model:
        kw['reasoning_effort'] = 'low'
    llm = ChatGroq(**kw)
    llm.metadata = {'label': f'Groq · {model}'}
    return llm


class FlanT5(LLM):
    """google/flan-t5-base as a LangChain LLM (transformers 5 dropped the text2text pipeline)."""
    model_name: str = FLAN_MODEL
    max_new_tokens: int = 120
    _tok: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._model.eval()
        self.metadata = {'label': f'{self.model_name.split("/")[-1]} (local)'}

    @property
    def _llm_type(self) -> str:
        return 'flan-t5'

    def _call(self, prompt: str, stop=None, run_manager=None, **kwargs) -> str:
        import torch
        ids = self._tok(prompt, return_tensors='pt', truncation=True, max_length=512)
        with torch.no_grad():
            out = self._model.generate(**ids, max_new_tokens=self.max_new_tokens, num_beams=4,
                                       no_repeat_ngram_size=3, length_penalty=1.2)
        return self._tok.decode(out[0], skip_special_tokens=True).strip()


CHAT_PROMPT = ChatPromptTemplate.from_messages([
    ('system', SYSTEM_PROMPT),
    MessagesPlaceholder('history'),
    ('human', 'Context:\n{context}\n\nQuestion: {question}'),
])

# FLAN-T5 has a 512-token input limit and mixes sources when given two, so it gets one passage.
FLAN_PROMPT = PromptTemplate.from_template(
    "{context}\n\nAnswer the following question in detail, using the text above. "
    "Question: {question}")


def _history_messages(history: list[dict] | None, n: int = 4) -> list:
    msgs = []
    for m in (history or [])[-n:]:
        cls = HumanMessage if m['role'] == 'user' else AIMessage
        msgs.append(cls(content=m['content'][:1500]))
    return msgs


def _fix_citations(chunks: Iterator[str]) -> Iterator[str]:
    for c in chunks:                       # GPT-OSS sometimes writes 【1】 instead of [1]
        yield c.replace('【', '[').replace('】', ']')


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
_PRONOUN = re.compile(r"\b(it|its|it's|they|their|them|this stock|that stock|the company)\b", re.I)
STRUCTURED = ('stock', 'compare', 'ranking', 'picks', 'method', 'performance')


def word_f1(pred: str, ref: str) -> float:
    """Bag-of-words F1, same definition as the team's Transformer notebook."""
    a = Counter(" ".join(re.findall(r"\w+", pred.lower())).split())
    b = Counter(" ".join(re.findall(r"\w+", ref.lower())).split())
    overlap = sum((a & b).values())
    return 2 * overlap / (sum(a.values()) + sum(b.values())) if a or b else 1.0


def badges_for(hits: list[Hit]) -> list[str]:
    """Short labels for what the answer drew on (shown above the reply)."""
    out = []
    strong = [h for h in hits if h.cosine >= 0.5] or hits[:1]   # skip weak, incidental matches
    for h in strong:
        md = h.doc.metadata
        k = md['kind']
        if k == 'stock':
            b = f"stock profile · {md['id'].split(':', 1)[1]}"
        elif k == 'compare':
            b = 'comparison · ' + md['title'].split(': ', 1)[-1]
        elif k == 'ranking':
            b = 'ranking · ' + md['title'].replace('Ranking by ', '')
        elif k == 'picks':
            b = 'model picks'
        elif k == 'method':
            b = 'model method'
        elif k == 'performance':
            b = 'backtest · 1 year'
        elif k == 'book':
            b = 'Lynch books'
        else:
            b = 'app guide'
        if b not in out:
            out.append(b)
    return out[:5]


class RagEngine:
    def __init__(self, embed_model: str = EMBED_MODEL):
        self.embed_model = embed_model
        self.embeddings = get_embeddings(embed_model)
        self.bm25_weight = BM25_WEIGHT
        self.kb = load_qa() + load_team()
        self.n_book = sum(d.metadata['kind'] == 'book' for d in self.kb)
        self.kb_store = load_or_build_kb_store(self.embeddings, embed_model, self.kb)
        self.live: list[Document] = []
        self.live_store: FAISS | None = None
        self._live_key = None
        self.retriever = LynchRetriever(stores=[self.kb_store], docs=self.kb)
        self.bot: LynchBot | None = None

    # ---- index the live data (re-embedded only when it changes) ----
    def set_live(self, bot: LynchBot):
        self.bot = bot
        live = build_live_docs(bot)
        key = tuple(d.page_content for d in live)
        if key == self._live_key:
            return
        self.live, self.live_store = live, build_store(self.embeddings, live)
        self.retriever = LynchRetriever(stores=[self.kb_store, self.live_store],
                                        docs=self.kb + live, bm25_weight=self.bm25_weight)
        self._live_key = key

    @property
    def n_docs(self) -> int:
        return len(self.retriever.docs)

    @property
    def n_vectors(self) -> int:
        return sum(int(s.index.ntotal) for s in self.retriever.stores)

    # ---- retrieval ----
    def retrieve(self, question: str, k: int = 4, history: list[dict] | None = None):
        tickers = self.bot._find_tickers(question) if self.bot else []
        if not tickers and self.bot and history and _PRONOUN.search(question):
            prev = [m['content'] for m in history if m['role'] == 'user']
            if prev:                         # follow-up like "what about its debt?"
                tickers = self.bot._find_tickers(prev[-1])
        pinned: list[Hit] = []
        by_id = {d.metadata['id']: d for d in self.retriever.docs}
        if len(tickers) >= 2 and self.bot:
            ts = tickers[:4]
            cmp_md = self.bot.compare(ts)
            pinned.append(Hit(make_doc(id='compare', kind='compare',
                                       title='Comparison: ' + ' vs '.join(ts),
                                       text=re.sub(r'[*_]', '', cmp_md), display=cmp_md), 1.0, 1.0))
        for t in tickers[:4]:
            if f'stock:{t}' in by_id:
                pinned.append(Hit(by_id[f'stock:{t}'], 1.0, 1.0))
        pinned_ids = {p.doc.metadata['id'] for p in pinned}
        hits = [h for h in self.retriever.search(question, k + len(pinned), self.bm25_weight)
                if h.doc.metadata['id'] not in pinned_ids]
        return (pinned + hits)[:max(k, len(pinned))], tickers

    # ---- answer ----
    def answer(self, question: str, llm=None, k: int = 4,
               history: list[dict] | None = None) -> dict:
        """Retrieve, then build the answer.

        Returns dict(hits, badges, engine, and either `text` or `stream` (an iterator of
        text chunks from the LCEL chain), plus `fallback` = text to show if streaming fails).
        """
        hits, tickers = self.retrieve(question, k, history)
        top = hits[0] if hits else Hit(make_doc('none', 'none', '', ''), 0.0, 0.0)
        definition = LynchBot._is_definition(question.lower())
        if tickers and definition and len(hits) > 1:
            # "What is ROE?" mentioning a ticker by accident -> prefer the concept doc
            sem = [h for h in hits if h.doc.metadata['kind'] not in ('stock', 'compare')]
            if sem and sem[0].cosine >= 0.55:
                top = sem[0]
        base = dict(hits=hits, badges=badges_for(hits), fallback=top.doc.metadata['display'],
                    tickers=tickers)
        if top.cosine < MIN_SCORE:
            text = ("I couldn't find anything relevant in my knowledge base. Try asking about "
                    "a Lynch idea (*What is PEG?*), a stock in your portfolio (*Tell me about "
                    "KO*), a ranking (*Highest ROE*) or the model (*Which stocks should I long?*).")
            return dict(base, text=text, engine='none', badges=[])

        if llm is None:
            return dict(base, text=top.doc.metadata['display'], engine='Retrieval only')

        label = (llm.metadata or {}).get('label', 'LLM')
        if isinstance(llm, FlanT5):
            # The small local model can only paraphrase one passage; for stock data, rankings
            # and model output the formatted document is clearer than its echo.
            if top.doc.metadata['kind'] in STRUCTURED:
                return dict(base, text=top.doc.metadata['display'],
                            engine='Retrieval only (structured data)')
            md = top.doc.metadata
            ctx = f"{md['title']} {md['answer']}" if md['kind'] == 'book' else top.doc.page_content
            chain = FLAN_PROMPT | llm | StrOutputParser()
            text = chain.invoke({'context': ctx, 'question': question})
            if len(text.split()) < 8 and md['kind'] in ('book', 'qa'):
                # Short extractive answers ("Flying Tiger Airlines") get their source passage.
                support = md['answer'] or top.doc.page_content.split('\nA: ', 1)[-1]
                text = f"{text}\n\n> {support}\n>\n> — source [1] `{md['id']}`"
            return dict(base, text=text, engine=label)

        chain = CHAT_PROMPT | llm | StrOutputParser()
        stream = chain.stream({'context': format_context(hits), 'question': question,
                               'history': _history_messages(history)})
        return dict(base, stream=_fix_citations(stream), engine=label)

    # ---- evaluation ----
    def _sub_retriever(self, keep) -> LynchRetriever:
        allowed = {d.metadata['id'] for d in self.kb if keep(d)}
        return LynchRetriever(stores=[self.kb_store], docs=self.kb, allowed=allowed)

    def evaluate(self, path: Path = KB_DIR / 'eval_questions.json',
                 bm25_weight: float | None = None) -> pd.DataFrame:
        """App guide: rank of the expected Q&A document for each held-out question."""
        w = self.bm25_weight if bm25_weight is None else bm25_weight
        items = json.loads(path.read_text(encoding='utf-8'))
        ret = self._sub_retriever(lambda d: d.metadata['kind'] == 'qa')
        qv = self.embeddings.embed_documents([it['q'] for it in items])
        rows = []
        for it, v in zip(items, qv):
            got = ret.search_by_vector(v, it['q'], len(ret.docs), w)
            ids = [h.doc.metadata['id'] for h in got]
            rows.append(dict(question=it['q'], expected=it['expect'], retrieved=ids[0],
                             cosine=round(got[0].cosine, 3), rank=ids.index(it['expect']) + 1))
        return pd.DataFrame(rows)

    def evaluate_ensemble(self, path: Path = KB_DIR / 'eval_questions.json') -> pd.DataFrame:
        """Same test with LangChain's built-in EnsembleRetriever (BM25 + FAISS, RRF fusion)."""
        from langchain_classic.retrievers import EnsembleRetriever
        from langchain_community.retrievers import BM25Retriever
        qa = [d for d in self.kb if d.metadata['kind'] == 'qa']
        dense = self._sub_retriever(lambda d: d.metadata['kind'] == 'qa')
        dense.bm25_weight, dense.k = 0.0, len(qa)
        bm25 = BM25Retriever.from_documents(
            [Document(page_content=_bm25_text(d), metadata={'id': d.metadata['id']}) for d in qa],
            preprocess_func=tokenize, k=len(qa))
        ens = EnsembleRetriever(retrievers=[dense, bm25], weights=[0.5, 0.5], id_key='id')
        rows = []
        for it in json.loads(path.read_text(encoding='utf-8')):
            ids = [d.metadata['id'] for d in ens.invoke(it['q'])]
            rows.append(dict(question=it['q'], expected=it['expect'], retrieved=ids[0],
                             rank=ids.index(it['expect']) + 1 if it['expect'] in ids else len(ids) + 1))
        return pd.DataFrame(rows)

    def evaluate_book(self, test_frac: float = 0.1, seed: int = 42,
                      bm25_weight: float | None = None) -> pd.DataFrame:
        """Held-out test on the team's 2,000-pair dataset.

        A stratified 10% of the questions (seed 42) is removed from the index; each test question
        retrieves from the remaining 90%. Scores: is the retrieved pair's label correct, word F1
        of the retrieved answer vs the reference (as in the Transformer notebook), and the
        MiniLM cosine similarity of the two answers (meaning-level agreement).
        """
        from sklearn.model_selection import train_test_split
        w = self.bm25_weight if bm25_weight is None else bm25_weight
        book = [d for d in self.kb if d.metadata['kind'] == 'book']
        if not book:
            return pd.DataFrame()
        train, test = train_test_split(book, test_size=test_frac, random_state=seed,
                                       stratify=[d.metadata['label'] for d in book])
        test_ids = {d.metadata['id'] for d in test}
        ret = self._sub_retriever(lambda d: d.metadata['kind'] == 'book'
                                  and d.metadata['id'] not in test_ids)
        titles = [d.metadata['title'] for d in test]
        qv = self.embeddings.embed_documents(titles)
        hits = [ret.search_by_vector(v, q, 1, w)[0] for q, v in zip(titles, qv)]
        ref_v = np.asarray(self.embeddings.embed_documents([d.metadata['answer'] for d in test]))
        got_v = np.asarray(self.embeddings.embed_documents([h.doc.metadata['answer'] for h in hits]))
        return pd.DataFrame([dict(
            question=d.metadata['title'], label=d.metadata['label'],
            retrieved_label=h.doc.metadata['label'],
            label_correct=d.metadata['label'] == h.doc.metadata['label'],
            reference=d.metadata['answer'], retrieved_answer=h.doc.metadata['answer'],
            word_f1=round(word_f1(h.doc.metadata['answer'], d.metadata['answer']), 3),
            answer_similarity=round(float(r @ g), 3), question_cosine=round(h.cosine, 3))
            for d, h, r, g in zip(test, hits, ref_v, got_v)])


def eval_summary(df: pd.DataFrame) -> dict:
    r = df['rank']
    return {'hit@1': float((r == 1).mean()), 'hit@3': float((r <= 3).mean()),
            'MRR': float((1 / r).mean()), 'n': len(df)}
