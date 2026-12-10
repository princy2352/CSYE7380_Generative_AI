"""Rule-based Peter Lynch chat-bot.

Answers three kinds of questions:
  1. about a specific stock in the current portfolio ("Tell me about AAPL", "compare KO vs PG")
  2. about the model output ("Which stocks should I long?", "How does the clustering work?")
  3. about Lynch's ideas and the financial ratios in fin_data_df ("What is PEG?", "What is ROE?")
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from lynch_core import TIE_MARGIN


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and (np.isnan(x) or np.isinf(x)))


def pct(x, d=1):
    return f"{x * 100:.{d}f}%" if _ok(x) else "n/a"


def num(x, d=2):
    return f"{x:,.{d}f}" if _ok(x) else "n/a"


def money(x):
    if not _ok(x):
        return "n/a"
    a, sign = abs(x), '-' if x < 0 else ''
    for div, unit in ((1e12, 'T'), (1e9, 'B'), (1e6, 'M')):
        if a >= div:
            return f"{sign}${a / div:,.1f}{unit}"
    return f"{sign}${a:,.0f}"


# --------------------------------------------------------------------------- #
# Knowledge base: financial ratios (fin_data_df) + Lynch concepts
# --------------------------------------------------------------------------- #
METRICS = {
    'returnOnEquity': dict(
        keys=['roe', 'return on equity', '净资产收益率', '股本回报'],
        title='Return on Equity (ROE)', fmt=pct,
        text="Net income ÷ shareholders' equity. It shows how much profit the company earns "
             "on each dollar owners have invested. 15%+ sustained over years is a sign of a "
             "quality business. **Caveat:** buybacks and heavy debt shrink equity and can "
             "inflate ROE (e.g. a very high ROE with high debt), so read it together with "
             "debt-to-equity."),
    'returnOnAssets': dict(
        keys=['roa', 'return on assets', '资产收益率', '总资产回报'],
        title='Return on Assets (ROA)', fmt=pct,
        text="Net income ÷ total assets: how efficiently the whole asset base produces profit, "
             "regardless of how it is financed. Banks and insurers naturally run low ROA "
             "(~1-2%) because their balance sheets are huge; asset-light tech and consumer "
             "brands run much higher."),
    'profitMargins': dict(
        keys=['profit margin', 'net margin', '净利率', '利润率'],
        title='Profit (Net) Margin', fmt=pct,
        text="Net income ÷ revenue. Lynch liked comparing margins *within* an industry: the "
             "high-margin company is the one that survives a downturn, while in a recovery a "
             "low-margin company can see the biggest earnings jump."),
    'operatingMargins': dict(
        keys=['operating margin', '营业利润率', '经营利润率'],
        title='Operating Margin', fmt=pct,
        text="Operating income ÷ revenue: profitability of the core business before interest "
             "and taxes. It strips out financing decisions, so it is good for comparing peers."),
    'grossMargins': dict(
        keys=['gross margin', '毛利率'],
        title='Gross Margin', fmt=pct,
        text="(Revenue − cost of goods sold) ÷ revenue. A high, stable gross margin usually "
             "signals pricing power — a brand, patent or niche Lynch would call a moat."),
    'ebitdaMargins': dict(
        keys=['ebitda margin', 'ebitda'],
        title='EBITDA Margin', fmt=pct,
        text="EBITDA ÷ revenue — earnings before interest, taxes, depreciation and "
             "amortization. A rough proxy of operating cash generation; Yahoo reports 0/blank "
             "for banks, where EBITDA is not meaningful."),
    'earningsGrowth': dict(
        keys=['earnings growth', 'eps growth', '盈利增长', '利润增长'],
        title='Earnings Growth', fmt=pct,
        text="Year-over-year growth of quarterly earnings. Lynch: *in the long run, stock "
             "prices follow earnings*. It drives his stock categories (slow grower 2-4%, "
             "stalwart 10-12%, fast grower 20-25%+). A single quarter is noisy — look for "
             "consistency."),
    'revenueGrowth': dict(
        keys=['revenue growth', 'sales growth', '营收增长', '收入增长'],
        title='Revenue Growth', fmt=pct,
        text="Year-over-year growth in sales. Earnings growth that is not backed by revenue "
             "growth (cost cuts, buybacks) is less durable than growth from selling more."),
    'equityToDebt': dict(
        keys=['debt to equity', 'debt-to-equity', 'equity to debt', 'leverage', 'debt',
              '负债', '杠杆', '债务'],
        title='Debt-to-Equity (and its inverse, Equity-to-Debt)', fmt=num,
        text="Yahoo's `debtToEquity` is total debt ÷ equity, in percent (84 = 0.84×). The "
             "notebook inverts it to **equity-to-debt** so that *higher is better* for every "
             "clustering feature. Lynch: a company with no debt can't go bankrupt — he "
             "preferred balance sheets where equity is well above debt (D/E below ~50%). "
             "Missing values usually mean negative equity (e.g. heavy buybacks) or a bank."),
    'currentRatio': dict(
        keys=['current ratio', '流动比率'],
        title='Current Ratio', fmt=num,
        text="Current assets ÷ current liabilities — can the company pay its bills over the "
             "next year? Above 1.0 is comfortable; very low values are fine for businesses "
             "with fast cash cycles (retailers, restaurants)."),
    'quickRatio': dict(
        keys=['quick ratio', 'acid test', '速动比率'],
        title='Quick Ratio', fmt=num,
        text="Like the current ratio but excluding inventory — a stricter liquidity test. "
             "Lynch watched inventories: inventory growing faster than sales is a red flag."),
    'freeCashflow': dict(
        keys=['free cash flow', 'fcf', '自由现金流'],
        title='Free Cash Flow', fmt=money,
        text="Operating cash flow minus capital expenditure — cash the business can return to "
             "owners. Lynch favoured companies that don't need to pour all their cash back "
             "into plant just to stand still. The app also computes **FCF yield** "
             "(FCF ÷ market cap) as a value feature."),
    'operatingCashflow': dict(
        keys=['operating cash flow', 'cash flow from operations', '经营现金流'],
        title='Operating Cash Flow', fmt=money,
        text="Cash generated by day-to-day operations. If net income keeps rising but "
             "operating cash flow doesn't, earnings quality is questionable."),
    'totalCash': dict(
        keys=['total cash', 'cash per share', 'net cash', '现金'],
        title='Total Cash / Net Cash', fmt=money,
        text="Cash and short-term investments. Lynch liked to subtract long-term debt from "
             "cash: **net cash per share** is a cushion under the stock price — if it is a "
             "large share of the price you are getting the business partly for free."),
    'totalDebt': dict(
        keys=['total debt', '总负债'],
        title='Total Debt', fmt=money,
        text="All interest-bearing debt. Compare with cash and EBITDA, not in isolation."),
    'totalRevenue': dict(
        keys=['total revenue', 'revenue', 'sales', '营收', '收入'],
        title='Total Revenue', fmt=money,
        text="Trailing-twelve-month sales. Lynch noted that a big company can't keep growing "
             "fast — doubling a $400B revenue base is far harder than doubling $1B."),
    'peg': dict(
        keys=['peg', 'p/e to growth', 'price earnings growth', '市盈率增长'],
        title='PEG Ratio', fmt=num,
        text="P/E ÷ earnings growth rate (in %). Lynch's signature yardstick: a fairly priced "
             "company has P/E ≈ growth rate (PEG ≈ 1). **PEG < 1 is attractive, < 0.5 is very "
             "attractive, > 2 is expensive.** The dashboard shows Yahoo's PEG (5-year "
             "expected growth) and a trailing *Lynch PEG*. His dividend-adjusted version is "
             "P/E ÷ (growth + dividend yield), useful for slow growers and stalwarts."),
    'trailingPE': dict(
        keys=['p/e', 'pe ratio', 'price to earnings', 'price-earnings', '市盈率'],
        title='P/E Ratio', fmt=num,
        text="Price ÷ earnings per share — how many years of current earnings you pay. Lynch "
             "warned that a P/E means nothing without the growth rate, and that P/Es differ "
             "by category: slow growers deserve low P/Es, fast growers higher ones."),
    'dividendYield': dict(
        keys=['dividend', 'yield', '股息', '分红'],
        title='Dividend Yield', fmt=pct,
        text="Annual dividend ÷ price. Lynch saw dividends as a key part of the return from "
             "slow growers and stalwarts, and as a discipline that stops management from "
             "'diworsifying'."),
    'priceToBook': dict(
        keys=['price to book', 'p/b', 'book value', '市净率'],
        title='Price-to-Book', fmt=num,
        text="Price ÷ book value per share. Lynch was cautious: book value can overstate "
             "(obsolete assets) or understate (brands, land) what a company is really worth."),
}

CONCEPTS = [
    dict(keys=['who is peter lynch', 'who was peter lynch', 'peter lynch', 'about lynch',
               '彼得林奇', '林奇是谁'],
         text="**Peter Lynch** managed Fidelity's Magellan Fund from 1977 to 1990, growing it "
              "from about \\$18M to \\$14B with an average annual return around 29%, among the "
              "best long-run records of any mutual fund manager. His books *One Up on Wall "
              "Street* and *Beating the Street* popularised a common-sense, bottom-up style: "
              "know what you own, buy growth at a reasonable price (PEG), and keep the "
              "balance sheet strong."),
    dict(keys=['invest in what you know', 'what you know', 'edge', 'amateur', 'individual investor',
               '投资你所了解'],
         text="**Invest in what you know.** Lynch believed ordinary investors often spot "
              "great companies before Wall Street does — at the mall, at work, in products "
              "they use. But that is only the *start*: noticing a product is a lead, not a "
              "buy signal. You still have to check the fundamentals (growth, P/E, debt, cash) "
              "— exactly what this dashboard shows."),
    dict(keys=['category', 'categories', 'six', 'slow grower', 'stalwart', 'fast grower',
               'cyclical', 'turnaround', 'asset play', '分类', '六类'],
         text="**Lynch's six stock categories**\n\n"
              "| Category | Typical growth | What to expect |\n|---|---|---|\n"
              "| Slow grower | 2-4% | Mature, buy for the dividend |\n"
              "| Stalwart | 10-12% | Large, steady; sell after 30-50% gains, protects in recessions |\n"
              "| Fast grower | 20-25%+ | Where tenbaggers come from; watch debt and how long growth can last |\n"
              "| Cyclical | swings | Timing matters — low P/E can mean the *peak* of the cycle |\n"
              "| Turnaround | negative → recovery | Battered companies that may recover |\n"
              "| Asset play | – | Hidden assets (cash, land, brands) the market overlooks |\n\n"
              "The app assigns a rough category from earnings growth — treat it as a hint, "
              "not a label."),
    dict(keys=['two minute', '2 minute', 'two-minute', 'story', 'drill', '两分钟'],
         text="**The two-minute drill.** Before buying, Lynch would explain out loud in two "
              "minutes *why* he owns the stock, what has to happen for it to succeed, and "
              "what could go wrong. Ask me about any ticker (e.g. *Tell me about NVDA*) and "
              "I'll draft a two-minute drill from its numbers."),
    dict(keys=['tenbagger', 'ten bagger', '十倍'],
         text="A **tenbagger** is a stock that rises tenfold. Lynch found most of his among "
              "fast growers — smallish companies with a repeatable formula, low debt and "
              "lots of room to expand. Large caps like the Dow 30 rarely become tenbaggers; "
              "they are more often stalwarts."),
    dict(keys=['diworsification', 'diworsify', 'acquisition', '多元恶化'],
         text="**Diworsification** is Lynch's term for companies that waste profits buying "
              "unrelated businesses they don't understand. He preferred management that "
              "returns cash through dividends or buybacks, or reinvests in the core business."),
    dict(keys=['when to sell', 'sell', 'exit', '卖出', '何时卖'],
         text="**When to sell (Lynch).** Sell when the *story* changes, not because the price "
              "moved: a fast grower's growth slows, a stalwart's P/E runs far above its "
              "norm, a cyclical's earnings peak, debt piles up, or the reason you bought no "
              "longer holds. Don't 'pull out the flowers and water the weeds'."),
    dict(keys=['market timing', 'predict', 'economy', 'crash', 'recession', '择时', '预测'],
         text="Lynch was skeptical of market timing and economic forecasting: far more money "
              "has been lost preparing for corrections than in the corrections themselves. "
              "Focus on the companies, and hold through volatility if the story is intact."),
    dict(keys=['inventory', 'inventories', '库存'],
         text="Lynch checked whether **inventory is growing faster than sales** — a warning "
              "that demand is slowing and markdowns are coming. (Inventory isn't in "
              "`fin_data_df`; the quick ratio vs. current ratio gap is a rough proxy.)"),
    dict(keys=['insider', 'buyback', 'buy back', '回购', '内部人'],
         text="Lynch liked **insider buying** (executives buying with their own money) and "
              "**share buybacks** at reasonable prices — both signal management thinks the "
              "stock is cheap."),
    dict(keys=['institution', 'wall street', 'analyst', '机构', '分析师'],
         text="Lynch liked stocks Wall Street ignored — few analysts, low institutional "
              "ownership. The Dow 30 are the opposite (20-60 analysts each), so here an edge "
              "has to come from reading the numbers better, not from finding something "
              "undiscovered. The dashboard shows Yahoo's analyst consensus for reference."),
    dict(keys=['k-means', 'kmeans', 'cluster', 'clustering', 'method', 'model', 'algorithm',
               'how does', 'how do you', '聚类', '模型', '方法'],
         text=None),  # filled dynamically
    dict(keys=['value score', 'quality score', 'value', 'quality', '价值', '质量'],
         text="**Value score** (0-100) = average percentile rank of earnings yield (1/P/E), "
              "1/PEG, dividend yield and FCF yield — higher means cheaper.\n\n"
              "**Quality score** (0-100) = average percentile rank of ROE, ROA, profit / "
              "operating / gross margins, earnings & revenue growth, current ratio and "
              "equity-to-debt — higher means a stronger business.\n\n"
              "Percentile ranks are used so one outlier (e.g. a huge ROE from buybacks) "
              "doesn't squash everyone else. These scores are the plot axes and are used "
              "to decide which cluster is Long and which is Short."),
]

HELP = (
    "I can help with:\n"
    "- **A stock in your portfolio** — *Tell me about AAPL*, *Compare KO vs PG*\n"
    "- **The model's picks** — *Which stocks should I long?*, *What are the short picks?*\n"
    "- **Rankings** — *Lowest PEG*, *Highest ROE*, *Best quality*, *Cheapest*\n"
    "- **Ratios** — *What is ROE?*, *Explain free cash flow*, *What does debt-to-equity mean?*\n"
    "- **Lynch's ideas** — *What are the six categories?*, *What is PEG?*, *When to sell?*, "
    "*Two-minute drill*, *How does the clustering work?*"
)

SUGGESTIONS = [
    "Which stocks should I long?",
    "What is the PEG ratio?",
    "Tell me about NVDA",
    "Lowest PEG",
    "What are Lynch's six categories?",
    "How does the clustering work?",
]


# --------------------------------------------------------------------------- #
# Bot
# --------------------------------------------------------------------------- #
class LynchBot:
    def __init__(self, data: pd.DataFrame, clus: dict, settings: dict):
        self.data = data
        self.clus = clus
        self.res = clus['result']
        self.settings = settings
        self.tickers = list(data.index)
        # company-name keywords, e.g. "apple" -> AAPL
        self.names = {}
        for t, n in data['name'].items():
            if not isinstance(n, str):
                continue
            words = [w for w in n.replace('-', ' ').split() if w.lower() != 'the']
            word = re.sub(r'[^a-z]', '', words[0].split('.')[0].lower()) if words else ''
            if len(word) >= 3:
                self.names[word] = t

    # ---------------- entry point ----------------
    def answer(self, q: str) -> str:
        ql = q.lower().strip()
        if not ql or ql in ('help', 'hi', 'hello', '?', '你好', '帮助'):
            return "Hi! I'm a Peter Lynch-style assistant.\n\n" + HELP

        tickers = self._find_tickers(q)
        if len(tickers) >= 2:
            return self.compare(tickers[:4])
        if len(tickers) == 1 and not self._is_definition(ql):
            return self.profile(tickers[0])

        if re.search(r'\b(long|buy|short|recommend|picks?|signal)\b|做多|做空|买|推荐', ql):
            return self.picks(ql)

        rank = self._ranking(ql)
        if rank:
            return rank

        hit = self._best_match(ql)
        if hit:
            return hit
        return ("I'm not sure about that one. " + HELP)

    # ---------------- parsing ----------------
    def _find_tickers(self, q: str) -> list[str]:
        found = []
        for tok in re.findall(r'\$?[A-Za-z][A-Za-z.\-]{0,5}', q):
            # strip a sentence-ending '.' so "KO vs PG." still finds PG (BRK.B keeps its dot)
            raw = tok.lstrip('$').rstrip('.-')
            # require uppercase (or $prefix) so words like "v" / "ko" in sentences don't match
            if (raw.isupper() or tok.startswith('$')) and raw.upper() in self.tickers:
                if raw.upper() not in found:
                    found.append(raw.upper())
        ql = q.lower()
        for word, t in self.names.items():
            if re.search(rf'\b{word}\b', ql) and t not in found:
                found.append(t)
        return found

    @staticmethod
    def _is_definition(ql: str) -> bool:
        return bool(re.match(r'(what is|what\'s|define|explain|meaning of)\b', ql)) and \
            not re.search(r'\b(of|for)\b', ql)

    def _best_match(self, ql: str) -> str | None:
        best, best_score = None, 0
        for key, m in METRICS.items():
            s = max((len(k) for k in m['keys'] if k in ql), default=0)
            if s > best_score:
                best, best_score = ('metric', key), s
        for i, c in enumerate(CONCEPTS):
            s = max((len(k) for k in c['keys'] if k in ql), default=0)
            if s > best_score:
                best, best_score = ('concept', i), s
        if not best:
            return None
        kind, key = best
        if kind == 'metric':
            return self.metric_answer(key)
        c = CONCEPTS[key]
        return c['text'] if c['text'] else self.method_answer()

    # ---------------- answers ----------------
    def metric_answer(self, key: str) -> str:
        m = METRICS[key]
        text = f"**{m['title']}**\n\n{m['text']}"
        col = 'debtToEquity' if key == 'equityToDebt' else key
        if col in self.data.columns and self.data[col].notna().sum() >= 2:
            s = self.data[col].dropna()
            fmt = num if col == 'debtToEquity' else m['fmt']
            hi = s.sort_values(ascending=False).head(3)
            lo = s.sort_values().head(3)
            text += (f"\n\n**In your portfolio ({len(s)} stocks with data):** median "
                     f"{fmt(s.median())}. Highest: "
                     + ", ".join(f"{t} ({fmt(v)})" for t, v in hi.items())
                     + ". Lowest: " + ", ".join(f"{t} ({fmt(v)})" for t, v in lo.items()) + ".")
        return text

    def method_answer(self) -> str:
        st = self.settings
        feats = self.clus['features']
        rule = ("the cluster with the highest average Value+Quality score is **Long** and the "
                f"lowest is **Short**. Near-ties are decided by median PEG (Lynch's "
                "growth-at-a-reasonable-price yardstick), so a small data refresh can't swap the "
                f"lists: if the top two clusters are within {TIE_MARGIN:g} points, the one with the "
                "lower median PEG is Long and the other stays Neutral; if the bottom two are within "
                f"{TIE_MARGIN:g} points, the one with the higher median PEG is Short" if st['rule'] == 'rank'
                else "cluster 3 is **Long** and cluster 2 is **Short** (original notebook rule — "
                     "cluster numbers are arbitrary, so this can mislabel when the portfolio changes)")
        for t in self.clus.get('tie_breaks', []):
            peg = dict(zip(t['clusters'], t['pegs']))
            lost = next(c for c in t['clusters'] if c != t['chosen'])
            rule += (f". This time clusters {t['clusters'][0]} and {t['clusters'][1]} were nearly "
                     f"tied, so median PEG decided {t['side']}: cluster {t['chosen']} "
                     f"(PEG {peg[t['chosen']]:.2f}) over cluster {lost} (PEG {peg[lost]:.2f})")
        return (
            "**How the long/short list is built**\n\n"
            f"1. Pull Yahoo `financial_data` for the {len(self.data)} selected stocks "
            "(the notebook's `fin_data_df`).\n"
            "2. Drop prices, analyst targets and labels; invert debt-to-equity to "
            "equity-to-debt so higher = better for every feature.\n"
            + (
                "3. Compute a **Value score** (earnings yield, 1/PEG, dividend & FCF yield) and a "
                "**Quality score** (ROE, ROA, margins, growth, liquidity, equity-to-debt) as "
                "average percentile ranks.\n"
                f"4. Run **K-Means with k={st['k']}** (random_state=100) on the two Min-Max-scaled "
                "scores, so clusters are regions of the value-quality plot.\n"
                if st.get('space') == 'scores' else
                f"3. Missing values → {'0 (as in the notebook)' if st['fill'] == 'zero' else 'column median'}"
                f"{'; Lynch valuation features (earnings yield, 1/PEG, dividend yield, FCF yield) added' if st['include_valuation'] else ''}.\n"
                f"4. Min-Max scale the {len(feats)} features and run **K-Means with k={st['k']}** "
                "(random_state=100).\n") +
            f"5. Label clusters: {rule}.\n\n"
            "**Caveat:** this is an unsupervised screen on one snapshot of data — clusters "
            "group *similar* companies, not necessarily good and bad ones. Lynch would "
            "treat it as a list of candidates to research, not a trading signal."
        )

    def picks(self, ql: str) -> str:
        want_short = bool(re.search(r'\bshort\b|做空|卖', ql)) and not re.search(r'\blong\b|做多', ql)
        want_long = bool(re.search(r'\b(long|buy)\b|做多|买', ql)) and not want_short
        parts = []
        r = self.res.join(self.data[['name', 'peg', 'lynchCategory']])
        for label in (['Long'] if want_long else ['Short'] if want_short else ['Long', 'Short']):
            sub = r[r['signal'] == label].sort_values('lynchScore', ascending=label == 'Short')
            if sub.empty:
                parts.append(f"**{label}:** none in this run.")
                continue
            rows = "\n".join(
                f"| {t} | {row['name']} | {row['valueScore']:.0f} | {row['qualityScore']:.0f} | "
                f"{num(row['peg'])} | {row['lynchCategory']} |" for t, row in sub.iterrows())
            parts.append(f"**{label} ({len(sub)})**\n\n| Ticker | Name | Value | Quality | PEG | Category |\n"
                         f"|---|---|---|---|---|---|\n{rows}")
        parts.append("_Lynch would say: this is a shortlist to research, not a buy list. "
                     "Ask me about any ticker for its two-minute drill._")
        return "\n\n".join(parts)

    def _ranking(self, ql: str) -> str | None:
        m = re.search(r'\b(lowest|highest|best|worst|top|cheapest|most|least)\b|最高|最低|最好|最便宜', ql)
        if not m:
            return None
        word = m.group(0)
        if any(k in ql for k in ('quality', '质量')):
            col, asc, fmt, title = 'qualityScore', False, lambda v: f"{v:.0f}", 'Quality score'
            s = self.res[col]
        elif any(k in ql for k in ('cheap', 'value', '便宜', '价值')):
            col, asc, fmt, title = 'valueScore', False, lambda v: f"{v:.0f}", 'Value score'
            s = self.res[col]
        else:
            key, best_len = None, 0
            for k, meta in METRICS.items():
                n = max((len(kw) for kw in meta['keys'] if kw in ql), default=0)
                if n > best_len:
                    key, best_len = k, n
            if key is None:
                return None
            col = 'debtToEquity' if key == 'equityToDebt' else key
            if col not in self.data.columns:
                return None
            s = self.data[col]
            fmt = num if col == 'debtToEquity' else METRICS[key]['fmt']
            title = METRICS[key]['title']
            asc = word in ('lowest', 'least', 'worst', '最低')
            if word in ('best', 'cheapest', '最好', '最便宜') and col in ('peg', 'trailingPE', 'debtToEquity'):
                asc = True
            if col == 'peg':
                s = s.where(s > 0)
        s = s.dropna().sort_values(ascending=asc).head(5)
        lines = "\n".join(f"{i}. **{t}** ({self.data.at[t, 'name']}) — {fmt(v)}"
                          for i, (t, v) in enumerate(s.items(), 1))
        return f"**{'Lowest' if asc else 'Highest'} {title}**\n\n{lines}"

    def profile(self, t: str) -> str:
        d = self.data.loc[t]
        r = self.res.loc[t]
        cat = d['lynchCategory']
        checks = []

        peg = d['peg']
        if _ok(peg) and peg > 0:
            checks.append(("✅" if peg < 1 else "⚠️" if peg < 2 else "❌",
                           f"PEG {peg:.2f} — " + ("cheap relative to growth" if peg < 1 else
                                                  "roughly fairly priced" if peg < 2 else
                                                  "expensive relative to growth")))
        else:
            checks.append(("⚠️", "PEG not meaningful (no or negative growth / earnings)"))

        de = d['debtToEquity']
        if _ok(de):
            checks.append(("✅" if de < 50 else "⚠️" if de < 150 else "❌",
                           f"Debt-to-equity {de / 100:.2f}× — " +
                           ("conservative balance sheet" if de < 50 else
                            "moderate leverage" if de < 150 else "heavily leveraged")))
        else:
            checks.append(("⚠️", "Debt-to-equity unavailable (bank, or negative equity)"))

        nc = d['netCash']
        if _ok(nc):
            checks.append(("✅" if nc > 0 else "⚠️",
                           f"Net cash {money(nc)}" + (f" (≈ {d['netCashPerShare'] / d['currentPrice']:.0%} of the share price)"
                                                     if nc > 0 and _ok(d['netCashPerShare']) else " (net debt)")))
        fcf = d['freeCashflow']
        if _ok(fcf) and fcf != 0:
            checks.append(("✅" if fcf > 0 else "❌",
                           f"Free cash flow {money(fcf)}, FCF yield {pct(d['fcfYield'])}"))
        g, rg = d['earningsGrowth'], d['revenueGrowth']
        if _ok(g) and _ok(rg):
            checks.append(("✅" if g > 0 and rg > 0 else "⚠️",
                           f"Earnings growth {pct(g)} vs revenue growth {pct(rg)}" +
                           (" — earnings outrunning sales, check durability" if g > 0 and rg >= 0 and g > 3 * max(rg, 0.01) else "")))
        roe = d['returnOnEquity']
        if _ok(roe):
            checks.append(("✅" if roe >= 0.15 else "⚠️", f"ROE {pct(roe)}"))

        checklist = "\n".join(f"- {e} {s}" for e, s in checks)
        good = sum(e == "✅" for e, _ in checks)

        drill = {
            'Fast Grower': f"{t} is growing earnings around {pct(g, 0)}. The question is how long "
                           "that can last and whether the P/E already prices it in.",
            'Stalwart': f"{t} is a stalwart growing about {pct(g, 0)} — a steady compounder. "
                        "Lynch would buy at a sensible P/E and take profits after a 30-50% gain.",
            'Slow Grower': f"{t} is a slow grower ({pct(g, 0)}); the case rests on the dividend "
                           f"({pct(d['dividendYield'])}) and a low price.",
            'Turnaround / Cyclical': f"{t}'s earnings are shrinking ({pct(g, 0)}). It's either a "
                                     "cyclical near a trough or a turnaround — you need a clear view of what fixes it.",
        }.get(cat, f"Not enough growth data to categorise {t}.")

        return (
            f"### {t} — {d['name']}\n"
            f"Price **${num(d['currentPrice'])}** · Market cap {money(d['marketCap'])} · "
            f"Lynch category **{cat}** · Model signal **{r['signal']}** "
            f"(cluster {int(r['cluster'])}, value {r['valueScore']:.0f}, quality {r['qualityScore']:.0f})\n\n"
            f"| P/E | Fwd P/E | PEG | Div. yield | ROE | Profit margin | Rev. growth |\n|---|---|---|---|---|---|---|\n"
            f"| {num(d['trailingPE'], 1)} | {num(d['forwardPE'], 1)} | {num(peg)} | {pct(d['dividendYield'])} | "
            f"{pct(roe)} | {pct(d['profitMargins'])} | {pct(rg)} |\n\n"
            f"**Lynch checklist ({good}/{len(checks)} pass)**\n{checklist}\n\n"
            f"**Two-minute drill:** {drill} Analysts' consensus: "
            f"*{str(d.get('recommendationKey', 'n/a')).replace('_', ' ')}* "
            f"(mean target ${num(d['targetMeanPrice'])}).\n\n"
            "_Educational screen, not investment advice._"
        )

    def compare(self, ts: list[str]) -> str:
        rows = [
            ('Name', lambda t: str(self.data.at[t, 'name'])),
            ('Lynch category', lambda t: self.data.at[t, 'lynchCategory']),
            ('Signal', lambda t: self.res.at[t, 'signal']),
            ('Value score', lambda t: f"{self.res.at[t, 'valueScore']:.0f}"),
            ('Quality score', lambda t: f"{self.res.at[t, 'qualityScore']:.0f}"),
            ('P/E', lambda t: num(self.data.at[t, 'trailingPE'], 1)),
            ('PEG', lambda t: num(self.data.at[t, 'peg'])),
            ('Earnings growth', lambda t: pct(self.data.at[t, 'earningsGrowth'])),
            ('ROE', lambda t: pct(self.data.at[t, 'returnOnEquity'])),
            ('Profit margin', lambda t: pct(self.data.at[t, 'profitMargins'])),
            ('Debt/Equity', lambda t: num(self.data.at[t, 'debtToEquity'] / 100)
             if _ok(self.data.at[t, 'debtToEquity']) else 'n/a'),
            ('Free cash flow', lambda t: money(self.data.at[t, 'freeCashflow'])),
            ('Dividend yield', lambda t: pct(self.data.at[t, 'dividendYield'])),
        ]
        head = "| | " + " | ".join(ts) + " |\n|---|" + "---|" * len(ts)
        body = "\n".join(f"| {label} | " + " | ".join(f(t) for t in ts) + " |" for label, f in rows)
        best = max(ts, key=lambda t: self.res.at[t, 'lynchScore'])
        return (f"**Comparison**\n\n{head}\n{body}\n\nOn the combined value + quality score, "
                f"**{best}** ranks highest. Lynch would still ask which story you understand better.")
