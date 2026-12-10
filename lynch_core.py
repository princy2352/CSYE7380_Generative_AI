"""Data loading, Lynch metrics and K-Means value/quality clustering.

The clustering follows the original notebook (MinMaxScaler + KMeans(n_clusters=4,
random_state=100) on the Yahoo `financial_data` fundamentals, with debt-to-equity
inverted to equity-to-debt), with a few optional improvements exposed in the UI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
from yahooquery import Ticker

# Dow Jones Industrial Average constituents (same list the notebook got from
# yahoo_fin.tickers_dow()). Hard-coded so the app does not depend on scraping.
DOW30 = ['AAPL', 'AMGN', 'AMZN', 'AXP', 'BA', 'CAT', 'CRM', 'CSCO', 'CVX', 'DIS',
         'GS', 'HD', 'HON', 'IBM', 'JNJ', 'JPM', 'KO', 'MCD', 'MMM', 'MRK',
         'MSFT', 'NKE', 'NVDA', 'PG', 'SHW', 'TRV', 'UNH', 'V', 'VZ', 'WMT']

# Columns the notebook drops before clustering (prices, analyst targets, labels).
DROP_COLS = ['maxAge', 'currentPrice', 'targetHighPrice', 'targetLowPrice',
             'targetMeanPrice', 'targetMedianPrice', 'recommendationMean',
             'recommendationKey', 'numberOfAnalystOpinions', 'financialCurrency']

# Extra valuation fields Lynch cares about (not in financial_data).
VALUATION_FEATURES = ['earningsYield', 'invPEG', 'dividendYield', 'fcfYield']

# Inputs of the two composite scores used for the plot axes and cluster ranking.
VALUE_FEATURES = ['earningsYield', 'invPEG', 'dividendYield', 'fcfYield']
QUALITY_FEATURES = ['returnOnEquity', 'returnOnAssets', 'profitMargins',
                    'operatingMargins', 'grossMargins', 'earningsGrowth',
                    'revenueGrowth', 'currentRatio', 'equityToDebt']


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def fetch_data(tickers: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Return one row per ticker with financial_data + valuation fields.

    Also returns the list of tickers Yahoo had no data for.
    """
    tickers = [t.upper().strip() for t in tickers if t.strip()]
    t = Ticker(tickers, asynchronous=True)
    fin, summ, stats, price = t.financial_data, t.summary_detail, t.key_stats, t.price

    rows, failed = {}, []
    for s in tickers:
        fd = fin.get(s) if isinstance(fin, dict) else None
        if not isinstance(fd, dict) or 'currentPrice' not in fd:
            failed.append(s)
            continue
        sd = summ.get(s) if isinstance(summ.get(s), dict) else {}
        ks = stats.get(s) if isinstance(stats.get(s), dict) else {}
        pr = price.get(s) if isinstance(price.get(s), dict) else {}
        row = dict(fd)
        row.update({
            'name': str(pr.get('shortName') or pr.get('longName') or s).replace(' (The)', ''),
            'marketCap': sd.get('marketCap') or pr.get('marketCap'),
            'trailingPE': sd.get('trailingPE'),
            'forwardPE': sd.get('forwardPE'),
            'dividendYield': sd.get('dividendYield'),
            'priceToBook': ks.get('priceToBook'),
            'pegRatio': ks.get('pegRatio'),
        })
        rows[s] = row

    df = pd.DataFrame.from_dict(rows, orient='index')
    for c in df.columns:
        if c not in ('name', 'recommendationKey', 'financialCurrency'):
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return add_lynch_metrics(df), failed


def add_lynch_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pe = df['trailingPE'].where(df['trailingPE'] > 0)
    growth_pct = df['earningsGrowth'] * 100
    # Lynch's PEG: P/E divided by the earnings growth rate (in %).
    df['lynchPEG'] = (pe / growth_pct).where(growth_pct > 0)
    # Lynch's dividend-adjusted version: P/E / (growth % + yield %).
    denom = growth_pct + df['dividendYield'].fillna(0) * 100
    df['divAdjPEG'] = (pe / denom).where(denom > 0)
    # Prefer Yahoo's (5y expected growth) PEG; fall back to the trailing one.
    peg = df['pegRatio'].where(df['pegRatio'] > 0).fillna(df['lynchPEG'])
    df['peg'] = peg
    df['invPEG'] = 1 / peg
    df['earningsYield'] = 1 / pe
    df['fcfYield'] = df['freeCashflow'] / df['marketCap']
    df['netCash'] = df['totalCash'] - df['totalDebt'].fillna(0)
    df['netCashPerShare'] = df['netCash'] / (df['marketCap'] / df['currentPrice'])
    df['equityToDebt'] = (1 / df['debtToEquity']).replace([np.inf, -np.inf], np.nan)
    df['lynchCategory'] = df['earningsGrowth'].apply(lynch_category)
    return df


def lynch_category(g) -> str:
    """Rough mapping of earnings growth onto Lynch's stock categories."""
    if pd.isna(g):
        return 'Unknown'
    if g < 0:
        return 'Turnaround / Cyclical'
    if g < 0.08:
        return 'Slow Grower'
    if g < 0.20:
        return 'Stalwart'
    return 'Fast Grower'


# --------------------------------------------------------------------------- #
# Lynch checklist (the "two-minute drill" in numbers)
# --------------------------------------------------------------------------- #
def lynch_checklist(df: pd.DataFrame, ticker: str) -> dict:
    """Pass / warn / fail checks of one stock against Lynch's rules of thumb.

    Thresholds are the usual readings of his books; "vs portfolio" checks compare with the
    median of the selected stocks. Returns dict(checks=[...], passed, applicable, score, verdict).
    Each check: dict(name, status in 'pass'/'warn'/'fail'/'na', value, rule).
    """
    d = df.loc[ticker]
    med = df.median(numeric_only=True)
    checks = []

    def add(name, status, value, rule):
        checks.append(dict(name=name, status=status, value=value, rule=rule))

    def pct(v):
        return f"{v * 100:.1f}%"

    def bn(v):
        return f"{'−' if v < 0 else ''}${abs(v) / 1e9:,.1f}B"

    peg = d.get('peg')
    add('PEG below 1', 'na' if pd.isna(peg) else 'pass' if peg < 1 else 'warn' if peg <= 2 else 'fail',
        '–' if pd.isna(peg) else f"{peg:.2f}",
        'A fairly priced stock has a P/E about equal to its growth rate (PEG ≈ 1); under 1 is '
        'cheap for its growth, over 2 is expensive.')
    g = d.get('earningsGrowth')
    add('Earnings growing', 'na' if pd.isna(g) else 'fail' if g < 0 else
        'warn' if g < 0.10 or g > 0.50 else 'pass', '–' if pd.isna(g) else pct(g),
        'Earnings drive the share price over time. 10-25% a year is the sweet spot; above 50% '
        'is rarely sustainable.')
    de = d.get('debtToEquity')
    add('Low debt', 'na' if pd.isna(de) else 'pass' if de < 50 else 'warn' if de <= 100 else 'fail',
        '–' if pd.isna(de) else f"{de:.0f}% of equity",
        'A company with little debt can survive a bad year; heavy borrowing turns a slump into '
        'a crisis. (Banks report no debt-to-equity.)')
    nc = d.get('netCash')
    add('Net cash', 'na' if pd.isna(nc) else 'pass' if nc > 0 else 'fail',
        '–' if pd.isna(nc) else bn(nc),
        'Cash minus debt is a cushion under the share price.')
    fcf = d.get('freeCashflow')
    add('Free cash flow positive', 'na' if pd.isna(fcf) else 'pass' if fcf > 0 else 'fail',
        '–' if pd.isna(fcf) else bn(fcf),
        'Cash left after investment pays dividends, buybacks and growth without borrowing.')
    pe, m_pe = d.get('trailingPE'), med.get('trailingPE')
    add('P/E below the portfolio median', 'na' if pd.isna(pe) or pe <= 0 or pd.isna(m_pe) else
        'pass' if pe <= m_pe else 'warn' if pe <= 1.5 * m_pe else 'fail',
        '–' if pd.isna(pe) or pe <= 0 else f"{pe:.1f} vs {m_pe:.1f}",
        "Don't overpay: compare the P/E with similar companies and with the growth rate.")
    pm, m_pm = d.get('profitMargins'), med.get('profitMargins')
    add('Margin above the portfolio median', 'na' if pd.isna(pm) or pd.isna(m_pm) else
        'pass' if pm >= m_pm else 'warn' if pm > 0 else 'fail',
        '–' if pd.isna(pm) else f"{pct(pm)} vs {pct(m_pm)}",
        'A high-margin company survives a downturn better than a low-margin one.')
    cat, dy = d.get('lynchCategory'), d.get('dividendYield')
    if cat in ('Slow Grower', 'Stalwart'):
        add('Pays a dividend', 'pass' if pd.notna(dy) and dy > 0 else 'fail',
            '–' if pd.isna(dy) else pct(dy),
            f"{cat}s are owned for steady returns, so the dividend is part of the case.")
    else:
        add('Pays a dividend', 'na', '–' if pd.isna(dy) else pct(dy),
            'Not required for fast growers or turnarounds: they should reinvest.')

    applicable = [c for c in checks if c['status'] != 'na']
    passed = sum(c['status'] == 'pass' for c in applicable)
    score = passed / len(applicable) if applicable else float('nan')
    verdict = ('Strong Lynch fit' if score >= 0.75 else 'Mixed: research the story' if score >= 0.5
               else 'Weak fit' if score == score else 'Not enough data')
    return dict(checks=checks, passed=passed, applicable=len(applicable), score=score,
                verdict=verdict)


def notebook_fin_data_df(df: pd.DataFrame) -> pd.DataFrame:
    """The notebook's `fin_data_df` layout: metrics as rows, tickers as columns."""
    cols = [c for c in df.columns if c in _FINANCIAL_DATA_COLS]
    return df[cols].T


_FINANCIAL_DATA_COLS = [
    'maxAge', 'currentPrice', 'targetHighPrice', 'targetLowPrice', 'targetMeanPrice',
    'targetMedianPrice', 'recommendationMean', 'recommendationKey',
    'numberOfAnalystOpinions', 'totalCash', 'totalCashPerShare', 'ebitda', 'totalDebt',
    'quickRatio', 'currentRatio', 'totalRevenue', 'debtToEquity', 'revenuePerShare',
    'returnOnAssets', 'returnOnEquity', 'grossProfits', 'freeCashflow',
    'operatingCashflow', 'earningsGrowth', 'revenueGrowth', 'grossMargins',
    'ebitdaMargins', 'operatingMargins', 'profitMargins', 'financialCurrency']


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def clustering_features(df: pd.DataFrame, include_valuation: bool) -> list[str]:
    base = [c for c in _FINANCIAL_DATA_COLS
            if c not in DROP_COLS and c != 'debtToEquity' and c in df.columns]
    feats = base + ['equityToDebt']  # notebook: debtToEquity -> 1/debtToEquity
    if include_valuation:
        feats += VALUATION_FEATURES
    return feats


def _rank_score(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Average percentile rank (0-100) across columns, ignoring missing values."""
    cols = [c for c in cols if c in df.columns]
    return df[cols].rank(pct=True).mean(axis=1, skipna=True).fillna(0.5) * 100


AUTO_K_RANGE = range(3, 7)   # k = 2 would label every stock Long or Short (no Neutral)
# Two clusters whose average Value+Quality scores (0-100) are closer than this are a near-tie.
# A near-tie would let a small data refresh swap the whole Long (or Short) list, so it is
# decided by Lynch's own yardstick instead: the lower median PEG is Long, the higher is Short.
TIE_MARGIN = 2.0


def min_group_size(n: int) -> int:
    """Smallest acceptable Long / Short list: 3 for a Dow-sized portfolio, less for tiny ones."""
    return 3 if n >= 15 else max(1, n // 5)


def run_clustering(df: pd.DataFrame, k: int | str = 4, fill: str = 'zero',
                   include_valuation: bool = False, rule: str = 'rank',
                   space: str = 'fundamentals', random_state: int = 100) -> dict:
    """K-Means on scaled fundamentals; label clusters Long / Short / Neutral.

    k: number of clusters, or 'auto' -> try k = 3..6 and keep the best silhouette score
       among the k values whose Long and Short lists both have at least `min_group_size`
       stocks (falls back to the best silhouette if none qualifies).
    fill: 'zero' (notebook) or 'median'.
    rule: 'rank'     -> best cluster by mean Value+Quality score is Long, worst is Short
                        (near-ties within TIE_MARGIN points are decided by median PEG)
          'notebook' -> cluster 3 is Long, cluster 2 is Short (original hard-coded rule)
    space: 'fundamentals' -> cluster on all Min-Max-scaled fundamentals (notebook)
           'scores'       -> cluster on the 2-D (Value score, Quality score) plane
    """
    scores = pd.DataFrame(index=df.index)
    scores['valueScore'] = _rank_score(df, VALUE_FEATURES)
    scores['qualityScore'] = _rank_score(df, QUALITY_FEATURES)
    scores['lynchScore'] = (scores['valueScore'] + scores['qualityScore']) / 2

    if space == 'scores':
        feats = ['valueScore', 'qualityScore']
        filled = scores[feats]
    else:
        feats = clustering_features(df, include_valuation)
        raw = df[feats].replace([np.inf, -np.inf], np.nan)
        filled = raw.fillna(0) if fill == 'zero' else raw.fillna(raw.median()).fillna(0)
    X = MinMaxScaler().fit_transform(filled.to_numpy())
    peg = (df['peg'].where(df['peg'] > 0) if 'peg' in df.columns
           else pd.Series(np.nan, index=df.index))      # only positive PEGs are meaningful
    n = len(df)
    need = min_group_size(n)

    candidates = [c for c in AUTO_K_RANGE if c <= n - 1] or [max(1, min(2, n - 1))]
    if k != 'auto':
        candidates = [max(1, min(int(k), n))]
    fits = {c: _fit(X, scores, peg, c, rule, random_state) for c in candidates}
    if k == 'auto':
        ok = [c for c, f in fits.items() if len(f['long']) >= need and len(f['short']) >= need]
        pool = ok or list(fits)
        best_k = max(pool, key=lambda c: (fits[c]['silhouette'], -c))
    else:
        best_k = candidates[0]
    # silhouette for every k (for the chart), cheap at this size
    k_scores = []
    for c in range(2, min(8, n)):
        f = fits.get(c) or _fit(X, scores, peg, c, rule, random_state)
        k_scores.append({'k': c, 'silhouette': f['silhouette'], 'long': len(f['long']),
                         'short': len(f['short']),
                         'eligible': c in AUTO_K_RANGE and len(f['long']) >= need
                         and len(f['short']) >= need})
    out = fits[best_k]
    out.update(features=feats, X=X, k=best_k, auto=k == 'auto', min_group=need,
               k_scores=pd.DataFrame(k_scores))
    return out


def label_clusters(summary: pd.DataFrame, rule: str = 'rank',
                   margin: float = TIE_MARGIN) -> tuple:
    """Pick the Long and Short clusters from a per-cluster summary.

    summary needs 'lynchScore' (mean Value+Quality) and 'medianPEG' per cluster ('size'
    optional). PEG only breaks ties between clusters that each hold at most half the stocks:
    a cluster with most of the portfolio is the market average, not a pick list.
    Returns (long_cluster, short_cluster, tie_breaks); tie_breaks lists every near-tie
    that median PEG decided, for the UI and the chat-bot to explain.
    """
    if rule == 'notebook':
        return 3, 2, []
    order = summary['lynchScore'].sort_values(ascending=False).index.tolist()
    size = summary['size'] if 'size' in summary.columns else pd.Series(0, index=summary.index)
    half = size.sum() / 2
    tie_breaks = []

    def decide(side, a, b):
        """a = the score winner, b = the runner-up; returns the cluster that gets the label."""
        sa, sb = summary.at[a, 'lynchScore'], summary.at[b, 'lynchScore']
        pa, pb = summary.at[a, 'medianPEG'], summary.at[b, 'medianPEG']
        if (abs(sa - sb) >= margin or pd.isna(pa) or pd.isna(pb) or pa == pb
                or max(size[a], size[b]) > half):
            return a
        chosen = (b if pb < pa else a) if side == 'Long' else (b if pb > pa else a)
        tie_breaks.append(dict(side=side, clusters=(int(a), int(b)), scores=(float(sa), float(sb)),
                               pegs=(float(pa), float(pb)), chosen=int(chosen)))
        return chosen

    long_c = decide('Long', order[0], order[1]) if len(order) >= 2 else order[0]
    rest = [c for c in order if c != long_c]
    short_c = None
    if len(rest) == 1:
        short_c = rest[0]
    elif len(rest) >= 2:
        short_c = decide('Short', rest[-1], rest[-2])
    return long_c, short_c, tie_breaks


def _fit(X: np.ndarray, scores: pd.DataFrame, peg: pd.Series, k: int, rule: str,
         random_state: int) -> dict:
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)
    out = scores.copy()
    out.insert(0, 'cluster', labels)

    summary = (out.groupby('cluster')[['valueScore', 'qualityScore', 'lynchScore']]
               .mean().assign(size=out.groupby('cluster').size()))
    summary['medianPEG'] = peg.groupby(out['cluster']).median().reindex(summary.index)
    long_c, short_c, tie_breaks = label_clusters(summary, rule)

    def signal(c):
        if c == long_c:
            return 'Long'
        if c == short_c:
            return 'Short'
        return 'Neutral'

    out['signal'] = out['cluster'].map(signal)
    summary['signal'] = [signal(c) for c in summary.index]
    sil = (float(silhouette_score(X, labels)) if 2 <= len(set(labels)) <= len(X) - 1
           else float('nan'))
    return {
        'result': out,
        'summary': summary,
        'long': out.index[out['signal'] == 'Long'].tolist(),
        'short': out.index[out['signal'] == 'Short'].tolist(),
        'inertia': model.inertia_,
        'silhouette': sil,
        'tie_breaks': tie_breaks,
    }
