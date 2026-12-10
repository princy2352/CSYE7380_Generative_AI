"""Price history and simple backtests.

1. Portfolio backtest: equal-weight portfolios of the model's Long picks, Short picks,
   all selected stocks, a long-short spread and a benchmark ETF (DIA / SPY).
   Note: the picks come from *today's* fundamentals, so testing them on past prices has
   look-ahead bias. The UI says so.
2. Moving-average crossover on one stock: hold when SMA(fast) > SMA(slow), else cash.
   The signal is shifted one day (trade on the next close), so it uses only past data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from yahooquery import Ticker

TRADING_DAYS = 252


def load_prices(tickers: list[str], period: str = '3y') -> pd.DataFrame:
    """Daily adjusted close, one column per ticker."""
    h = Ticker(list(tickers), asynchronous=True).history(period=period, interval='1d')
    if not isinstance(h, pd.DataFrame) or h.empty:
        raise RuntimeError('Yahoo returned no price history.')
    h = h.reset_index()
    h['date'] = pd.to_datetime(h['date'], utc=True).dt.tz_localize(None).dt.normalize()
    col = 'adjclose' if 'adjclose' in h.columns else 'close'
    px = h.pivot_table(index='date', columns='symbol', values=col).sort_index()
    return px.ffill().dropna(how='all')


def equal_weight(prices: pd.DataFrame, rebalance: str = 'M') -> pd.Series:
    """Daily returns of an equal-weight portfolio.

    rebalance: 'D' daily, 'M' monthly, 'Q' quarterly, 'none' buy & hold.
    Between rebalance dates the weights drift with prices.
    """
    prices = prices.dropna(axis=1, how='all')
    rets = prices.pct_change().fillna(0.0)
    if rebalance == 'D':
        return rets.mean(axis=1).iloc[1:]
    if rebalance == 'none':
        groups = pd.Series(0, index=rets.index)
    else:
        groups = rets.index.to_period('M' if rebalance == 'M' else 'Q')
    out = []
    for _, r in rets.groupby(groups):
        growth = (1 + r).cumprod()             # value of $1 in each stock since rebalance
        value = growth.mean(axis=1)            # equal weights at the start of the period
        prev = value.shift(1).fillna(1.0)
        out.append(value / prev - 1)
    return pd.concat(out).iloc[1:]


def metrics(rets: pd.Series, rf: float = 0.0) -> dict:
    rets = rets.dropna()
    if rets.empty:
        return {}
    curve = (1 + rets).cumprod()
    years = len(rets) / TRADING_DAYS
    vol = rets.std() * np.sqrt(TRADING_DAYS)
    excess = rets.mean() * TRADING_DAYS - rf
    dd = curve / curve.cummax() - 1
    return {
        'Total return': curve.iloc[-1] - 1,
        'CAGR': curve.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        'Volatility': vol,
        'Sharpe': excess / vol if vol > 0 else np.nan,
        'Max drawdown': dd.min(),
        'Best day': rets.max(),
        'Worst day': rets.min(),
    }


def drawdown(rets: pd.Series) -> pd.Series:
    curve = (1 + rets).cumprod()
    return curve / curve.cummax() - 1


def sma_crossover(price: pd.Series, fast: int = 50, slow: int = 200,
                  cost_bps: float = 5.0) -> pd.DataFrame:
    """Long when SMA(fast) > SMA(slow), otherwise cash. Returns a daily frame."""
    price = price.dropna()
    df = pd.DataFrame({'price': price})
    df['fast'] = price.rolling(fast).mean()
    df['slow'] = price.rolling(slow).mean()
    df['signal'] = (df['fast'] > df['slow']).astype(float)
    df.loc[df['slow'].isna(), 'signal'] = 0.0
    df['position'] = df['signal'].shift(1).fillna(0.0)          # act on the next day
    df['ret'] = price.pct_change().fillna(0.0)
    trades = df['position'].diff().abs().fillna(df['position'])
    df['strategy'] = df['position'] * df['ret'] - trades * cost_bps / 1e4
    df['trade'] = df['signal'].diff().fillna(0.0)               # +1 buy, -1 sell (signal day)
    return df.iloc[slow - 1:] if len(df) >= slow else df   # from the first full SMA
