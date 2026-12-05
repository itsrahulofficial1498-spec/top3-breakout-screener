 from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

NIFTY_100_TICKERS = [
    "ABB.NS", "ACC.NS", "ADANIENSOL.NS", "ADANIENT.NS", "ADANIGREEN.NS",
    "ADANIPORTS.NS", "AMBUJACEM.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "DMART.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BAJAJHLDNG.NS",
    "BANKBARODA.NS", "BEL.NS", "BERGEPAINT.NS", "BHARATFORG.NS", "BHARTIARTL.NS",
    "BHEL.NS", "BPCL.NS", "BRITANNIA.NS", "CANBK.NS", "CGPOWER.NS",
    "CHOLAFIN.NS", "CIPLA.NS", "COALINDIA.NS", "COLPAL.NS", "CONCOR.NS",
    "DABUR.NS", "DIVISLAB.NS", "DLF.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "GAIL.NS", "GODREJCP.NS", "GRASIM.NS", "HAL.NS", "HAVELLS.NS",
    "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS", "HINDALCO.NS",
    "HINDPETRO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "ICICIGI.NS", "ICICIPRULI.NS",
    "INDHOTEL.NS", "INDIANB.NS", "INDIGO.NS", "INDUSINDBK.NS", "INFY.NS",
    "IOC.NS", "IRCTC.NS", "IRFC.NS", "ITC.NS", "JINDALSTEL.NS",
    "JIOFIN.NS", "JSWENERGY.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LICI.NS",
    "LODHA.NS", "LT.NS", "LTIM.NS", "M&M.NS", "MARICO.NS",
    "MARUTI.NS", "MAXHEALTH.NS", "MAZDOCK.NS", "MOTHERSON.NS", "MPHASIS.NS",
    "NHPC.NS", "NMDC.NS", "NTPC.NS", "OBEROIRLTY.NS", "OFSS.NS",
    "OIL.NS", "ONGC.NS", "PAGEIND.NS", "PAYTM.NS", "PERSISTENT.NS",
    "PFC.NS", "PIDILITIND.NS", "PIIND.NS", "PNB.NS", "POLICYBZR.NS",
    "POWERGRID.NS", "RECLTD.NS", "RELIANCE.NS", "SBICARD.NS", "SBILIFE.NS",
    "SBIN.NS", "SHREECEM.NS", "SIEMENS.NS", "SOLARINDS.NS", "SONACOMS.NS",
    "SRF.NS", "SUNPHARMA.NS", "SUPREMEIND.NS", "TATACONSUM.NS", "TATAELXSI.NS",
    "TATAPOWER.NS", "TATASTEEL.NS", "TCS.NS", "TECHM.NS", "TITAN.NS",
    "TORNTPHARM.NS", "TRENT.NS", "TVSMOTOR.NS", "ULTRACEMCO.NS", "UNIONBANK.NS",
    "UNITDSPR.NS", "VBL.NS", "VEDL.NS", "WIPRO.NS", "ZOMATO.NS"
]

US_SAMPLE_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY",
    "AVGO", "JPM", "TSLA", "WMT", "UNH", "XOM", "V", "MA",
    "PG", "JNJ", "ORCL", "COST", "HD", "ABBV"
]


def get_top_100_tickers(market="NIFTY 100"):
    if market == "NIFTY 100":
        return sorted(list(set(NIFTY_100_TICKERS)))
    return sorted(list(set(US_SAMPLE_TICKERS)))


def _extract_ticker_df(raw, ticker):
    """Safely extracts a single ticker's OHLCV DataFrame across yfinance versions."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        level1 = raw.columns.get_level_values(1)
        if ticker in level0:
            df = raw[ticker].copy()
        elif ticker in level1:
            df = raw.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    else:
        df = raw.copy()

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in required):
        return pd.DataFrame()
    return df[required].dropna()


def check_fundamentals_and_events(ticker_symbol, skip_earnings_days=5):
    try:
        tk = yf.Ticker(ticker_symbol)
        info = tk.info or {}

        roe = info.get("returnOnEquity")
        earnings_growth = info.get("earningsGrowth")
        debt_to_equity = info.get("debtToEquity")

        if isinstance(roe, (int, float)) and roe < 0.10:
            return False, "Low ROE", {}
        if isinstance(debt_to_equity, (int, float)) and debt_to_equity > 200:
            return False, "High Debt", {}

        cal = tk.calendar
        earnings_dates = []
        if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
            raw_dates = cal["Earnings Date"]
            earnings_dates = raw_dates if isinstance(raw_dates, (list, tuple)) else [raw_dates]
        elif isinstance(cal, pd.DataFrame) and not cal.empty and "Earnings Date" in cal.index:
            earnings_dates = list(cal.loc["Earnings Date"].dropna())

        for dt_val in earnings_dates:
            ts = pd.to_datetime(dt_val, errors="coerce")
            if pd.notna(ts):
                if getattr(ts, "tzinfo", None) is not None:
                    ts = ts.tz_convert(None)
                days_to_earn = (ts.to_pydatetime() - datetime.now()).days
                if 0 <= days_to_earn <= skip_earnings_days:
                    return False, f"Earnings in {days_to_earn}d", {}

        return True, "Passed", {
            "ROE %": round(roe * 100, 1) if isinstance(roe, (int, float)) else "N/A",
            "EPS Growth %": round(earnings_growth * 100, 1) if isinstance(earnings_growth, (int, float)) else "N/A",
            "Debt/Eq": round(debt_to_equity / 100, 2) if isinstance(debt_to_equity, (int, float)) else "N/A",
        }
    except Exception:
        return True, "Fallback", {"ROE %": "N/A", "EPS Growth %": "N/A", "Debt/Eq": "N/A"}


def score_single_row(ret_1d, ret_1w, ret_1m, rvol, atr_pct, ibs, rsi):
    vals = [ret_1d, ret_1w, ret_1m, rvol, atr_pct, ibs, rsi]
    if any(v is None or pd.isna(v) or np.isinf(v) for v in vals):
        return 0.0
    if not (ret_1d > 0 and ret_1w > 0 and ret_1m > 0 and atr_pct >= 1.4):
        return 0.0

    trend_score = 0
    if 0.8 <= ret_1d <= 4.0:
        trend_score += 12
    elif ret_1d > 4.0:
        trend_score += 6
    if 2.0 <= ret_1w <= 10.0:
        trend_score += 11
    if 4.0 <= ret_1m <= 20.0:
        trend_score += 12

    vol_score = min(30.0, max(0.0, (rvol - 0.8) * 20.0))
    atr_score = min(12.0, (atr_pct / 2.5) * 12.0)
    ibs_score = float(np.clip(ibs, 0.0, 1.0)) * 8.0
    rsi_score = 15.0 if 55.0 <= rsi <= 72.0 else (8.0 if 48.0 <= rsi < 55.0 else 3.0)

    return round(trend_score + vol_score + atr_score + ibs_score + rsi_score, 1)


def run_live_scan(tickers, enforce_fundamentals=True, skip_earnings_days=5):
    raw = yf.download(tickers, period="3mo", interval="1d", group_by="ticker", progress=False, threads=True)
    candidates = []

    for ticker in tickers:
        try:
            df = _extract_ticker_df(raw, ticker)
            if len(df) < 25:
                continue

            close = df["Close"].astype(float)
            high = df["High"].astype(float)
            low = df["Low"].astype(float)
            vol = df["Volume"].astype(float)

            curr_price = float(close.iloc[-1])
            p_1d = float(close.iloc[-2])
            p_1w = float(close.iloc[-6])
            p_1m = float(close.iloc[-22])
            if min(curr_price, p_1d, p_1w, p_1m) <= 0:
                continue

            ret_1d = ((curr_price - p_1d) / p_1d) * 100.0
            ret_1w = ((curr_price - p_1w) / p_1w) * 100.0
            ret_1m = ((curr_price - p_1m) / p_1m) * 100.0

            avg_vol_20 = float(vol.iloc[-21:-1].mean())
            rvol = (float(vol.iloc[-1]) / avg_vol_20) if avg_vol_20 > 0 else 1.0

            tr = pd.concat([
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs()
            ], axis=1).max(axis=1)
            atr_14 = float(tr.rolling(14).mean().iloc[-1])
            atr_pct = (atr_14 / curr_price) * 100.0

            day_range = float(high.iloc[-1] - low.iloc[-1])
            ibs = float((close.iloc[-1] - low.iloc[-1]) / day_range) if day_range > 0 else 0.5

            delta = close.diff()
            gain = delta.clip(lower=0.0).rolling(14).mean()
            loss = (-delta.clip(upper=0.0)).rolling(14).mean()
            rs = gain / loss.replace(0.0, np.nan)
            rsi_series = 100.0 - (100.0 / (1.0 + rs))
            rsi = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 60.0

            score = score_single_row(ret_1d, ret_1w, ret_1m, rvol, atr_pct, ibs, rsi)
            if score > 0:
                candidates.append({
                    "FullTicker": ticker,
                    "Ticker": ticker.replace(".NS", ""),
                    "Price": round(curr_price, 2),
                    "1D %": round(ret_1d, 2),
                    "1W %": round(ret_1w, 2),
                    "1M %": round(ret_1m, 2),
                    "RVOL": round(rvol, 2),
                    "ATR %": round(atr_pct, 2),
                    "RSI": round(rsi, 1),
                    "IBS": round(ibs, 2),
                    "Breakout Score": score
                })
        except Exception:
            continue

    df_cand = pd.DataFrame(candidates)
    if df_cand.empty:
        return df_cand

    df_cand = df_cand.sort_values(by="Breakout Score", ascending=False).reset_index(drop=True)

    final_rows = []
    for _, row in df_cand.head(15).iterrows():
        if enforce_fundamentals:
            passed, _, fund_metrics = check_fundamentals_and_events(
                row["FullTicker"], skip_earnings_days=skip_earnings_days
            )
            if not passed:
                continue
        else:
            fund_metrics = {"ROE %": "Skipped", "EPS Growth %": "Skipped", "Debt/Eq": "Skipped"}

        row_dict = row.to_dict()
        row_dict.update(fund_metrics)
        final_rows.append(row_dict)

    return pd.DataFrame(final_rows)


def run_backtest(tickers, lookback_period="2y", hold_days=7, target_pct=5.0, stop_loss_pct=2.5):
    raw = yf.download(tickers, period=lookback_period, interval="1d", group_by="ticker", progress=False, threads=True)
    feature_frames = {}

    for ticker in tickers:
        try:
            df = _extract_ticker_df(raw, ticker)
            if len(df) < 60:
                continue

            close = df["Close"].astype(float)
            high = df["High"].astype(float)
            low = df["Low"].astype(float)
            vol = df["Volume"].astype(float)

            out = pd.DataFrame(index=df.index)
            out["Close"] = close
            out["High"] = high
            out["Low"] = low
            out["ret_1d"] = close.pct_change(1) * 100.0
            out["ret_1w"] = close.pct_change(5) * 100.0
            out["ret_1m"] = close.pct_change(21) * 100.0

            vol_base = vol.shift(1).rolling(20).mean().replace(0.0, np.nan)
            out["rvol"] = vol / vol_base

            tr = pd.concat([
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs()
            ], axis=1).max(axis=1)
            out["atr_pct"] = (tr.rolling(14).mean() / close.replace(0.0, np.nan)) * 100.0

            rng = (high - low).replace(0.0, np.nan)
            out["ibs"] = ((close - low) / rng).clip(0.0, 1.0)

            delta = close.diff()
            gain = delta.clip(lower=0.0).rolling(14).mean()
            loss = (-delta.clip(upper=0.0)).rolling(14).mean().replace(0.0, np.nan)
            out["rsi"] = 100.0 - (100.0 / (1.0 + (gain / loss)))

            out = out.dropna()
            if len(out) >= 35:
                feature_frames[ticker.replace(".NS", "")] = out
        except Exception:
            continue

    if not feature_frames:
        return pd.DataFrame(), {}

    all_dates = sorted(list({dt for frame in feature_frames.values() for dt in frame.index}))
    if len(all_dates) <= 25 + hold_days:
        return pd.DataFrame(), {}

    rebalance_dates = all_dates[25 : -hold_days : hold_days]
    trades = []
    equity = 100.0
    equity_curve = [{"Date": rebalance_dates[0], "Equity": equity}]

    for dt in rebalance_dates:
        daily_scores = []
        for sym, frame in feature_frames.items():
            if dt not in frame.index:
                continue
            pos = frame.index.get_loc(dt)
            if isinstance(pos, slice) or pos + hold_days >= len(frame):
                continue
            row = frame.iloc[pos]
            sc = score_single_row(
                row["ret_1d"], row["ret_1w"], row["ret_1m"],
                row["rvol"], row["atr_pct"], row["ibs"], row["rsi"]
            )
            if sc > 0:
                daily_scores.append((sym, sc, pos))

        daily_scores.sort(key=lambda x: x[1], reverse=True)
        top_3 = daily_scores[:3]
        if not top_3:
            continue

        window_returns = []
        for sym, sc, pos in top_3:
            frame = feature_frames[sym]
            entry_price = float(frame["Close"].iloc[pos])
            if entry_price <= 0:
                continue
            future_slice = frame.iloc[pos + 1 : pos + 1 + hold_days]
            if future_slice.empty:
                continue

            max_high = float(future_slice["High"].max())
            min_low = float(future_slice["Low"].min())
            exit_close = float(future_slice["Close"].iloc[-1])

            max_upside_pct = ((max_high - entry_price) / entry_price) * 100.0
            max_drawdown_pct = ((min_low - entry_price) / entry_price) * 100.0

            if max_drawdown_pct <= -stop_loss_pct:
                realized_ret = -float(stop_loss_pct)
                outcome = "Stop-Loss Hit"
            elif max_upside_pct >= target_pct:
                realized_ret = float(target_pct)
                outcome = f"Target >={target_pct}% Hit"
            else:
                realized_ret = ((exit_close - entry_price) / entry_price) * 100.0
                outcome = "Time Exit"

            window_returns.append(realized_ret)
            trades.append({
                "Signal Date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                "Ticker": sym,
                "Score": sc,
                "Max High %": round(max_upside_pct, 2),
                "Realized %": round(realized_ret, 2),
                "Outcome": outcome
            })

        if window_returns:
            avg_period_ret = float(np.mean(window_returns))
            equity *= (1.0 + avg_period_ret / 100.0)
            equity_curve.append({"Date": dt, "Equity": round(equity, 2)})

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return trades_df, {}

    hit_target_rate = float((trades_df["Max High %"] >= target_pct).mean() * 100.0)
    win_rate = float((trades_df["Realized %"] > 0).mean() * 100.0)
    stats = {
        "Total Signals": len(trades_df),
        f"Reached >={target_pct}%": f"{hit_target_rate:.1f}%",
        "Net Win Rate": f"{win_rate:.1f}%",
        "Avg Trade Return": f"{trades_df['Realized %'].mean():.2f}%",
        "Cumulative Return": f"{equity - 100.0:.1f}%"
    }
    return trades_df, {"stats": stats, "curve": pd.DataFrame(equity_curve)}
