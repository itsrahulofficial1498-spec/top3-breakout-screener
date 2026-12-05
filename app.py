import streamlit as st
from engine import get_top_100_tickers, run_backtest, run_live_scan

st.set_page_config(page_title="Top-3 Breakout Screener", layout="wide")

st.title("Top-3 Momentum Breakout Screener (>=5% Target)")
st.caption("Evaluates 1D, 1W, and 1M performance, volume, volatility, fundamentals, and earnings proximity.")

st.sidebar.header("Universe & Risk Filters")
market_choice = st.sidebar.selectbox("Market Universe", ["NIFTY 100", "US Sample"])
currency = "₹" if market_choice == "NIFTY 100" else "$"

enforce_fund = st.sidebar.checkbox("Apply Fundamental & Earnings Filter", value=True)
skip_earn_days = st.sidebar.slider("Exclude Earnings Within (Days)", min_value=0, max_value=14, value=5)

tab_live, tab_backtest = st.tabs(["Top-3 Live Scanner", "2-Year Backtest"])

with tab_live:
    if st.button("Scan Top 100 Stocks", type="primary"):
        with st.spinner("Scanning 1D/1W/1M trends, RVOL, ATR, fundamentals, and earnings dates..."):
            tickers = get_top_100_tickers(market_choice)
            ranked_df = run_live_scan(
                tickers,
                enforce_fundamentals=enforce_fund,
                skip_earnings_days=skip_earn_days
            )

        if ranked_df.empty:
            st.warning("No stocks passed all filters today. Try loosening the earnings window or unchecking fundamental filters.")
        else:
            top_3 = ranked_df.head(3)
            st.subheader("Top 3 High-Score Candidates")

            cols = st.columns(3)
            for idx, (_, row) in enumerate(top_3.iterrows()):
                target_px = round(float(row["Price"]) * 1.05, 2)
                sl_px = round(float(row["Price"]) * 0.975, 2)
                with cols[idx]:
                    st.metric(
                        label=f"#{idx + 1} {row['Ticker']} (Score: {row['Breakout Score']}/100)",
                        value=f"{currency}{row['Price']:,.2f}",
                        delta=f"1D: +{row['1D %']}% | 1W: +{row['1W %']}% | 1M: +{row['1M %']}%"
                    )
                    st.markdown(
                        f"- **Multi-Timeframe Trend:** 1M **+{row['1M %']}%**, 1W **+{row['1W %']}%**, 1D **+{row['1D %']}%**.\n"
                        f"- **Volume & Range:** RVOL **{row['RVOL']}x**, ATR **{row['ATR %']}%**, IBS **{row['IBS']}**, RSI **{row['RSI']}**.\n"
                        f"- **Fundamentals:** ROE **{row['ROE %']}%** | EPS Growth **{row['EPS Growth %']}%** | D/E **{row['Debt/Eq']}**.\n"
                        f"- **Reference Levels:** +5% Target **{currency}{target_px:,.2f}** | -2.5% Stop **{currency}{sl_px:,.2f}**."
                    )

            with st.expander("All Filtered Candidates"):
                st.dataframe(ranked_df, use_container_width=True)

with tab_backtest:
    st.subheader("Historical Simulation")
    c1, c2, c3 = st.columns(3)
    hold_days = c1.number_input("Holding Days", min_value=3, max_value=15, value=7)
    target_pct = c2.number_input("Target Gain (%)", min_value=2.0, max_value=15.0, value=5.0, step=0.5)
    stop_loss_pct = c3.number_input("Stop-Loss (%)", min_value=1.0, max_value=8.0, value=2.5, step=0.5)

    if st.button("Run Backtest"):
        with st.spinner("Running 2-year historical simulation..."):
            tickers = get_top_100_tickers(market_choice)
            trades_df, bt_data = run_backtest(
                tickers,
                lookback_period="2y",
                hold_days=int(hold_days),
                target_pct=float(target_pct),
                stop_loss_pct=float(stop_loss_pct)
            )

        if trades_df.empty:
            st.warning("Not enough historical signals were generated for the selected settings.")
        else:
            stats = bt_data["stats"]
            m_cols = st.columns(len(stats))
            for i, (k, v) in enumerate(stats.items()):
                m_cols[i].metric(label=k, value=v)

            curve_df = bt_data["curve"].set_index("Date")["Equity"]
            st.line_chart(curve_df)
            st.dataframe(trades_df, use_container_width=True)
