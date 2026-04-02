
import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.optimize import minimize

#UI
st.set_page_config(page_title="Indian Stock Portfolio Dashboard", layout="wide")
st.title("📊 Indian Stock Risk & Return Dashboard")

st.sidebar.header("⚙ Configuration")

# ------------------------------
#  User Inputs
# ------------------------------
tickers = st.sidebar.multiselect(
    "Select Stocks:",
    ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "LT.NS", "SBIN.NS", "HINDUNILVR.NS"],
    default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
)

start = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end = st.sidebar.date_input("End Date", pd.to_datetime("2025-01-01"))
risk_free_rate = st.sidebar.number_input("Risk-Free Rate (Annual)", value=0.06, step=0.01)

# ------------------------------
# 📥 Fetch Data
# ------------------------------
if tickers:
    st.info("Fetching data from Yahoo Finance...")
    data = yf.download(tickers, start=start, end=end)["Close"].dropna()
    st.success("Data fetched successfully!")

    st.subheader("📈 Price Trend")
    st.line_chart(data)

    # ------------------------------
    #  Return Calculations
    # ------------------------------
    returns = data.pct_change().dropna()
    annual_returns = returns.mean() * 252
    annual_volatility = returns.std() * np.sqrt(252)
    cov_matrix = returns.cov() * 252

    st.subheader("📊 Annualised Metrics")
    st.dataframe(pd.DataFrame({
        "Annual Return": annual_returns,
        "Volatility (Risk)": annual_volatility
    }).style.format("{:.2%}"))

    # ------------------------------
    #  Risk vs Return Scatter
    # ------------------------------
    df_plot = pd.DataFrame({
        "Stock": annual_returns.index,
        "Return": annual_returns.values,
        "Risk": annual_volatility.values
    })
    fig = px.scatter(df_plot, x="Risk", y="Return", text="Stock",
                     title="Risk vs Return (Annualised)", size="Return", color="Risk")
    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------
    #  Correlation Heatmap
    # ------------------------------
    st.subheader("🔗 Correlation Heatmap")
    fig2, ax = plt.subplots()
    sns.heatmap(returns.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig2)

    # ------------------------------
    # Portfolio Construction
    # ------------------------------
    st.subheader("💼 Portfolio Construction")

    weights = []
    for stock in tickers:
        w = st.slider(f"Weight for {stock}", 0.0, 1.0, 1.0 / len(tickers))
        weights.append(w)
    weights = np.array(weights)

    if np.sum(weights) != 1.0:
        st.warning("⚠ Weights must sum to 1.0 for a valid portfolio.")
    else:
        port_return = np.dot(weights, annual_returns)
        port_risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        sharpe = (port_return - risk_free_rate) / port_risk

        col1, col2, col3 = st.columns(3)
        col1.metric("Portfolio Return", f"{port_return*100:.2f}%")
        col2.metric("Portfolio Risk", f"{port_risk*100:.2f}%")
        col3.metric("Sharpe Ratio", f"{sharpe:.2f}")

    # ------------------------------
    #  Portfolio Optimisation
    # ------------------------------
    st.subheader("🎯 Portfolio Optimisation (Efficient Frontier)")

    def portfolio_performance(weights, returns):
        port_ret = np.dot(weights, returns.mean() * 252)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return port_ret, port_vol

    def neg_sharpe(weights, returns, rf):
        ret, vol = portfolio_performance(weights, returns)
        return -(ret - rf) / vol

    def min_vol(weights, returns):
        _, vol = portfolio_performance(weights, returns)
        return vol

    num_assets = len(tickers)
    init_weights = num_assets * [1. / num_assets]
    bounds = tuple((0, 1) for _ in range(num_assets))
    constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

    # Optimisation
    opt_sharpe = minimize(neg_sharpe, init_weights, args=(returns, risk_free_rate),
                          method='SLSQP', bounds=bounds, constraints=constraints)
    opt_minvol = minimize(min_vol, init_weights, args=(returns,),
                          method='SLSQP', bounds=bounds, constraints=constraints)

    max_sharpe_w = opt_sharpe.x
    min_vol_w = opt_minvol.x

    sharpe_ret, sharpe_vol = portfolio_performance(max_sharpe_w, returns)
    min_ret, min_vol = portfolio_performance(min_vol_w, returns)

    col1, col2 = st.columns(2)
    col1.metric("Max Sharpe Portfolio Return", f"{sharpe_ret*100:.2f}%")
    col1.metric("Risk (Volatility)", f"{sharpe_vol*100:.2f}%")
    col2.metric("Min Risk Portfolio Return", f"{min_ret*100:.2f}%")
    col2.metric("Risk (Volatility)", f"{min_vol*100:.2f}%")

    # Display Weights
    st.write("📋 Optimised Portfolio Weights")
    st.dataframe(pd.DataFrame({
        "Max Sharpe Portfolio": max_sharpe_w,
        "Min Risk Portfolio": min_vol_w
    }, index=tickers).style.format("{:.2%}"))

    # ------------------------------
    #  Efficient Frontier Plot
    # ------------------------------
    port_returns, port_vols = [], []
    for _ in range(2000):
        w = np.random.random(num_assets)
        w /= np.sum(w)
        r, v = portfolio_performance(w, returns)
        port_returns.append(r)
        port_vols.append(v)

    fig3, ax = plt.subplots()
    ax.scatter(port_vols, port_returns, alpha=0.3, label="Random Portfolios")
    ax.scatter(sharpe_vol, sharpe_ret, color="red", s=200, marker="*", label="Max Sharpe")
    ax.scatter(min_vol, min_ret, color="blue", s=200, marker="*", label="Min Volatility")
    ax.set_xlabel("Risk (Volatility)")
    ax.set_ylabel("Expected Return")
    ax.set_title("Efficient Frontier")
    ax.legend()
    st.pyplot(fig3)

else:
    st.warning("Please select at least one stock to begin analysis.")