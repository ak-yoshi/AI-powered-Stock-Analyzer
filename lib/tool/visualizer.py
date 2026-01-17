import re
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import date, timedelta

from langchain.tools import tool

mpl.use("Agg")
plt.style.use("dark_background")

def get_ticker_info(ticker: str)->dict:
  ticker_info = yf.Ticker(ticker).info
  if not "symbol" in ticker_info:
    raise RuntimeError("Invalid ticker symbol was specified.")
  return ticker_info

def get_ticker_history(ticker: str, interval: str)->dict:
  ticker_history = yf.Ticker(ticker).history(period="max", interval=interval)
  if ticker_history.empty:
    raise RuntimeError("Invalid ticker symbol was specified.")
  return ticker_history

def get_days_before(period: int|str) -> str:
    if isinstance(period, str):
      if period.endswith(("y", "year", "years")):
        period = int(re.sub(r"[a-zA-Z]", "", period))*365
      elif period.endswith(("m", "mo", "month", "months")):
        period = int(re.sub(r"[a-zA-Z]", "", period))*30
      else:
        period = int(re.sub(r"[a-zA-Z]", "", period))
    base_date = date.today()
    return (base_date - timedelta(days=period)).strftime("%Y-%m-%d")

@tool
def visualize_stock_chart(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  visualize stock chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved stock chart image
  """
  ticker_info = get_ticker_info(ticker)
  ticker_history = get_ticker_history(ticker, interval)
  bottom_list = ticker_history[["Close", "Open"]].min(axis=1)
  height_list = ticker_history[["Close", "Open"]].max(axis=1) - bottom_list
  plus_yerr_list = (ticker_history["High"] - ticker_history["Close"]).values.flatten()
  minus_yerr_list = (ticker_history["Close"] - ticker_history["Low"]).values.flatten()
  plus_yerr_list[plus_yerr_list < 0] = 0
  minus_yerr_list[minus_yerr_list < 0] = 0
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  ax2 = ax.twinx()
  color = ["red" if x > y else "green" for (x, y) in zip(ticker_history["Open"].values, ticker_history["Close"].values)]
  ax.errorbar(ticker_history.index, y=ticker_history["Close"].values.flatten(), yerr=[minus_yerr_list, plus_yerr_list], fmt="none", ecolor="white", linewidth=0.5,capsize=1, zorder=1)
  ax.bar(ticker_history.index, bottom=bottom_list, height=height_list, color=color, width=0.9, zorder=2, edgecolor="white", label="Candlestick")
  ax2.bar(ticker_history.index, ticker_history["Volume"].values.flatten(), color="orange", alpha=0.3, width=0.9, zorder=0, edgecolor="white", label="Volume")
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_ylim(ticker_history["Low"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].min()*0.95, ticker_history["High"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].max()*1.05)
  ax2.set_ylim(0, 2.0*ticker_history["Volume"].loc[ticker_history.index[ticker_history.index > days_before]].max())
  ax.set_xlabel("Date")
  ax.set_ylabel(f"Price [{ticker_info["currency"]}]")
  ax2.set_ylabel("Volume [-]")
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_stock_chart_"+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_stock_chart_"+str(period)+".png"]}

@tool
def visualize_moving_average_chart(ticker: str, period: int|str, windows: list[int|str], interval: str="1d")->dict:
  """
  visualize moving average chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    windows: list of moving-average windows
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved moving average chart image
  """
  ticker_info = get_ticker_info(ticker)
  ticker_history = get_ticker_history(ticker, interval)
  for window in windows:
    ticker_history[f"MA{window}"] = ticker_history["Close"].rolling(window=window).mean()
  bottom_list = ticker_history[["Close", "Open"]].min(axis=1)
  height_list = ticker_history[["Close", "Open"]].max(axis=1) - bottom_list
  plus_yerr_list = (ticker_history["High"] - ticker_history["Close"]).values.flatten()
  minus_yerr_list = (ticker_history["Close"] - ticker_history["Low"]).values.flatten()
  plus_yerr_list[plus_yerr_list < 0] = 0
  minus_yerr_list[minus_yerr_list < 0] = 0
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  color = ["red" if x > y else "green" for (x, y) in zip(ticker_history["Open"].values, ticker_history["Close"].values)]
  ax.errorbar(ticker_history.index, y=ticker_history["Close"].values.flatten(), yerr=[minus_yerr_list, plus_yerr_list], fmt="none", ecolor="white", linewidth=0.5,capsize=1, zorder=1)
  ax.bar(ticker_history.index, bottom=bottom_list, height=height_list, color=color, width=0.9, zorder=2, edgecolor="white", label="Candlestick")
  for index, window in enumerate(windows):
    ax.plot(ticker_history[f"MA{window}"], label=f"MA{window}", color=plt.get_cmap("hsv")(index/len(windows)), linestyle="--", zorder=1)
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_ylim(ticker_history["Low"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].min()*0.95, ticker_history["High"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].max()*1.05)
  ax.set_xlabel("Date")
  ax.set_ylabel(f"Price [{ticker_info["currency"]}]")
  ax.legend()
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_mean_average_period="+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_mean_average_period="+str(period)+".png"]}

@tool
def visualize_moving_average_convergence_divergence_chart(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  visualize moving average convergence divergence chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved moving average convergence divergence chart image
  """
  ticker_history = get_ticker_history(ticker, interval)
  ema12 = ticker_history["Close"].ewm(span=12, adjust=False).mean()
  ema26 = ticker_history["Close"].ewm(span=26, adjust=False).mean()
  ticker_history["MACD"] = ema12 - ema26
  ticker_history["MACD_S"] = ticker_history["MACD"].ewm(span=9, adjust=False).mean()
  ticker_history["MACD_H"] = ticker_history["MACD"] - ticker_history["MACD_S"]
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  ax.plot(ticker_history["MACD"], label="MACD", color="blue")
  ax.plot(ticker_history["MACD_S"], label="Signal Line", color="red")
  ax.bar(ticker_history.index, ticker_history["MACD_H"], label="MACD Histogram", color="gray")
  ax.fill_between(ticker_history.index, 0, ticker_history["MACD_H"], where=ticker_history["MACD_H"] >= 0, facecolor="lightgreen", alpha=0.5)
  ax.fill_between(ticker_history.index, 0, ticker_history["MACD_H"], where=ticker_history["MACD_H"] < 0, facecolor="lightcoral", alpha=0.5)
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_ylim(ticker_history["MACD"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].min()*1.1, ticker_history["MACD"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].max()*1.1)
  ax.set_xlabel("Date")
  ax.set_ylabel("MACD [-]")
  ax.legend()
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_moving_average_convergence_divergence_period="+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_moving_average_convergence_divergence_period="+str(period)+".png"]}

@tool
def visualize_relative_strength_index_chart(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  visualize relative strength index chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved relative strength index chart image
  """
  ticker_history = get_ticker_history(ticker, interval)
  delta = ticker_history["Close"].diff()
  gain = delta.where(delta > 0, 0)
  loss = -delta.where(delta < 0, 0)
  avg_gain = gain.rolling(window=14).mean()
  avg_loss = loss.rolling(window=14).mean()
  rs = avg_gain / avg_loss
  ticker_history["RSI"] = 100 - (100 / (1 + rs))
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  ax.plot(ticker_history["RSI"], label="RSI", color="white", linewidth=2)
  ax.fill_between(ticker_history.index, 0, 100, where=ticker_history["RSI"]>=70, facecolor="lightgreen", alpha=0.5)
  ax.fill_between(ticker_history.index, 0, 100, where=ticker_history["RSI"]<=30, facecolor="lightcoral", alpha=0.5)
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_ylim(0, 100)
  ax.set_xlabel("Date")
  ax.set_ylabel("RSI [-]")
  ax.legend()
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_relative_strength_index_period="+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_relative_strength_index_period="+str(period)+".png"]}

@tool
def visualize_bollinger_bands_chart(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  visualize bollinger bands chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved bollinger bands chart image
  """
  ticker_info = get_ticker_info(ticker)
  ticker_history = get_ticker_history(ticker, interval)
  sma20 = ticker_history["Close"].rolling(window=21).mean()
  std20 = ticker_history["Close"].rolling(window=21).std()
  ticker_history["BB_P1"] = sma20 + (std20 * 1)
  ticker_history["BB_N1"] = sma20 - (std20 * 1)
  ticker_history["BB_P2"] = sma20 + (std20 * 2)
  ticker_history["BB_N2"] = sma20 - (std20 * 2)
  ticker_history["BB_P3"] = sma20 + (std20 * 3)
  ticker_history["BB_N3"] = sma20 - (std20 * 3)
  bottom_list = ticker_history[["Close", "Open"]].min(axis=1)
  height_list = ticker_history[["Close", "Open"]].max(axis=1) - bottom_list
  plus_yerr_list = (ticker_history["High"] - ticker_history["Close"]).values.flatten()
  minus_yerr_list = (ticker_history["Close"] - ticker_history["Low"]).values.flatten()
  plus_yerr_list[plus_yerr_list < 0] = 0
  minus_yerr_list[minus_yerr_list < 0] = 0
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  color = ["red" if x > y else "green" for (x, y) in zip(ticker_history["Open"].values, ticker_history["Close"].values)]
  ax.errorbar(ticker_history.index, y=ticker_history["Close"].values.flatten(), yerr=[minus_yerr_list, plus_yerr_list], fmt="none", ecolor="white", linewidth=0.5,capsize=1, zorder=1)
  ax.bar(ticker_history.index, bottom=bottom_list, height=height_list, color=color, width=0.9, zorder=2, edgecolor="white", label="Candlestick")
  ax.fill_between(ticker_history.index, ticker_history["BB_P1"], ticker_history["BB_N1"], facecolor="violet", alpha=0.3)
  ax.fill_between(ticker_history.index, ticker_history["BB_P2"], ticker_history["BB_N2"], facecolor="violet", alpha=0.2)
  ax.fill_between(ticker_history.index, ticker_history["BB_P3"], ticker_history["BB_N3"], facecolor="violet", alpha=0.1)
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_ylim(ticker_history["Low"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].min()*0.95, ticker_history["High"].loc[ticker_history.index[ticker_history.index > days_before][0]: ticker_history.index[-1]].max()*1.05)
  ax.set_xlabel("Date")
  ax.set_ylabel(f"Price [{ticker_info["currency"]}]")
  ax.legend()
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_bollinger_bands_period="+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_bollinger_bands_period="+str(period)+".png"]}

@tool
def visualize_stochastic_oscillator_chart(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  visualize stochastic oscillator chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved stochastic oscillator chart image
  """
  ticker_history = get_ticker_history(ticker, interval)
  low14 = ticker_history["Low"].rolling(window=14).min()
  high14 = ticker_history["High"].rolling(window=14).max()
  ticker_history["STCHS_K"] = 100 * (ticker_history["Close"] - low14) / (high14 - low14)
  ticker_history["STCHS_D"] = ticker_history["STCHS_K"].rolling(window=3).mean()
  ticker_history["STCHS_SLOW_D"] = ticker_history["STCHS_D"].rolling(window=3).mean()
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  ax.plot(ticker_history["STCHS_K"], label="%K", color="blue")
  ax.plot(ticker_history["STCHS_D"], label="%D", color="red")
  ax.plot(ticker_history["STCHS_SLOW_D"], label="Slow %D", color="green")
  ax.fill_between(ticker_history.index, 0, 100, where=ticker_history["STCHS_K"]>=80, facecolor="lightgreen", alpha=0.5)
  ax.fill_between(ticker_history.index, 0, 100, where=ticker_history["STCHS_K"]<=20, facecolor="lightcoral", alpha=0.5)
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_ylim(0, 100)
  ax.set_xlabel("Date")
  ax.set_ylabel("Stochastic Value [%]")
  ax.legend()
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_stochastic_oscillator_period="+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_stochastic_oscillator_period="+str(period)+".png"]}

@tool
def visualize_directional_movement_index_chart(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  visualize directional movement index chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved directional movement index chart image
  """
  ticker_history = get_ticker_history(ticker, interval)
  high_diff = ticker_history["High"].diff()
  low_diff = ticker_history["Low"].diff()
  plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
  minus_dm = -low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
  tr1 = ticker_history["High"] - ticker_history["Low"]
  tr2 = (ticker_history["High"] - ticker_history["Close"].shift()).abs()
  tr3 = (ticker_history["Low"] - ticker_history["Close"].shift()).abs()
  tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
  atr = tr.rolling(window=14).mean()
  plus_di = 100 * (plus_dm.rolling(window=14).sum() / atr)
  minus_di = 100 * (minus_dm.rolling(window=14).sum() / atr)
  ticker_history["pDI"] = plus_di
  ticker_history["nDI"] = minus_di
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  ax.plot(ticker_history["pDI"], label="Plus Directional Indicator", color="green")
  ax.plot(ticker_history["nDI"], label="Minus Directional Indicator", color="red")
  ax.fill_between(ticker_history.index, ticker_history["pDI"], ticker_history["nDI"], where=ticker_history["pDI"]>=ticker_history["nDI"], facecolor="lightgreen", alpha=0.5)
  ax.fill_between(ticker_history.index, ticker_history["pDI"], ticker_history["nDI"], where=ticker_history["pDI"]<ticker_history["nDI"], facecolor="lightcoral", alpha=0.5)
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_xlabel("Date")
  ax.set_ylabel("Directional Movement Index [-]")
  ax.legend()
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_directional_movement_index_period="+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_directional_movement_index_period="+str(period)+".png"]}

@tool
def visualize_volume_ratio_chart(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  visualize volume ratio chart for a given ticker & period
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    output path of the saved volume ratio chart image
  """
  ticker_history = get_ticker_history(ticker, interval)
  avg_volume_5 = ticker_history["Volume"].rolling(window=5).mean()
  avg_volume_20 = ticker_history["Volume"].rolling(window=20).mean()
  ticker_history["VR1"] = (avg_volume_5 / avg_volume_20) * 100
  days_before = get_days_before(period)
  fig = plt.figure(figsize=(14, 7))
  ax = fig.add_subplot(1, 1, 1)
  ax.plot(ticker_history["VR1"], label="Volume Ratio", color="white", linewidth=2)
  ax.fill_between(ticker_history.index, 0, 1000, where=ticker_history["VR1"]>=150, facecolor="lightgreen", alpha=0.5)
  ax.fill_between(ticker_history.index, 0, 1000, where=ticker_history["VR1"]<=70, facecolor="lightcoral", alpha=0.5)
  ax.set_xlim(ticker_history.index[ticker_history.index > days_before][0], ticker_history.index[-1])
  ax.set_ylim(0, 300)
  ax.set_xlabel("Date")
  ax.set_ylabel("Volume Ratio [-]")
  ax.legend()
  plt.grid(color="gray", linewidth=0.5)
  fig.savefig("output/"+ticker+"_volume_ratio_period="+str(period)+".png", dpi=1000)
  plt.close()
  return {"output_path": ["output/"+ticker+"_volume_ratio_period="+str(period)+".png"]}


if __name__ == "__main__":
  print(visualize_stock_chart.invoke({"ticker": "AAPL", "period": "3mo", "interval": "1d"}))
  print(visualize_moving_average_chart.invoke({"ticker": "AAPL", "period": "3mo", "windows": [5, 10, 20], "interval": "1d"}))
  print(visualize_moving_average_convergence_divergence_chart.invoke({"ticker": "AAPL", "period": "3mo", "interval": "1d"}))
  print(visualize_relative_strength_index_chart.invoke({"ticker": "AAPL", "period": "3mo", "interval": "1d"}))
  print(visualize_bollinger_bands_chart.invoke({"ticker": "AAPL", "period": "3mo", "interval": "1d"}))
  print(visualize_directional_movement_index_chart.invoke({"ticker": "AAPL", "period": "3mo", "interval": "1d"}))
  print(visualize_volume_ratio_chart.invoke({"ticker": "AAPL", "period": "3mo", "interval": "1d"}))