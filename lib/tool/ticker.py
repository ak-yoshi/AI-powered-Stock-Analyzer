import re
import json
import pandas as pd
import yfinance as yf
from datetime import date, timedelta

from langchain.tools import tool

def get_ticker_history(ticker: str, interval: str)->dict:
  ticker_history = yf.Ticker(ticker).history(period="max", interval=interval)
  if ticker_history.empty:
    raise RuntimeError("Invalid ticker symbol was specified.")
  return ticker_history

def get_days_before(period: int|str) -> str:
    if isinstance(period, str):
      if period.endswith(("y", "year", "years")):
        period = int(re.sub(r"[a-zA-Z]", "", period)) * 365
      elif period.endswith(("m", "mo", "month", "months")):
        period = int(re.sub(r"[a-zA-Z]", "", period)) * 30
      else:
        period = int(re.sub(r"[a-zA-Z]", "", period))
    base_date = date.today()
    return (base_date - timedelta(days=period)).strftime("%Y-%m-%d")

def get_sub_dataframe(df: pd.DataFrame, columns: list[str])->pd.DataFrame:
  for column in columns:
    df[column] = df[column].map(lambda x: f"{x:.5g}")
  return df.loc[:, columns]

@tool
def get_open_price_history(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  get open price history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & open price
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["Open"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_close_price_history(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  get close price history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & close price
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["Close"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_high_price_history(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  get high price history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & high price
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["High"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_low_price_history(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  get low price history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & low price
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["Low"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_trading_volume(ticker: str, period: int|str, interval: str="1d")->dict:
  """
  get trading volume history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & trading volume
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["Volume"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_mean_average_price(ticker: str, period: int|str, window_size: int, interval: str="1d")->dict:
  """
  get mean average price history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    window_size: window size for mean average calculation
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & mean average price
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  ticker_history[f"MA{window_size}"] = ticker_history["Close"].rolling(window=window_size).mean()
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, [f"MA{window_size}"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_moving_average_convergence_divergence(ticker: str, period: int|str, short_ema_period: int=12, long_ema_period: int=26, macd_signal_period: int=9, interval: str="1d")->dict:
  """
  get MACD (Moving Average Convergence Divergence) ticker_history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    short_ema_period: period for short term EMA (default=12)
    long_ema_period: period for long term EMA (default=26)
    macd_signal_period: period for MACD signal line (default=9)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date, macd line, signal line, & histogram
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  short_ema = ticker_history["Close"].ewm(span=short_ema_period, adjust=False).mean()
  long_ema = ticker_history["Close"].ewm(span=long_ema_period, adjust=False).mean()
  ticker_history["MACD_Line"] = short_ema - long_ema
  ticker_history["Signal_Line"] = ticker_history["MACD_Line"].ewm(span=macd_signal_period, adjust=False).mean()
  ticker_history["Histogram"] = ticker_history["MACD_Line"] - ticker_history["Signal_Line"]
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["MACD_Line", "Signal_Line", "Histogram"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_relative_strength_index(ticker: str, period: int|str, rsi_period: int=14, interval: str="1d")->dict:
  """
  get RSI (Relative Strength Index) ticker_history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    rsi_period: period for RSI calculation (default=14)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & rsi
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  delta = ticker_history["Close"].diff()
  gain = delta.where(delta > 0, 0)
  loss = -delta.where(delta < 0, 0)
  avg_gain = gain.rolling(window=rsi_period).mean()
  avg_loss = loss.rolling(window=rsi_period).mean()
  rs = avg_gain / avg_loss
  ticker_history["RSI"] = 100 - (100 / (1 + rs))
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["RSI"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_bollinger_bands(ticker: str, period: int|str, band_period: int=21, interval: str="1d")->dict:
  """
  get Bollinger Bands ticker_history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    band_period: period for Bollinger Bands calculation (default=21)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date, upper bands (1s, 2s, 3s), lower bands (1s, 2s, 3s)
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  sma = ticker_history["Close"].rolling(window=band_period).mean()
  std = ticker_history["Close"].rolling(window=band_period).std()
  ticker_history["UpperBand 1S"] = sma + std
  ticker_history["UpperBand 2S"] = sma + (std * 2)
  ticker_history["UpperBand 3S"] = sma + (std * 3)
  ticker_history["LowerBand 1S"] = sma - std
  ticker_history["LowerBand 2S"] = sma - (std * 2)
  ticker_history["LowerBand 3S"] = sma - (std * 3)
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["UpperBand 1S", "UpperBand 2S", "UpperBand 3S", "LowerBand 1S", "LowerBand 2S", "LowerBand 3S"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_stochastic_oscillator(ticker: str, period: int|str, so_period: int=9, interval: str="1d")->dict:
  """
  get Stochastic Oscillator ticker_history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    so_period: period for Stochastic Oscillator calculation (default=9)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date, %K, %D, Slow %D
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  highest = ticker_history["High"].rolling(window=so_period).max()
  lowest = ticker_history["Low"].rolling(window=so_period).min()
  ticker_history["%K"] = 100 * (ticker_history["Close"] - lowest) / (highest - lowest)
  ticker_history["%D"] = ticker_history["%K"].rolling(window=3).mean()
  ticker_history["Slow %D"] = ticker_history["%D"].rolling(window=3).mean()
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["%K", "%D", "Slow %D"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_directional_move_index(ticker: str, period: int|str, dmi_period: int=14, interval: str="1d")->dict:
  """
  get DMI (Directional Movement Index) ticker_history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    dmi_period: period for DMI calculation (default=14)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date, +DI, -DI, ADX
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  up_move = ticker_history["High"].diff()
  down_move = -ticker_history["Low"].diff()
  plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
  minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)
  tr1 = ticker_history["High"] - ticker_history["Low"]
  tr2 = (ticker_history["High"] - ticker_history["Close"].shift()).abs()
  tr3 = (ticker_history["Low"] - ticker_history["Close"].shift()).abs()
  true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
  atr = true_range.rolling(window=dmi_period).mean()
  ticker_history["+DI"] = 100 * plus_dm.rolling(window=dmi_period).sum() / atr
  ticker_history["-DI"] = 100 * minus_dm.rolling(window=dmi_period).sum() / atr
  ticker_history["DX"] = (abs(ticker_history["+DI"] - ticker_history["-DI"]) / (ticker_history["+DI"] + ticker_history["-DI"])) * 100
  ticker_history["ADX"] = ticker_history["DX"].rolling(window=dmi_period).mean()
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["+DI", "-DI", "ADX"]).loc[lambda d: d.index > days_before].T.to_json())}

@tool
def get_volume_ratio(ticker: str, period: int|str, window: int=25, interval: str="1d")->dict:
  """
  get Volume Ratio ticker_history in the most resent specified period using yfinance
  Args:
    ticker: stock ticker symbol
    period: target period (e.g. 30, 365, or 1mo, 1y)
    window: window size for Volume Ratio calculation (default=25)
    interval: target interval (e.g. 1d, 1wk, 1mo)
  Returns:
    list of date & Volume Ratio
  """
  ticker_history = get_ticker_history(ticker, interval)
  ticker_history.index = ticker_history.index.strftime("%Y-%m-%d")
  price_change = ticker_history["Close"].diff()
  up_volume = ticker_history["Volume"].where(price_change > 0, 0).rolling(window=window).sum()
  down_volume = ticker_history["Volume"].where(price_change < 0, 0).rolling(window=window).sum()
  same_volume = ticker_history["Volume"].where(price_change == 0, 0).rolling(window=window).sum()
  denominator = down_volume + same_volume / 2
  ticker_history["Volume Ratio"] = ((up_volume + same_volume / 2) / denominator * 100).fillna(100)
  days_before = get_days_before(period)
  return {"history": json.loads(get_sub_dataframe(ticker_history, ["Volume Ratio"]).loc[lambda d: d.index > days_before].T.to_json())}


if __name__ == "__main__":
  print(get_open_price_history.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_close_price_history.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_high_price_history.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_low_price_history.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_mean_average_price.invoke({"ticker": "AAPL", "period":"3mo", "window_size":5, "interval": "1d"}))
  print(get_moving_average_convergence_divergence.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_relative_strength_index.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_bollinger_bands.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_stochastic_oscillator.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_directional_move_index.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))
  print(get_volume_ratio.invoke({"ticker": "AAPL", "period":"3mo", "interval": "1d"}))