import os
import requests
import pandas as pd
import yfinance as yf

# --- Settings ---
SYMBOL = "GC=F"          # Gold Futures (free via yfinance)
INTERVAL = "15m"         # 15m or 1h
PERIOD = "1mo"           # Enough bars for EMA 200
ATR_MULT = 1.5
RR_RATIO = 2.0
LOT_SIZE = 0.01
SR_LOOKBACK = 40
SEND_ALWAYS = os.getenv("SEND_ALWAYS", "false").strip().lower() == "true"

RAW_TOKEN = (os.getenv("TELEGRAM_TOKEN") or "").strip()
BOT_TOKEN = RAW_TOKEN[3:] if RAW_TOKEN.startswith("bot") else RAW_TOKEN
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()


def send_telegram(text: str) -> None:
    if not BOT_TOKEN or not CHAT_ID:
        print("Missing TELEGRAM_TOKEN or TELEGRAM_CHAT_ID.")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    resp = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=15)
    print("Telegram status:", resp.status_code)
    if resp.status_code != 200:
        print("Telegram error:", resp.text)


def compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / length, adjust=False).mean()


def main() -> None:
    df = yf.download(SYMBOL, period=PERIOD, interval=INTERVAL, progress=False)
    if df is None or df.empty:
        print("No data received.")
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()
    if len(df) < 210:
        print("Not enough bars for EMA 200.")
        return

    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
    df["RSI"] = compute_rsi(df["Close"], 14)
    df["ATR"] = compute_atr(df, 14)

    last = df.iloc[-1]
    close = float(last["Close"])
    ema50 = float(last["EMA50"])
    ema200 = float(last["EMA200"])
    rsi = float(last["RSI"])
    atr = float(last["ATR"])

    res = float(df["High"].iloc[-SR_LOOKBACK:-1].max())
    sup = float(df["Low"].iloc[-SR_LOOKBACK:-1].min())

    sl_dist = atr * ATR_MULT
    tp_dist = sl_dist * RR_RATIO

    is_up = close > ema50 and ema50 > ema200
    is_down = close < ema50 and ema50 < ema200

    # Breakout-fixed S/R room checks
    room_up = close > res or (res - close) > atr * 0.8
    room_down = close < sup or (close - sup) > atr * 0.8
    rsi_buy_safe = 45 <= rsi <= 65
    rsi_sell_safe = 35 <= rsi <= 55

    safe_buy = is_up and rsi_buy_safe and room_up
    safe_sell = is_down and rsi_sell_safe and room_down

    trend = "UPTREND (BUY)" if is_up else "DOWNTREND (SELL)" if is_down else "SIDEWAYS (WAIT)"
    action = "SAFE BUY" if safe_buy else "SAFE SELL" if safe_sell else "WAIT"

    if not is_up and not is_down:
        reason = "Sideways"
    elif is_up and not rsi_buy_safe:
        reason = "RSI High" if rsi > 65 else "RSI Low"
    elif is_down and not rsi_sell_safe:
        reason = "RSI Low" if rsi < 35 else "RSI High"
    elif is_up and not room_up:
        reason = "Near RES"
    elif is_down and not room_down:
        reason = "Near SUP"
    else:
        reason = "All Safe!"

    score = 0
    if is_up:
        score = 1 + int(rsi_buy_safe) + int(room_up)
    elif is_down:
        score = 1 + int(rsi_sell_safe) + int(room_down)

    tp_str = f"{close + tp_dist:.2f}" if safe_buy else f"{close - tp_dist:.2f}" if safe_sell else "WAIT"
    sl_str = f"{close - sl_dist:.2f}" if safe_buy else f"{close + sl_dist:.2f}" if safe_sell else "WAIT"

    msg = (
        f"Gold Pro Helper ({INTERVAL})\n"
        f"Trend: {trend}\n"
        f"Action: {action}\n"
        f"Reason: {reason}\n"
        f"Score | RSI: {score}/3 | {rsi:.1f}\n"
        f"Lot Size: {LOT_SIZE} Lot\n"
        f"Entry Price: {close:.2f}\n"
        f"Take Profit: {tp_str}\n"
        f"Stop Loss: {sl_str}\n"
        f"RES / SUP: {res:.2f} / {sup:.2f}"
    )
    print(msg)

    extreme_rsi = rsi <= 30 or rsi >= 70
    if SEND_ALWAYS or safe_buy or safe_sell or extreme_rsi:
        send_telegram(msg)


if __name__ == "__main__":
    main()
