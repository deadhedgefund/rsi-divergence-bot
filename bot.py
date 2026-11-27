import ccxt
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
import requests
import os
import sys
from datetime import datetime

# === НАСТРОЙКИ ===
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN')
CHAT_ID = os.environ.get('CHAT_ID')

RSI_PERIOD = 14
PEAK_ORDER = 5
LOOKBACK_BARS = 300
BE_LEVEL = 1.5
MAX_BARS_AGO = 6
MAX_PRICE_MOVE = 0.5
MAX_ADVERSE_MOVE = 0.8
MIN_RISK_PCT = 0.001   # риск минимум 0.1% — отсев мусорных сигналов

STABLES = {'USDC', 'RLUSD', 'DAI', 'TUSD', 'FDUSD', 'PYUSD', 'USDE', 'USD1', 'USDD', 'FRAX'}

FALLBACK_TICKERS = [
    'BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'XRP/USDT', 'DOGE/USDT',
    'ZEC/USDT', 'HYPE/USDT', 'NEAR/USDT', 'PEPE/USDT', 'UNI/USDT',
    'WLD/USDT', 'ADA/USDT', 'AVAX/USDT', 'LINK/USDT', 'LTC/USDT'
]

def get_top_tickers(top_n=15):
    try:
        exchange = ccxt.okx({'enableRateLimit': True})
        tickers = exchange.fetch_tickers()
        usdt_pairs = {}
        for k, v in tickers.items():
            if not k.endswith('/USDT') or ':' in k:
                continue
            base = k.split('/')[0]
            if base in STABLES:                          # без стейблкоинов
                continue
            if base.startswith('X') and len(base) >= 5:  # без токенизированных акций (XNVDA, XSOLX)
                continue
            if (v.get('quoteVolume') or 0) > 1000000:
                usdt_pairs[k] = v
        sorted_tickers = sorted(
            usdt_pairs.items(),
            key=lambda x: x[1].get('quoteVolume', 0),
            reverse=True
        )
        top_tickers = [t[0] for t in sorted_tickers[:top_n]]
        if not top_tickers:
            print("⚠️ Пустой список, использую фоллбэк")
            return FALLBACK_TICKERS
        print(f"📊 Топ-{top_n} OKX: {top_tickers}")
        return top_tickers
    except Exception as e:
        print(f"❌ Ошибка API OKX: {e}")
        return FALLBACK_TICKERS

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {'chat_id': CHAT_ID, 'text': message, 'parse_mode': 'HTML'}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            print("✅ Отправлено")
        else:
            print(f"❌ Telegram вернул {r.status_code}: {r.text}")
    except Exception as e:
        print(f"❌ Ошибка Telegram: {e}")

def find_divergences(df, direction='bearish'):
    df['RSI'] = calculate_rsi(df['Close'], RSI_PERIOD)
    tr = pd.concat([df.High - df.Low,
                    (df.High - df.Close.shift(1)).abs(),
                    (df.Low - df.Close.shift(1)).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    df = df.dropna().reset_index(drop=True)

    if len(df) < 50:
        return []

    divergences = []
    current_price = df['Close'].iloc[-1]

    if direction == 'bearish':
        price_peaks = argrelextrema(df['High'].values, np.greater_equal, order=PEAK_ORDER)[0]
        rsi_peaks = argrelextrema(df['RSI'].values, np.greater_equal, order=PEAK_ORDER)[0]

        for i in range(1, len(price_peaks)):
            curr_idx = price_peaks[i]
            prev_idx = price_peaks[i - 1]
            if df['High'].iloc[curr_idx] <= df['High'].iloc[prev_idx]:
                continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None: continue
            if curr_rsi >= prev_rsi: continue

            bars_ago = len(df) - 1 - curr_idx
            if bars_ago <= MAX_BARS_AGO:
                entry = df['Low'].iloc[curr_idx]
                stop = df['High'].iloc[curr_idx]
                atr = df['ATR'].iloc[curr_idx]
                risk = stop - entry
                if risk <= 0 or risk / entry < MIN_RISK_PCT: continue

                price_move = (entry - current_price) / risk
                if price_move > MAX_PRICE_MOVE:
                    print(f"  ⏭️ Пропуск (цена прошла {price_move:.2f}R)")
                    continue
                if price_move < -MAX_ADVERSE_MOVE:
                    print(f"  ⏭️ Пропуск (сломалась: {price_move:.2f}R против)")
                    continue

                divergences.append({
                    'type': 'МЕДВЕЖЬЯ 📉', 'direction': 'ШОРТ',
                    'entry': entry, 'stop': stop,
                    'bu_price': entry - BE_LEVEL * risk,
                    'tp1': entry - 2 * risk, 'tp3': entry - 3 * risk,
                    'atr': atr, 'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price
                })
    else:
        price_troughs = argrelextrema(df['Low'].values, np.less_equal, order=PEAK_ORDER)[0]
        rsi_troughs = argrelextrema(df['RSI'].values, np.less_equal, order=PEAK_ORDER)[0]

        for i in range(1, len(price_troughs)):
            curr_idx = price_troughs[i]
            prev_idx = price_troughs[i - 1]
            if df['Low'].iloc[curr_idx] >= df['Low'].iloc[prev_idx]:
                continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None: continue
            if curr_rsi <= prev_rsi: continue

            bars_ago = len(df) - 1 - curr_idx
            if bars_ago <= MAX_BARS_AGO:
                entry = df['High'].iloc[curr_idx]
                stop = df['Low'].iloc[curr_idx]
                atr = df['ATR'].iloc[curr_idx]
                risk = entry - stop
                if risk <= 0 or risk / entry < MIN_RISK_PCT: continue

                price_move = (current_price - entry) / risk
                if price_move > MAX_PRICE_MOVE:
                    print(f"  ⏭️ Пропуск (цена прошла {price_move:.2f}R)")
                    continue
                if price_move < -MAX_ADVERSE_MOVE:
                    print(f"  ⏭️ Пропуск (сломалась: {price_move:.2f}R против)")
                    continue

                divergences.append({
                    'type': 'БЫЧЬЯ 📈', 'direction': 'ЛОНГ',
                    'entry': entry, 'stop': stop,
                    'bu_price': entry + BE_LEVEL * risk,
                    'tp1': entry + 2 * risk, 'tp3': entry + 3 * risk,
                    'atr': atr, 'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price
                })

    return divergences

def scan_market():
    print(f"🔍 Сканирование: {datetime.utcnow().isoformat()}")

    TICKERS = get_top_tickers(top_n=15)
    exchange = ccxt.okx({'enableRateLimit': True})
    all_signals = []
    seen = set()

    for ticker in TICKERS:
        try:
            candles = exchange.fetch_ohlcv(ticker, '15m', limit=LOOKBACK_BARS)
            df = pd.DataFrame(candles, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df.iloc[:-1].reset_index(drop=True)

            for div in find_divergences(df.copy(), 'bearish') + find_divergences(df.copy(), 'bullish'):
                key = (ticker, div['direction'], round(div['entry'], 8), round(div['stop'], 8))
                if key in seen:
                    continue
                seen.add(key)
                div['ticker'] = ticker
                all_signals.append(div)

        except Exception as e:
            print(f"❌ Ошибка {ticker}: {e}")

    if not all_signals:
        print("📭 Сигналов не найдено")
        return

    for sig in all_signals:
        message = f"""
{sig['type']} ДИВЕРГЕНЦИЯ RSI

💰 <b>{sig['ticker']}</b>
📊 Направление: {sig['direction']}

📍 <b>Вход:</b> {sig['entry']:.4f}
💹 <b>Текущая цена:</b> {sig['current_price']:.4f}
🛑 <b>Стоп:</b> {sig['stop']:.4f}
🔄 <b>БУ при:</b> {sig['bu_price']:.4f} (1.5R)
🎯 <b>Цель 1:</b> {sig['tp1']:.4f} (2R)
🎯 <b>Цель 2:</b> {sig['tp3']:.4f} (3R)

📏 ATR: {sig['atr']:.4f}
📉 RSI: {sig['rsi_curr']:.1f} → {sig['rsi_prev']:.1f}
⏱️ Свежесть: {sig['bars_ago']} свечей назад

⏰ {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}

<i>Данные: OKX | Торговля: Bybit | БУ 1.5R → цель 3R</i>
"""
        send_telegram(message)

if __name__ == '__main__':
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("❌ TELEGRAM_TOKEN или CHAT_ID не заданы в Secrets!")
        sys.exit(1)
    scan_market()
