import ccxt
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
import requests
import os
import sys
import json
from datetime import datetime

# === НАСТРОЙКИ ===
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN')
CHAT_ID = os.environ.get('CHAT_ID')

RSI_PERIOD = 14
PEAK_ORDER = 5
LOOKBACK_BARS = 300
BE_LEVEL = 1.5
TARGET_R = 3.0
MAX_BARS_AGO = 6
MAX_PRICE_MOVE = 0.5
MAX_ADVERSE_MOVE = 0.8
MIN_RISK_PCT = 0.001
MAX_HOLD_BARS = 200          # ~2 суток, потом закрытие по рынку
STATE_FILE = 'state.json'
BAR_MS = 15 * 60 * 1000

STABLES = {'USDC','RLUSD','DAI','TUSD','FDUSD','PYUSD','USDE','USD1','USDD','FRAX'}
FALLBACK_TICKERS = [
    'BTC/USDT','ETH/USDT','SOL/USDT','XRP/USDT','DOGE/USDT',
    'ZEC/USDT','HYPE/USDT','NEAR/USDT','PEPE/USDT','UNI/USDT',
    'WLD/USDT','ADA/USDT','AVAX/USDT','LINK/USDT','LTC/USDT'
]

# ---------- СОСТОЯНИЕ ----------
def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ state.json повреждён: {e}")
    return {'trades': [], 'stats': {'n': 0, 'win': 0, 'be': 0, 'loss': 0, 'timeout': 0, 'total_r': 0.0}}

def save_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, ensure_ascii=False, indent=1)

# ---------- TELEGRAM ----------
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

def stats_line(state):
    s = state['stats']
    if s['n'] == 0:
        return "📊 Статистика: сделок пока нет"
    ev = s['total_r'] / s['n']
    return (f"📊 ВСЕГО: {s['n']} | ✅ {s['win']} | ➖ {s['be']} | ❌ {s['loss']} | ⏰ {s['timeout']}\n"
            f"💰 Суммарно: {s['total_r']:+.1f}R | EV {ev:+.2f}R")

# ---------- ИНДИКАТОРЫ ----------
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def get_top_tickers(top_n=15):
    try:
        exchange = ccxt.okx({'enableRateLimit': True})
        tickers = exchange.fetch_tickers()
        pairs = {}
        for k, v in tickers.items():
            if not k.endswith('/USDT') or ':' in k: continue
            base = k.split('/')[0]
            if base in STABLES: continue
            if base.startswith('X') and len(base) >= 5: continue
            if (v.get('quoteVolume') or 0) > 1000000:
                pairs[k] = v
        top = [t[0] for t in sorted(pairs.items(), key=lambda x: x[1].get('quoteVolume', 0), reverse=True)[:top_n]]
        if not top:
            return FALLBACK_TICKERS
        print(f"📊 Топ-{top_n} OKX: {top}")
        return top
    except Exception as e:
        print(f"❌ Ошибка API OKX: {e}")
        return FALLBACK_TICKERS

# ---------- УЧЁТ ОТКРЫТЫХ СДЕЛОК ----------
def update_open_trades(state, exchange):
    still_open = []
    for tr in state['trades']:
        try:
            candles = exchange.fetch_ohlcv(tr['ticker'], '15m', since=tr['last_ts'], limit=500)
            df = pd.DataFrame(candles, columns=['ts','O','H','L','C','V'])
            if len(df) > 1:
                df = df.iloc[:-1]                      # без формирующейся свечи
            df = df[df['ts'] > tr['last_ts']]

            outcome = None
            for _, row in df.iterrows():
                h, l = row['H'], row['L']
                if tr['direction'] == 'ШОРТ':
                    if not tr['be']:
                        if l <= tr['be_price']: tr['be'] = True
                        if h >= tr['stop']: outcome = ('LOSS', -1.0, 'стоп-лосс'); break
                    else:
                        if h >= tr['entry']: outcome = ('BE', 0.0, 'безубыток'); break
                        if l <= tr['tp3']: outcome = ('WIN', 3.0, 'цель 3R'); break
                else:
                    if not tr['be']:
                        if h >= tr['be_price']: tr['be'] = True
                        if l <= tr['stop']: outcome = ('LOSS', -1.0, 'стоп-лосс'); break
                    else:
                        if l <= tr['entry']: outcome = ('BE', 0.0, 'безубыток'); break
                        if h >= tr['tp3']: outcome = ('WIN', 3.0, 'цель 3R'); break

            if len(df):
                tr['last_ts'] = int(df['ts'].iloc[-1])

            bars_open = (tr['last_ts'] - tr['open_ts']) // BAR_MS
            if outcome is None and bars_open >= MAX_HOLD_BARS:
                last_close = df['C'].iloc[-1] if len(df) else tr['current_price']
                r = (tr['entry'] - last_close) / tr['risk'] if tr['direction'] == 'ШОРТ' \
                    else (last_close - tr['entry']) / tr['risk']
                outcome = ('TIMEOUT', round(r, 2), f'таймаут, закрытие по рынку ({r:+.2f}R)')

            if outcome is None:
                still_open.append(tr)
                continue

            status, r, reason = outcome
            s = state['stats']
            s['n'] += 1
            s['total_r'] += r
            s['win' if status == 'WIN' else 'be' if status == 'BE' else 'loss' if status == 'LOSS' else 'timeout'] += 1

            emoji = {'WIN': '🏆', 'BE': '➖', 'LOSS': '❌', 'TIMEOUT': '⏰'}[status]
            hours = bars_open * 0.25
            msg = f"""
{emoji} <b>СДЕЛКА ЗАКРЫТА: {status} {r:+.1f}R</b>

💰 {tr['ticker']} | {tr['direction']}
📍 Вход: {tr['entry']:.6f}
🏁 Причина: {reason}
🔄 БУ срабатывал: {'да' if tr['be'] else 'нет'}
⏱️ В сделке: {bars_open} свечей ({hours:.1f} ч)

{stats_line(state)}
"""
            send_telegram(msg)
            print(f"🏁 Закрыта: {tr['ticker']} {tr['direction']} → {status} {r:+.1f}R")

        except Exception as e:
            print(f"⚠️ Ошибка проверки {tr['ticker']}: {e}")
            still_open.append(tr)

    state['trades'] = still_open

# ---------- ПОИСК ДИВЕРГЕНЦИЙ ----------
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
            curr_idx, prev_idx = price_peaks[i], price_peaks[i - 1]
            if df['High'].iloc[curr_idx] <= df['High'].iloc[prev_idx]: continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi >= prev_rsi: continue
            bars_ago = len(df) - 1 - curr_idx
            if bars_ago <= MAX_BARS_AGO:
                entry, stop = df['Low'].iloc[curr_idx], df['High'].iloc[curr_idx]
                risk = stop - entry
                if risk <= 0 or risk / entry < MIN_RISK_PCT: continue
                pm = (entry - current_price) / risk
                if pm > MAX_PRICE_MOVE or pm < -MAX_ADVERSE_MOVE: continue
                divergences.append({'type': 'МЕДВЕЖЬЯ 📉', 'direction': 'ШОРТ', 'entry': entry, 'stop': stop,
                                    'risk': risk, 'atr': df['ATR'].iloc[curr_idx],
                                    'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi, 'bars_ago': bars_ago,
                                    'current_price': current_price})
    else:
        price_troughs = argrelextrema(df['Low'].values, np.less_equal, order=PEAK_ORDER)[0]
        rsi_troughs = argrelextrema(df['RSI'].values, np.less_equal, order=PEAK_ORDER)[0]
        for i in range(1, len(price_troughs)):
            curr_idx, prev_idx = price_troughs[i], price_troughs[i - 1]
            if df['Low'].iloc[curr_idx] >= df['Low'].iloc[prev_idx]: continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi <= prev_rsi: continue
            bars_ago = len(df) - 1 - curr_idx
            if bars_ago <= MAX_BARS_AGO:
                entry, stop = df['High'].iloc[curr_idx], df['Low'].iloc[curr_idx]
                risk = entry - stop
                if risk <= 0 or risk / entry < MIN_RISK_PCT: continue
                pm = (current_price - entry) / risk
                if pm > MAX_PRICE_MOVE or pm < -MAX_ADVERSE_MOVE: continue
                divergences.append({'type': 'БЫЧЬЯ 📈', 'direction': 'ЛОНГ', 'entry': entry, 'stop': stop,
                                    'risk': risk, 'atr': df['ATR'].iloc[curr_idx],
                                    'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi, 'bars_ago': bars_ago,
                                    'current_price': current_price})
    return divergences

# ---------- ГЛАВНЫЙ ЦИКЛ ----------
def scan_market():
    print(f"🔍 Сканирование: {datetime.utcnow().isoformat()}")
    state = load_state()
    exchange = ccxt.okx({'enableRateLimit': True})

    # 1) Проверяем открытые сделки → итоги в Telegram
    if state['trades']:
        print(f"📂 Открытых сделок: {len(state['trades'])}")
        update_open_trades(state, exchange)

    # 2) Ищем новые сигналы
    TICKERS = get_top_tickers(top_n=15)
    open_keys = {(t['ticker'], t['direction']) for t in state['trades']}
    new_signals = []
    seen = set()

    for ticker in TICKERS:
        try:
            candles = exchange.fetch_ohlcv(ticker, '15m', limit=LOOKBACK_BARS)
            df = pd.DataFrame(candles, columns=['timestamp','Open','High','Low','Close','Volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df.iloc[:-1].reset_index(drop=True)
            last_ts = int(df['timestamp'].iloc[-1].timestamp() * 1000)

            for div in find_divergences(df.copy(), 'bearish') + find_divergences(df.copy(), 'bullish'):
                key = (ticker, div['direction'], round(div['entry'], 8), round(div['stop'], 8))
                if key in seen: continue
                seen.add(key)
                div['ticker'] = ticker
                div['last_ts'] = last_ts
                new_signals.append(div)
        except Exception as e:
            print(f"❌ Ошибка {ticker}: {e}")

    for sig in new_signals:
        if (sig['ticker'], sig['direction']) in open_keys:
            print(f"⏭️ Пропуск: по {sig['ticker']} уже открыта сделка")
            continue

        msg = f"""
{sig['type']} ДИВЕРГЕНЦИЯ RSI

💰 <b>{sig['ticker']}</b>
📊 Направление: {sig['direction']}

📍 <b>Вход:</b> {sig['entry']:.6f}
💹 <b>Текущая цена:</b> {sig['current_price']:.6f}
🛑 <b>Стоп:</b> {sig['stop']:.6f}
🔄 <b>БУ при:</b> {sig['entry'] - BE_LEVEL * sig['risk'] if sig['direction'] == 'ШОРТ' else sig['entry'] + BE_LEVEL * sig['risk']:.6f} (1.5R)
🎯 <b>Цель:</b> {sig['entry'] - TARGET_R * sig['risk'] if sig['direction'] == 'ШОРТ' else sig['entry'] + TARGET_R * sig['risk']:.6f} (3R)

📉 RSI: {sig['rsi_curr']:.1f} → {sig['rsi_prev']:.1f}
⏱️ Свежесть: {sig['bars_ago']} свечей назад
⏰ {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}

<i>Данные: OKX | Бот отслежит сделку до закрытия</i>
"""
        send_telegram(msg)
        state['trades'].append({
            'ticker': sig['ticker'], 'direction': sig['direction'],
            'entry': sig['entry'], 'stop': sig['stop'],
            'be_price': sig['entry'] - BE_LEVEL * sig['risk'] if sig['direction'] == 'ШОРТ' else sig['entry'] + BE_LEVEL * sig['risk'],
            'tp3': sig['entry'] - TARGET_R * sig['risk'] if sig['direction'] == 'ШОРТ' else sig['entry'] + TARGET_R * sig['risk'],
            'risk': sig['risk'], 'be': False,
            'open_ts': sig['last_ts'], 'last_ts': sig['last_ts'],
            'current_price': sig['current_price']
        })
        open_keys.add((sig['ticker'], sig['direction']))

    if not new_signals:
        print("📭 Новых сигналов не найдено")

    save_state(state)
    print(f"💾 state.json сохранён: открытых {len(state['trades'])}, закрыто всего {state['stats']['n']}")

if __name__ == '__main__':
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("❌ TELEGRAM_TOKEN или CHAT_ID не заданы в Secrets!")
        sys.exit(1)
    scan_market()
