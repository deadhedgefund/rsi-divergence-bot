import ccxt
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
import requests
import os
import sys
import json
from datetime import datetime, timezone

# === НАСТРОЙКИ ===
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN')
CHAT_ID = os.environ.get('CHAT_ID')

RSI_PERIOD = 14
PEAK_ORDER = 5
LOOKBACK_BARS = 300
BE_LEVEL = 1.5          # БУ при 1.5R
TARGET_R = 3.0          # цель 3R
MIN_BARS_AGO = 5        # только подтверждённые экстремумы
MAX_BARS_AGO = 6        # окно свежести = 30 мин (под скан каждые 15 мин)
MAX_PRICE_MOVE = 0.5    # пропуск, если цена уже прошла >0.5R в нашу сторону
MAX_ADVERSE_MOVE = 0.8  # пропуск, если цена ушла >0.8R против нас
MIN_RISK_PCT = 0.001    # риск минимум 0.1% от цены
MAX_HOLD_BARS = 200     # ~2 суток, потом закрытие по рынку
STATE_FILE = 'state.json'
BAR_MS = 15 * 60 * 1000

# Топ-15: 8 базовых (годовой бэктест) + 7 по мини-бэктесту 180 дней (EV >= +0.40R)
TESTED_TICKERS = [
    'BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'XRP/USDT',
    'ADA/USDT', 'DOGE/USDT', 'AVAX/USDT', 'LINK/USDT',
    'HYPE/USDT', 'UNI/USDT', 'SUI/USDT', 'NEAR/USDT',
    'PEPE/USDT', 'WLD/USDT', 'ZEC/USDT',
]


def fmt_price(price):
    if price < 0.01:
        return f"{price:.8f}"
    if price < 1:
        return f"{price:.6f}"
    if price < 100:
        return f"{price:.4f}"
    return f"{price:.2f}"


def current_bar_open_ms():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    return (now_ms // BAR_MS) * BAR_MS


def resolve_okx_symbol(ticker, markets):
    """Ищет тикер на споте OKX; если его там нет, пробует бессрочный swap (:USDT)."""
    m = markets.get(ticker)
    if m and m.get('active', True):
        return ticker
    swap_ticker = f"{ticker}:USDT"
    m_swap = markets.get(swap_ticker)
    if m_swap and m_swap.get('active', True):
        return swap_ticker
    return None


# ---------- СОСТОЯНИЕ ----------
def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ state.json повреждён: {e}")
    return {'trades': [], 'stats': {'n': 0, 'win': 0, 'be': 0, 'loss': 0, 'timeout': 0, 'miss': 0, 'total_r': 0.0}}


def save_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, ensure_ascii=False, indent=1)


# ---------- TELEGRAM И СТАТИСТИКА ----------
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


def update_ticker_stats(state, ticker, status, r):
    bt = state.setdefault('by_ticker', {})
    row = bt.setdefault(ticker, {'n': 0, 'pos': 0, 'win': 0, 'be': 0, 'loss': 0, 'total_r': 0.0})
    row['n'] += 1
    row['total_r'] = round(row['total_r'] + r, 2)
    if r > 0:
        row['pos'] += 1
    elif r == 0:
        row['be'] += 1
    else:
        row['loss'] += 1
    if status == 'WIN':
        row['win'] += 1


def stats_line(state):
    s = state['stats']
    if s['n'] + s.get('miss', 0) == 0:
        return "📊 Статистика: сигналов пока нет"

    bt = state.get('by_ticker', {})
    header = f"{'Монета':<6} {'Сд':>2} {'+':>2} {'BE':>2} {'-':>2} {'WR%':>4} {'Итог':>6}"
    sep = "-" * len(header)
    lines = [header, sep]

    sum_pos = sum_win = 0
    for k in sorted(bt.keys()):
        row = bt[k]
        if row['n'] == 0:
            continue
        label = k.replace('/USDT', '')[:6]
        wr = round(row['win'] / row['n'] * 100)
        lines.append(
            f"{label:<6} {row['n']:>2} {row['pos']:>2} {row['be']:>2} {row['loss']:>2} {wr:>3}% {row['total_r']:>+5.1f}R"
        )
        sum_pos += row['pos']
        sum_win += row['win']

    lines.append(sep)
    tot_wr = round(s['win'] / s['n'] * 100) if s['n'] > 0 else 0
    tot_pos = sum_pos + max(0, s['win'] - sum_win)
    tot_loss = max(0, s['n'] - tot_pos - s['be'])
    lines.append(
        f"{'ИТОГО':<6} {s['n']:>2} {tot_pos:>2} {s['be']:>2} {tot_loss:>2} {tot_wr:>3}% {s['total_r']:>+5.1f}R"
    )

    ev = s['total_r'] / s['n'] if s['n'] > 0 else 0.0
    table_str = "\n".join(lines)
    return (f"<pre>{table_str}</pre>\n"
            f"💰 Суммарно: {s['total_r']:+.1f}R | EV: {ev:+.2f}R")


# ---------- ИНДИКАТОРЫ ----------
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


# ---------- УЧЁТ ОТКРЫТЫХ СДЕЛОК (PENDING → ACTIVE) ----------
def update_open_trades(state, exchange, markets):
    still_open = []
    bar_open_ms = current_bar_open_ms()

    for tr in state['trades']:
        try:
            ohlcv_symbol = tr.get('ohlcv_symbol') or resolve_okx_symbol(tr['ticker'], markets)
            if not ohlcv_symbol:
                print(f"⚠️ {tr['ticker']} не найден на OKX при проверке сделки")
                still_open.append(tr)
                continue

            candles = exchange.fetch_ohlcv(ohlcv_symbol, '15m', since=tr['last_ts'], limit=500)
            if not candles:
                still_open.append(tr)
                continue

            df = pd.DataFrame(candles, columns=['ts', 'O', 'H', 'L', 'C', 'V'])
            df = df[(df['ts'] < bar_open_ms) & (df['ts'] > tr['last_ts'])].sort_values('ts').reset_index(drop=True)

            outcome = None
            for _, row in df.iterrows():
                h, l, c = row['H'], row['L'], row['C']
                tr['last_ts'] = int(row['ts'])

                if not tr.get('active', False):
                    if tr['direction'] == 'ШОРТ':
                        if l <= tr['entry']:
                            tr['active'] = True
                            if h >= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс в свече активации')
                                break
                        elif h >= tr['stop']:
                            outcome = ('MISS', 0.0, 'цена не дошла до входа (стоп пробит до активации)')
                            break
                    else:
                        if h >= tr['entry']:
                            tr['active'] = True
                            if l <= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс в свече активации')
                                break
                        elif l <= tr['stop']:
                            outcome = ('MISS', 0.0, 'цена не дошла до входа (стоп пробит до активации)')
                            break
                else:
                    if tr['direction'] == 'ШОРТ':
                        if not tr['be']:
                            if h >= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс')
                                break
                            if l <= tr['be_price']:
                                tr['be'] = True
                            if l <= tr['tp3']:
                                outcome = ('WIN', 3.0, 'цель 3R')
                                break
                        else:
                            if h >= tr['entry']:
                                outcome = ('BE', 0.0, 'безубыток')
                                break
                            if l <= tr['tp3']:
                                outcome = ('WIN', 3.0, 'цель 3R')
                                break
                    else:
                        if not tr['be']:
                            if l <= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс')
                                break
                            if h >= tr['be_price']:
                                tr['be'] = True
                            if h >= tr['tp3']:
                                outcome = ('WIN', 3.0, 'цель 3R')
                                break
                        else:
                            if l <= tr['entry']:
                                outcome = ('BE', 0.0, 'безубыток')
                                break
                            if h >= tr['tp3']:
                                outcome = ('WIN', 3.0, 'цель 3R')
                                break

                bars_open = (tr['last_ts'] - tr['open_ts']) // BAR_MS
                if outcome is None and bars_open >= MAX_HOLD_BARS:
                    if tr.get('active', False):
                        r = (tr['entry'] - c) / tr['risk'] if tr['direction'] == 'ШОРТ' \
                            else (c - tr['entry']) / tr['risk']
                        outcome = ('TIMEOUT', round(r, 2), f'таймаут, закрытие по рынку ({r:+.2f}R)')
                    else:
                        outcome = ('MISS', 0.0, f'таймаут: цена так и не дошла до входа ({bars_open} свечей)')
                    break

            if outcome is None:
                still_open.append(tr)
                continue

            status, r, reason = outcome
            s = state['stats']
            bars_open = (tr['last_ts'] - tr['open_ts']) // BAR_MS

            if status == 'MISS':
                s['miss'] = s.get('miss', 0) + 1
                msg = f"""⏸️ <b>ПРОМАХ: сделка не активировалась</b>

💰 {tr['ticker']} | {tr['direction']}
📍 Вход: {fmt_price(tr['entry'])} — цена не дошла
🏁 Причина: {reason}

{stats_line(state)}"""
            else:
                s['n'] += 1
                s['total_r'] += r
                key = 'win' if status == 'WIN' else 'be' if status == 'BE' else 'loss' if status == 'LOSS' else 'timeout'
                s[key] += 1
                update_ticker_stats(state, tr['ticker'], status, r)
                emoji = {'WIN': '🏆', 'BE': '➖', 'LOSS': '❌', 'TIMEOUT': '⏰'}[status]
                msg = f"""{emoji} <b>СДЕЛКА ЗАКРЫТА: {status} {r:+.1f}R</b>

💰 {tr['ticker']} | {tr['direction']}
📍 Вход: {fmt_price(tr['entry'])}
⏱️ В сделке: {bars_open} свечей ({bars_open * 0.25:.1f} ч)

{stats_line(state)}"""
            send_telegram(msg)
            print(f"🏁 {tr['ticker']} {tr['direction']} → {status} {r:+.1f}R")

        except Exception as e:
            print(f"⚠️ Ошибка проверки {tr['ticker']}: {e}")
            still_open.append(tr)

    state['trades'] = still_open


# ---------- ПОИСК ДИВЕРГЕНЦИЙ ----------
def find_divergences(df, direction='bearish'):
    df['RSI'] = calculate_rsi(df['Close'], RSI_PERIOD)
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
            if df['High'].iloc[curr_idx] <= df['High'].iloc[prev_idx]:
                continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi >= prev_rsi:
                continue
            bars_ago = len(df) - 1 - curr_idx
            if MIN_BARS_AGO <= bars_ago <= MAX_BARS_AGO:
                entry, stop = df['Low'].iloc[curr_idx], df['High'].iloc[curr_idx]
                risk = stop - entry
                if risk <= 0 or risk / entry < MIN_RISK_PCT:
                    continue
                pm = (entry - current_price) / risk
                if pm > MAX_PRICE_MOVE or pm < -MAX_ADVERSE_MOVE:
                    continue
                divergences.append({
                    'type': 'МЕДВЕЖЬЯ 📉', 'direction': 'ШОРТ', 'entry': entry, 'stop': stop,
                    'risk': risk, 'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price
                })
    else:
        price_troughs = argrelextrema(df['Low'].values, np.less_equal, order=PEAK_ORDER)[0]
        rsi_troughs = argrelextrema(df['RSI'].values, np.less_equal, order=PEAK_ORDER)[0]
        for i in range(1, len(price_troughs)):
            curr_idx, prev_idx = price_troughs[i], price_troughs[i - 1]
            if df['Low'].iloc[curr_idx] >= df['Low'].iloc[prev_idx]:
                continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi <= prev_rsi:
                continue
            bars_ago = len(df) - 1 - curr_idx
            if MIN_BARS_AGO <= bars_ago <= MAX_BARS_AGO:
                entry, stop = df['High'].iloc[curr_idx], df['Low'].iloc[curr_idx]
                risk = entry - stop
                if risk <= 0 or risk / entry < MIN_RISK_PCT:
                    continue
                pm = (current_price - entry) / risk
                if pm > MAX_PRICE_MOVE or pm < -MAX_ADVERSE_MOVE:
                    continue
                divergences.append({
                    'type': 'БЫЧЬЯ 📈', 'direction': 'ЛОНГ', 'entry': entry, 'stop': stop,
                    'risk': risk, 'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price
                })
    return divergences


# ---------- ГЛАВНЫЙ ЦИКЛ ----------
def scan_market():
    now_utc = datetime.now(timezone.utc)
    print(f"🔍 Сканирование: {now_utc.isoformat()}")
    state = load_state()
    exchange = ccxt.okx({'enableRateLimit': True})
    markets = exchange.load_markets()

    # 1) Проверяем открытые сделки → итоги в Telegram
    if state['trades']:
        print(f"📂 Открытых сделок: {len(state['trades'])}")
        update_open_trades(state, exchange, markets)

    # 2) Ищем новые сигналы по выборке
    print(f"📊 Выборка: {TESTED_TICKERS}")
    open_keys = {(t['ticker'], t['direction']) for t in state['trades']}
    new_signals = []
    seen = set()
    bar_open_ms = current_bar_open_ms()

    for ticker in TESTED_TICKERS:
        try:
            ohlcv_symbol = resolve_okx_symbol(ticker, markets)
            if not ohlcv_symbol:
                print(f"⚠️ {ticker} отсутствует на OKX (ни спот, ни swap) — пропуск")
                continue
            if ohlcv_symbol != ticker:
                print(f"ℹ️ {ticker} → используется OKX swap {ohlcv_symbol}")

            candles = exchange.fetch_ohlcv(ohlcv_symbol, '15m', limit=LOOKBACK_BARS)
            df = pd.DataFrame(candles, columns=['ts', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df = df[df['ts'] < bar_open_ms].sort_values('ts').reset_index(drop=True)
            if len(df) < 50:
                continue

            last_ts = int(df['ts'].iloc[-1])

            for div in find_divergences(df.copy(), 'bearish') + find_divergences(df.copy(), 'bullish'):
                key = (ticker, div['direction'], round(div['entry'], 8), round(div['stop'], 8))
                if key in seen:
                    continue
                seen.add(key)
                div['ticker'] = ticker
                div['ohlcv_symbol'] = ohlcv_symbol
                div['last_ts'] = last_ts
                new_signals.append(div)
        except Exception as e:
            print(f"❌ Ошибка {ticker}: {e}")

    for sig in new_signals:
        if (sig['ticker'], sig['direction']) in open_keys:
            print(f"⏭️ Пропуск: по {sig['ticker']} уже есть открытая сделка")
            continue

        if sig['direction'] == 'ШОРТ':
            bu = sig['entry'] - BE_LEVEL * sig['risk']
            tp = sig['entry'] - TARGET_R * sig['risk']
        else:
            bu = sig['entry'] + BE_LEVEL * sig['risk']
            tp = sig['entry'] + TARGET_R * sig['risk']

        market_label = "OKX Swap" if sig['ohlcv_symbol'].endswith(':USDT') else "OKX"
        msg = f"""{sig['type']} ДИВЕРГЕНЦИЯ RSI

💰 <b>{sig['ticker']}</b>
📊 Направление: {sig['direction']}

📍 <b>Вход (лимитник):</b> {fmt_price(sig['entry'])}
💹 <b>Текущая цена:</b> {fmt_price(sig['current_price'])}
🛑 <b>Стоп:</b> {fmt_price(sig['stop'])}
🔄 <b>БУ при:</b> {fmt_price(bu)} (1.5R)
🎯 <b>Цель:</b> {fmt_price(tp)} (3R)

📉 RSI: {sig['rsi_prev']:.1f} → {sig['rsi_curr']:.1f}
⏱️ Свежесть: {sig['bars_ago']} свечей назад
⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}

<i>Данные: {market_label} | M15 | Сделка активируется при достижении входа. Бот отследит до закрытия.</i>"""
        send_telegram(msg)
        state['trades'].append({
            'ticker': sig['ticker'], 'ohlcv_symbol': sig['ohlcv_symbol'],
            'direction': sig['direction'],
            'entry': sig['entry'], 'stop': sig['stop'],
            'be_price': bu, 'tp3': tp,
            'risk': sig['risk'], 'be': False, 'active': False,
            'open_ts': sig['last_ts'], 'last_ts': sig['last_ts'],
            'current_price': sig['current_price']
        })
        open_keys.add((sig['ticker'], sig['direction']))

    if not new_signals:
        print("📭 Новых сигналов не найдено")

    save_state(state)
    print(f"💾 state.json: открытых {len(state['trades'])}, закрыто сделок {state['stats']['n']}, промахов {state['stats'].get('miss', 0)}")


if __name__ == '__main__':
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("❌ TELEGRAM_TOKEN или CHAT_ID не заданы в Secrets!")
        sys.exit(1)
    scan_market()
