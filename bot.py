import ccxt
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
import requests
import os
from datetime import datetime, timedelta

# === НАСТРОЙКИ ===
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN')
CHAT_ID = os.environ.get('CHAT_ID')

RSI_PERIOD = 14
PEAK_ORDER = 5
LOOKBACK_BARS = 300  # ~3 дня M15
BE_LEVEL = 1.5       # Перенос в БУ при 1.5R
MAX_BARS_AGO = 6     # Дивергенции за последние 90 минут (6 свечей M15)
MAX_PRICE_MOVE = 0.5 # Не отправлять сигнал, если цена уже прошла >0.5R

def get_top_bybit_tickers(top_n=15):
    """Получить топ-N тикеров Bybit по объёму за 24ч"""
    try:
        exchange = ccxt.bybit({'enableRateLimit': True})
        tickers = exchange.fetch_tickers()
        usdt_pairs = {
            k: v for k, v in tickers.items() 
            if k.endswith('/USDT') 
            and v.get('quoteVolume', 0) 
            and v.get('quoteVolume', 0) > 1000000
        }
        sorted_tickers = sorted(
            usdt_pairs.items(),
            key=lambda x: x[1].get('quoteVolume', 0),
            reverse=True
        )
        top_tickers = [t[0] for t in sorted_tickers[:top_n]]
        print(f"📊 Топ-{top_n} Bybit: {top_tickers}")
        return top_tickers
    except Exception as e:
        print(f"❌ Ошибка API Bybit: {e}")
        return [
            'BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'XRP/USDT', 'DOGE/USDT',
            'TON/USDT', 'ADA/USDT', 'AVAX/USDT', 'SHIB/USDT', 'DOT/USDT',
            'LINK/USDT', 'TRX/USDT', 'MATIC/USDT', 'BCH/USDT', 'LTC/USDT'
        ]

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        'chat_id': CHAT_ID,
        'text': message,
        'parse_mode': 'HTML'
    }
    try:
        requests.post(url, json=payload, timeout=10)
        print(f"✅ Отправлено")
    except Exception as e:
        print(f"❌ Ошибка Telegram: {e}")

def find_divergences(df, direction='bearish'):
    df['RSI'] = calculate_rsi(df['Close'], RSI_PERIOD)
    tr = pd.concat([df.High-df.Low,
                    (df.High-df.Close.shift(1)).abs(),
                    (df.Low-df.Close.shift(1)).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    df = df.dropna().reset_index(drop=True)
    
    if len(df) < 50:
        return []
    
    divergences = []
    current_price = df['Close'].iloc[-1]  # Текущая цена для проверки
    
    if direction == 'bearish':
        price_peaks = argrelextrema(df['High'].values, np.greater_equal, order=PEAK_ORDER)[0]
        rsi_peaks = argrelextrema(df['RSI'].values, np.greater_equal, order=PEAK_ORDER)[0]
        
        for i in range(1, len(price_peaks)):
            curr_idx = price_peaks[i]
            prev_idx = price_peaks[i-1
