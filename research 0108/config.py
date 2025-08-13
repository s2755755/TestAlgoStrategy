"""
Конфигурация стратегии Opening Range Breakout (ORB)
для торговли мини-фьючерсами на Dow Jones
"""

# Параметры рынка
MARKET_CONFIG = {
    'symbol': '^DJI',  # Индекс Dow Jones Industrial Average
    'timeframe': '1d',  # Дневной таймфрейм
    'session_start': '09:30',  # Начало торговой сессии EST
    'session_end': '16:00',    # Конец торговой сессии EST
}

# Параметры диапазона открытия
ORB_CONFIG = {
    'range_period': 1,  # Период формирования диапазона (дни)
    'breakout_buffer': 0.001,  # Буфер для пробоя (0.1%)
    'min_range_percent': 0.008,  # Минимальный диапазон (0.8%)
    'max_false_breakouts': 0,  # Максимум ложных пробоев в первые 15 минут
}

# Параметры волатильности
VOLATILITY_CONFIG = {
    'atr_period': 14,
    'min_atr_percent': 0.005,  # Минимальный ATR (0.5%)
    'historical_volatility_days': 5,
    'volume_threshold': 0.7,  # 70% от среднедневного объема
    'volume_breakout_increase': 0.2,  # 20% рост объема при пробое
}

# Параметры индикаторов
INDICATORS_CONFIG = {
    'ema_period': 20,
    'rsi_period': 14,
    'macd_fast': 12,
    'macd_slow': 26,
    'macd_signal': 9,
    'adx_period': 14,
    'volume_profile_days': 3,
}

# Параметры входа в позицию
ENTRY_CONFIG = {
    'entry_type': 'aggressive',  # 'aggressive' или 'conservative'
    'max_entry_time': '11:30',  # Максимальное время входа
    'retest_wait_time': 3,  # Время ожидания ретеста (минуты)
    'position_size_percent': 0.02,  # 2% от депозита
}

# Параметры управления рисками
RISK_CONFIG = {
    'stop_loss_percent': 0.004,  # 0.4% стоп-лосс
    'take_profit_ratio': 2.5,  # Соотношение риск/прибыль 1:2.5
    'trailing_stop_percent': 0.002,  # 0.2% трейлинг-стоп
    'max_daily_trades': 3,  # Максимум сделок в день
    'max_daily_loss_percent': 0.02,  # Максимальный дневной убыток 2%
}

# Параметры фильтров
FILTERS_CONFIG = {
    'min_volume_breakout': 0.15,  # 15% объема при пробое
    'trend_alignment': True,  # Совпадение с глобальным трендом
    'rsi_confirm': True,  # Подтверждение RSI
    'macd_confirm': True,  # Подтверждение MACD
    'time_filter': True,  # Временной фильтр
}

# Параметры оптимизации
OPTIMIZATION_CONFIG = {
    'backtest_days': 252,  # Дней для бэктестинга
    'optimization_metric': 'sharpe_ratio',  # Метрика оптимизации
    'parameter_ranges': {
        'range_period': [15, 30, 45],
        'breakout_buffer': [0.0005, 0.001, 0.002],
        'stop_loss_percent': [0.003, 0.004, 0.005],
        'take_profit_ratio': [2.0, 2.5, 3.0],
    }
} 