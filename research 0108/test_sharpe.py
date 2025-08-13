"""
Тестовый скрипт для проверки коэффициента Шарпа
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf

def calculate_sharpe_ratio(returns, risk_free_rate=0.0):
    """
    Расчет коэффициента Шарпа
    
    Args:
        returns: Массив доходностей
        risk_free_rate: Безрисковая ставка (по умолчанию 0)
        
    Returns:
        Коэффициент Шарпа
    """
    if len(returns) == 0:
        return 0.0
    
    avg_return = np.mean(returns)
    std_return = np.std(returns)
    
    if std_return == 0:
        return 0.0
    
    # Годовой коэффициент Шарпа
    sharpe_ratio = (avg_return - risk_free_rate) * 252 / (std_return * np.sqrt(252))
    
    return sharpe_ratio

def simulate_orb_strategy(symbol='^DJI', start_date='2023-01-01', end_date='2023-12-31'):
    """
    Симуляция простой ORB стратегии
    
    Args:
        symbol: Символ инструмента
        start_date: Начальная дата
        end_date: Конечная дата
        
    Returns:
        Коэффициент Шарпа
    """
    try:
        # Загрузка данных
        print(f"Загрузка данных для {symbol}...")
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date, interval='1d')
        
        if data.empty:
            print("Нет данных для анализа")
            return 0.0
        
        print(f"Загружено {len(data)} записей")
        
        # Простая симуляция ORB стратегии
        returns = []
        trades = 0
        
        for i in range(1, len(data)):
            prev_day = data.iloc[i-1]
            current_day = data.iloc[i]
            
            # Диапазон предыдущего дня
            prev_high = prev_day['High']
            prev_low = prev_day['Low']
            
            # Текущая цена
            current_price = current_day['Close']
            
            # Простой пробой (1% буфер)
            buffer = 0.01
            
            if current_price > prev_high * (1 + buffer):
                # Long сигнал
                entry_price = prev_high * (1 + buffer)
                exit_price = current_price
                pnl = (exit_price - entry_price) / entry_price
                returns.append(pnl)
                trades += 1
                print(f"Long: {current_day.name.date()}, PnL: {pnl:.2%}")
                
            elif current_price < prev_low * (1 - buffer):
                # Short сигнал
                entry_price = prev_low * (1 - buffer)
                exit_price = current_price
                pnl = (entry_price - exit_price) / entry_price
                returns.append(pnl)
                trades += 1
                print(f"Short: {current_day.name.date()}, PnL: {pnl:.2%}")
        
        if not returns:
            print("Нет сделок за период")
            return 0.0
        
        # Расчет коэффициента Шарпа
        sharpe = calculate_sharpe_ratio(returns)
        
        print(f"\nРезультаты:")
        print(f"Всего сделок: {trades}")
        print(f"Средняя доходность: {np.mean(returns):.2%}")
        print(f"Стандартное отклонение: {np.std(returns):.2%}")
        print(f"Коэффициент Шарпа: {sharpe:.2f}")
        
        return sharpe
        
    except Exception as e:
        print(f"Ошибка: {e}")
        return 0.0

if __name__ == "__main__":
    print("Тестирование коэффициента Шарпа для ORB стратегии")
    print("="*50)
    
    # Тест с разными инструментами
    symbols = ['^DJI', '^GSPC', '^IXIC']  # Dow Jones, S&P 500, NASDAQ
    
    for symbol in symbols:
        print(f"\nТестирование {symbol}:")
        sharpe = simulate_orb_strategy(symbol)
        print(f"Коэффициент Шарпа для {symbol}: {sharpe:.2f}")
        print("-" * 30) 