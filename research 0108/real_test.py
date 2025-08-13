"""
Тест коэффициента Шарпа с реальными данными
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

def calculate_sharpe_ratio(returns):
    """Расчет коэффициента Шарпа"""
    if len(returns) == 0:
        return 0.0
    
    avg_return = np.mean(returns)
    std_return = np.std(returns)
    
    if std_return == 0:
        return 0.0
    
    sharpe = (avg_return * 252) / (std_return * np.sqrt(252))
    return sharpe

def simulate_orb_strategy():
    """Симуляция ORB стратегии с реальными данными"""
    print("Загрузка данных для Dow Jones...")
    
    try:
        # Загрузка данных
        ticker = yf.Ticker('^DJI')
        data = ticker.history(start='2023-01-01', end='2023-12-31', interval='1d')
        
        if data.empty:
            print("Нет данных")
            return 0.0
        
        print(f"Загружено {len(data)} записей")
        
        # Простая ORB стратегия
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
            
            # Пробой с 1% буфером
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
            print("Нет сделок")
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
    print("Тестирование ORB стратегии на Dow Jones")
    print("="*50)
    
    sharpe = simulate_orb_strategy()
    print(f"\nИтоговый коэффициент Шарпа: {sharpe:.2f}") 