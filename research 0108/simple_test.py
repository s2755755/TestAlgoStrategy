"""
Простой тест коэффициента Шарпа
"""

import numpy as np
import yfinance as yf

def calculate_sharpe_ratio(returns):
    """Простой расчет коэффициента Шарпа"""
    if len(returns) == 0:
        return 0.0
    
    avg_return = np.mean(returns)
    std_return = np.std(returns)
    
    if std_return == 0:
        return 0.0
    
    sharpe = (avg_return * 252) / (std_return * np.sqrt(252))
    return sharpe

def test_sharpe():
    """Тест коэффициента Шарпа"""
    print("Тестирование коэффициента Шарпа...")
    
    # Симуляция доходностей (пример)
    returns = [0.01, -0.005, 0.02, -0.01, 0.015, -0.008, 0.025, -0.012]
    
    sharpe = calculate_sharpe_ratio(returns)
    
    print(f"Доходности: {returns}")
    print(f"Средняя доходность: {np.mean(returns):.4f}")
    print(f"Стандартное отклонение: {np.std(returns):.4f}")
    print(f"Коэффициент Шарпа: {sharpe:.2f}")
    
    return sharpe

if __name__ == "__main__":
    test_sharpe() 