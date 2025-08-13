"""
Тестовый файл для проверки работы стратегии ORB
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_data_loader():
    """Тест загрузчика данных"""
    print("="*50)
    print("ТЕСТ ЗАГРУЗЧИКА ДАННЫХ")
    print("="*50)
    
    try:
        from data_loader import DataLoader
        
        # Создание загрузчика
        loader = DataLoader(symbol='YM=F', timeframe='5m')
        
        # Загрузка данных за последние 30 дней
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        
        print(f"Загрузка данных с {start_date} по {end_date}")
        
        data = loader.get_market_data(start_date, end_date)
        
        if not data.empty:
            print(f"✓ Данные успешно загружены: {len(data)} записей")
            print(f"  Период: {data.index[0]} - {data.index[-1]}")
            print(f"  Колонки: {list(data.columns)}")
            
            # Тест расчета метрик волатильности
            data_with_vol = loader.calculate_volatility_metrics(data)
            print(f"✓ Метрики волатильности рассчитаны")
            
            # Тест анализа режима рынка
            market_regime = loader.get_market_regime(data_with_vol)
            print(f"✓ Режим рынка определен: {market_regime}")
            
        else:
            print("✗ Ошибка: Данные не загружены")
            
    except Exception as e:
        print(f"✗ Ошибка в тесте загрузчика данных: {e}")

def test_indicators():
    """Тест технических индикаторов"""
    print("\n" + "="*50)
    print("ТЕСТ ТЕХНИЧЕСКИХ ИНДИКАТОРОВ")
    print("="*50)
    
    try:
        from indicators import TechnicalIndicators
        
        # Создание тестовых данных
        dates = pd.date_range('2023-01-01', periods=100, freq='5min')
        test_data = pd.DataFrame({
            'Open': np.random.randn(100).cumsum() + 100,
            'High': np.random.randn(100).cumsum() + 101,
            'Low': np.random.randn(100).cumsum() + 99,
            'Close': np.random.randn(100).cumsum() + 100,
            'Volume': np.random.randint(1000, 10000, 100)
        }, index=dates)
        
        # Создание индикаторов
        indicators = TechnicalIndicators()
        
        # Расчет всех индикаторов
        data_with_indicators = indicators.calculate_all_indicators(test_data)
        
        print(f"✓ Индикаторы рассчитаны: {len(data_with_indicators.columns)} колонок")
        
        # Проверка наличия ключевых индикаторов
        key_indicators = ['EMA_20', 'RSI', 'MACD', 'ATR', 'Volume_SMA']
        missing_indicators = [ind for ind in key_indicators if ind not in data_with_indicators.columns]
        
        if not missing_indicators:
            print("✓ Все ключевые индикаторы присутствуют")
        else:
            print(f"✗ Отсутствуют индикаторы: {missing_indicators}")
        
        # Тест условий сигналов
        signal_conditions = indicators.get_signal_conditions(data_with_indicators)
        print(f"✓ Условия сигналов проанализированы")
        
    except Exception as e:
        print(f"✗ Ошибка в тесте индикаторов: {e}")

def test_strategy():
    """Тест основной стратегии"""
    print("\n" + "="*50)
    print("ТЕСТ ОСНОВНОЙ СТРАТЕГИИ")
    print("="*50)
    
    try:
        from orb_strategy import ORBStrategy
        from data_loader import DataLoader
        from indicators import TechnicalIndicators
        
        # Создание стратегии
        strategy = ORBStrategy()
        print("✓ Стратегия создана")
        
        # Загрузка данных
        loader = DataLoader()
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        
        data = loader.get_market_data(start_date, end_date)
        
        if not data.empty:
            # Добавление индикаторов
            indicators = TechnicalIndicators()
            data = indicators.calculate_all_indicators(data)
            data = loader.calculate_volatility_metrics(data)
            
            print("✓ Данные подготовлены")
            
            # Анализ рыночных условий
            market_conditions = strategy.analyze_market_conditions(data)
            print(f"✓ Рыночные условия проанализированы")
            print(f"  Готовность рынка: {market_conditions.get('market_ready', False)}")
            
            # Поиск сигналов
            current_date = datetime.now().date()
            signal = strategy.detect_breakout(data, current_date)
            
            if signal:
                print(f"✓ Сигнал найден: {signal.signal_type.value}")
                print(f"  Цена входа: {signal.entry_price:.2f}")
                print(f"  Уверенность: {signal.confidence:.2%}")
            else:
                print("✓ Сигналов не найдено (ожидаемо для теста)")
            
            # Тест статистики
            stats = strategy.get_strategy_stats()
            print(f"✓ Статистика рассчитана: {len(stats)} метрик")
            
        else:
            print("✗ Ошибка: Данные не загружены")
            
    except Exception as e:
        print(f"✗ Ошибка в тесте стратегии: {e}")

def test_backtester():
    """Тест бэктестера"""
    print("\n" + "="*50)
    print("ТЕСТ БЭКТЕСТЕРА")
    print("="*50)
    
    try:
        from backtester import Backtester
        
        # Создание бэктестера
        backtester = Backtester(initial_capital=100000)
        print("✓ Бэктестер создан")
        
        # Запуск короткого бэктестинга
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        
        print(f"Запуск бэктестинга с {start_date} по {end_date}")
        
        result = backtester.run_backtest(
            start_date=start_date,
            end_date=end_date,
            position_size_percent=0.02
        )
        
        print("✓ Бэктестинг завершен")
        print(f"  Количество сделок: {len(result.trades)}")
        print(f"  Статистика: {len(result.stats)} метрик")
        
        # Вывод краткой статистики
        if result.stats:
            print(f"  Общий P&L: ${result.stats.get('total_pnl', 0):,.2f}")
            print(f"  Винрейт: {result.stats.get('win_rate', 0):.2%}")
        
    except Exception as e:
        print(f"✗ Ошибка в тесте бэктестера: {e}")

def test_visualization():
    """Тест визуализации"""
    print("\n" + "="*50)
    print("ТЕСТ ВИЗУАЛИЗАЦИИ")
    print("="*50)
    
    try:
        from visualization import StrategyVisualizer
        
        # Создание визуализатора
        visualizer = StrategyVisualizer()
        print("✓ Визуализатор создан")
        
        # Создание тестовых данных
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        test_equity = pd.DataFrame({
            'timestamp': dates,
            'capital': np.cumsum(np.random.randn(100) * 1000) + 100000,
            'open_trades': np.random.randint(0, 3, 100)
        })
        
        # Тест построения графиков
        print("Тестирование построения графиков...")
        
        # Кривая доходности
        visualizer.plot_equity_curve(test_equity)
        print("✓ График кривой доходности построен")
        
        # Анализ просадки
        test_drawdown = pd.DataFrame({
            'timestamp': dates,
            'drawdown': np.random.uniform(-0.1, 0, 100),
            'max_drawdown': np.random.uniform(-0.15, 0, 100)
        })
        visualizer.plot_drawdown_analysis(test_drawdown)
        print("✓ График просадки построен")
        
        print("✓ Все тесты визуализации пройдены")
        
    except Exception as e:
        print(f"✗ Ошибка в тесте визуализации: {e}")

def run_all_tests():
    """Запуск всех тестов"""
    print("ЗАПУСК ТЕСТОВ СТРАТЕГИИ ORB")
    print("="*60)
    
    # Тесты компонентов
    test_data_loader()
    test_indicators()
    test_strategy()
    test_backtester()
    test_visualization()
    
    print("\n" + "="*60)
    print("ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
    print("="*60)
    
    print("\nРекомендации:")
    print("1. Установите зависимости: pip install -r requirements.txt")
    print("2. Запустите пример: python main.py")
    print("3. Для бэктестинга: python main.py --mode backtest --start_date 2023-01-01 --end_date 2023-12-31")
    print("4. Для оптимизации: python main.py --mode optimize")

if __name__ == "__main__":
    run_all_tests() 