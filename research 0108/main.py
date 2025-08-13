"""
Основной файл для запуска стратегии Opening Range Breakout (ORB)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import argparse
import sys
import os

import config
from data_loader import DataLoader
from indicators import TechnicalIndicators
from orb_strategy import ORBStrategy
from backtester import Backtester

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(description='ORB Strategy Trading System')
    parser.add_argument('--mode', choices=['backtest', 'live', 'optimize'], 
                       default='backtest', help='Режим работы')
    parser.add_argument('--start_date', type=str, default='2023-01-01',
                       help='Начальная дата (YYYY-MM-DD)')
    parser.add_argument('--end_date', type=str, default='2023-12-31',
                       help='Конечная дата (YYYY-MM-DD)')
    parser.add_argument('--capital', type=float, default=100000,
                       help='Начальный капитал')
    parser.add_argument('--position_size', type=float, default=0.02,
                       help='Размер позиции в процентах от капитала')
    parser.add_argument('--plot', action='store_true',
                       help='Показать графики результатов')
    parser.add_argument('--save_plots', type=str, default=None,
                       help='Путь для сохранения графиков')
    parser.add_argument('--optimize', action='store_true',
                       help='Запустить оптимизацию параметров')
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'backtest':
            run_backtest(args)
        elif args.mode == 'live':
            run_live_trading(args)
        elif args.mode == 'optimize':
            run_optimization(args)
        else:
            logger.error(f"Неизвестный режим: {args.mode}")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Ошибка при выполнении: {e}")
        sys.exit(1)

def run_backtest(args):
    """Запуск бэктестинга"""
    logger.info("Запуск бэктестинга стратегии ORB")
    
    # Создание бэктестера
    backtester = Backtester(initial_capital=args.capital)
    
    # Запуск бэктестинга
    result = backtester.run_backtest(
        start_date=args.start_date,
        end_date=args.end_date,
        position_size_percent=args.position_size
    )
    
    # Вывод результатов
    backtester.print_detailed_stats(result)
    
    # Построение графиков
    if args.plot or args.save_plots:
        backtester.plot_results(result, args.save_plots)
    
    # Сохранение результатов
    save_results(result, args)

def run_live_trading(args):
    """Запуск живого трейдинга"""
    logger.info("Запуск живого трейдинга стратегии ORB")
    
    # Создание стратегии
    strategy = ORBStrategy()
    
    # Получение текущих данных
    data_loader = DataLoader()
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
    
    data = data_loader.get_market_data(start_date, end_date)
    
    if data.empty:
        logger.error("Не удалось получить данные для живого трейдинга")
        return
    
    # Добавление индикаторов
    indicators = TechnicalIndicators()
    data = indicators.calculate_all_indicators(data)
    data = data_loader.calculate_volatility_metrics(data)
    
    # Анализ текущих рыночных условий
    market_conditions = strategy.analyze_market_conditions(data)
    
    print("\n" + "="*50)
    print("АНАЛИЗ РЫНОЧНЫХ УСЛОВИЙ")
    print("="*50)
    
    for key, value in market_conditions.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value}")
    
    # Поиск сигналов
    current_date = datetime.now().date()
    signal = strategy.detect_breakout(data, current_date)
    
    if signal:
        print(f"\nНАЙДЕН СИГНАЛ:")
        print(f"Тип: {signal.signal_type.value}")
        print(f"Цена входа: {signal.entry_price:.2f}")
        print(f"Стоп-лосс: {signal.stop_loss:.2f}")
        print(f"Тейк-профит: {signal.take_profit:.2f}")
        print(f"Уверенность: {signal.confidence:.2%}")
        print(f"Сила пробоя: {signal.breakout_strength:.2f}")
        print(f"Подтверждение объемом: {signal.volume_confirm}")
    else:
        print("\nСИГНАЛОВ НЕ НАЙДЕНО")
    
    print("="*50)

def run_optimization(args):
    """Запуск оптимизации параметров"""
    logger.info("Запуск оптимизации параметров стратегии ORB")
    
    # Создание бэктестера
    backtester = Backtester(initial_capital=args.capital)
    
    # Запуск оптимизации
    optimization_result = backtester.optimize_parameters(
        start_date=args.start_date,
        end_date=args.end_date
    )
    
    # Вывод результатов оптимизации
    print("\n" + "="*50)
    print("РЕЗУЛЬТАТЫ ОПТИМИЗАЦИИ")
    print("="*50)
    
    print(f"Лучшие параметры:")
    for param, value in optimization_result['best_params'].items():
        print(f"  {param}: {value}")
    
    print(f"\nЛучшая метрика: {optimization_result['best_metric']:.4f}")
    
    # Топ-5 результатов
    results = optimization_result['all_results']
    results.sort(key=lambda x: x['metric'], reverse=True)
    
    print(f"\nТоп-5 результатов:")
    for i, result in enumerate(results[:5]):
        print(f"{i+1}. Метрика: {result['metric']:.4f}")
        print(f"   Параметры: {result['params']}")
        print(f"   Винрейт: {result['stats'].get('win_rate', 0):.2%}")
        print(f"   Profit Factor: {result['stats'].get('profit_factor', 0):.2f}")
        print()
    
    print("="*50)

def save_results(result, args):
    """Сохранение результатов"""
    # Создание директории для результатов
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    # Сохранение статистики
    stats_df = pd.DataFrame([result.stats])
    stats_path = os.path.join(results_dir, f"stats_{args.start_date}_{args.end_date}.csv")
    stats_df.to_csv(stats_path, index=False)
    logger.info(f"Статистика сохранена в {stats_path}")
    
    # Сохранение сделок
    if result.trades:
        trades_data = []
        for trade in result.trades:
            trades_data.append({
                'entry_time': trade.entry_time,
                'exit_time': trade.exit_time,
                'entry_price': trade.entry_price,
                'exit_price': trade.exit_price,
                'stop_loss': trade.stop_loss,
                'take_profit': trade.take_profit,
                'position_size': trade.position_size,
                'pnl': trade.pnl,
                'pnl_percent': trade.pnl_percent,
                'status': trade.status,
                'signal_type': trade.signal.signal_type.value,
                'confidence': trade.signal.confidence
            })
        
        trades_df = pd.DataFrame(trades_data)
        trades_path = os.path.join(results_dir, f"trades_{args.start_date}_{args.end_date}.csv")
        trades_df.to_csv(trades_path, index=False)
        logger.info(f"Сделки сохранены в {trades_path}")
    
    # Сохранение кривой доходности
    if not result.equity_curve.empty:
        equity_path = os.path.join(results_dir, f"equity_{args.start_date}_{args.end_date}.csv")
        result.equity_curve.to_csv(equity_path, index=False)
        logger.info(f"Кривая доходности сохранена в {equity_path}")
    
    # Сохранение лога сигналов
    if result.signal_log:
        signal_df = pd.DataFrame(result.signal_log)
        signal_path = os.path.join(results_dir, f"signals_{args.start_date}_{args.end_date}.csv")
        signal_df.to_csv(signal_path, index=False)
        logger.info(f"Лог сигналов сохранен в {signal_path}")

def run_example():
    """Запуск примера использования"""
    logger.info("Запуск примера стратегии ORB")
    
    # Параметры примера
    start_date = '2023-01-01'
    end_date = '2023-06-30'
    initial_capital = 100000
    
    print("="*60)
    print("ПРИМЕР ИСПОЛЬЗОВАНИЯ СТРАТЕГИИ ORB")
    print("="*60)
    print(f"Период: {start_date} - {end_date}")
    print(f"Начальный капитал: ${initial_capital:,.2f}")
    print(f"Инструмент: {config.MARKET_CONFIG['symbol']}")
    print(f"Таймфрейм: {config.MARKET_CONFIG['timeframe']}")
    print("="*60)
    
    try:
        # Создание бэктестера
        backtester = Backtester(initial_capital=initial_capital)
        
        # Запуск бэктестинга
        result = backtester.run_backtest(
            start_date=start_date,
            end_date=end_date,
            position_size_percent=0.02
        )
        
        # Вывод результатов
        backtester.print_detailed_stats(result)
        
        # Построение графиков
        backtester.plot_results(result)
        
        # Сохранение результатов
        save_results(result, type('Args', (), {
            'start_date': start_date,
            'end_date': end_date
        })())
        
        print("\nПример успешно завершен!")
        
    except Exception as e:
        logger.error(f"Ошибка при выполнении примера: {e}")
        raise

if __name__ == "__main__":
    # Если запущен без аргументов, показываем пример
    if len(sys.argv) == 1:
        run_example()
    else:
        main() 