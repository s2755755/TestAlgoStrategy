"""
Модуль для бэктестинга стратегии ORB
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass

import config
from data_loader import DataLoader
from indicators import TechnicalIndicators
from orb_strategy import ORBStrategy, Trade, TradeSignal

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class BacktestResult:
    """Результаты бэктестинга"""
    trades: List[Trade]
    stats: Dict[str, Any]
    equity_curve: pd.DataFrame
    drawdown_curve: pd.DataFrame
    monthly_returns: pd.DataFrame
    signal_log: List[Dict[str, Any]]

class Backtester:
    """Класс для бэктестинга стратегии ORB"""
    
    def __init__(self, initial_capital: float = 100000):
        """
        Инициализация бэктестера
        
        Args:
            initial_capital: Начальный капитал
        """
        self.initial_capital = initial_capital
        self.data_loader = DataLoader(
            symbol=config.MARKET_CONFIG['symbol'],
            timeframe=config.MARKET_CONFIG['timeframe']
        )
        self.strategy = ORBStrategy()
        self.current_capital = initial_capital
        self.equity_curve = []
        self.signal_log = []
        
    def run_backtest(self, 
                    start_date: str, 
                    end_date: str,
                    position_size_percent: float = None) -> BacktestResult:
        """
        Запуск бэктестинга
        
        Args:
            start_date: Начальная дата (YYYY-MM-DD)
            end_date: Конечная дата (YYYY-MM-DD)
            position_size_percent: Размер позиции в процентах от капитала
            
        Returns:
            Результаты бэктестинга
        """
        logger.info(f"Запуск бэктестинга с {start_date} по {end_date}")
        
        # Загрузка данных
        data = self.data_loader.get_market_data(start_date, end_date)
        
        if data.empty:
            raise ValueError("Нет данных для бэктестинга")
        
        # Добавление индикаторов
        indicators = TechnicalIndicators()
        data = indicators.calculate_all_indicators(data)
        
        # Добавление метрик волатильности
        data = self.data_loader.calculate_volatility_metrics(data)
        
        # Сброс состояния стратегии
        self.strategy.reset_daily_counters()
        self.current_capital = self.initial_capital
        self.equity_curve = []
        self.signal_log = []
        
        # Размер позиции
        if position_size_percent is None:
            position_size_percent = config.ENTRY_CONFIG['position_size_percent']
        
        # Группировка данных по дням
        daily_data = data.groupby(data.index.date)
        
        for date, day_data in daily_data:
            # Сброс дневных счетчиков
            if date != list(daily_data.groups.keys())[0]:
                self.strategy.reset_daily_counters()
            
            # Проверка лимитов на дневные сделки
            if self.strategy.daily_trades >= config.RISK_CONFIG['max_daily_trades']:
                continue
            
            # Проверка дневного убытка
            if self.strategy.daily_pnl <= -self.current_capital * config.RISK_CONFIG['max_daily_loss_percent']:
                continue
            
            # Анализ рыночных условий
            market_conditions = self.strategy.analyze_market_conditions(data[:day_data.index[0]])
            
            if not market_conditions.get('market_ready', False):
                continue
            
            # Поиск сигналов
            signal = self.strategy.detect_breakout(data[:day_data.index[-1]], date)
            
            if signal:
                # Проверка уверенности в сигнале
                if signal.confidence < 0.6:  # Минимальная уверенность
                    continue
                
                # Расчет размера позиции
                position_size = self.current_capital * position_size_percent
                
                # Выполнение сделки
                trade = self.strategy.execute_trade(signal, position_size)
                
                # Логирование сигнала
                self.signal_log.append({
                    'date': date,
                    'signal_type': signal.signal_type.value,
                    'entry_price': signal.entry_price,
                    'confidence': signal.confidence,
                    'breakout_strength': signal.breakout_strength,
                    'volume_confirm': signal.volume_confirm,
                    'market_conditions': market_conditions
                })
            
            # Обновление открытых сделок
            self.strategy.update_trades(day_data)
            
            # Обновление кривой доходности
            self._update_equity_curve(date, day_data.index[-1])
        
        # Закрытие всех открытых сделок в конце периода
        self._close_all_trades(data.iloc[-1])
        
        # Формирование результатов
        result = self._create_backtest_result(data)
        
        logger.info(f"Бэктестинг завершен. Итоговая статистика: {result.stats}")
        
        return result
    
    def _update_equity_curve(self, date: datetime.date, timestamp: pd.Timestamp):
        """
        Обновление кривой доходности
        
        Args:
            date: Дата
            timestamp: Временная метка
        """
        # Расчет текущего P&L
        open_trades = [t for t in self.strategy.trades if t.status == 'open']
        current_pnl = sum(t.pnl or 0 for t in open_trades)
        
        # Обновление капитала
        self.current_capital = self.initial_capital + current_pnl
        
        self.equity_curve.append({
            'date': date,
            'timestamp': timestamp,
            'capital': self.current_capital,
            'pnl': current_pnl,
            'open_trades': len(open_trades)
        })
    
    def _close_all_trades(self, last_data: pd.Series):
        """
        Закрытие всех открытых сделок
        
        Args:
            last_data: Последние рыночные данные
        """
        current_price = last_data['Close']
        current_time = last_data.name
        
        for trade in self.strategy.trades:
            if trade.status == 'open':
                self.strategy._close_trade(trade, current_price, current_time, 'end_of_period')
    
    def _create_backtest_result(self, data: pd.DataFrame) -> BacktestResult:
        """
        Создание результатов бэктестинга
        
        Args:
            data: Рыночные данные
            
        Returns:
            Результаты бэктестинга
        """
        # Статистика стратегии
        stats = self.strategy.get_strategy_stats()
        
        # Кривая доходности
        equity_df = pd.DataFrame(self.equity_curve)
        if not equity_df.empty:
            equity_df['return'] = equity_df['capital'].pct_change()
            equity_df['cumulative_return'] = (1 + equity_df['return']).cumprod()
        else:
            equity_df = pd.DataFrame()
        
        # Кривая просадки
        drawdown_df = self._calculate_drawdown_curve(equity_df)
        
        # Месячные доходности
        monthly_returns = self._calculate_monthly_returns(equity_df)
        
        return BacktestResult(
            trades=self.strategy.trades,
            stats=stats,
            equity_curve=equity_df,
            drawdown_curve=drawdown_df,
            monthly_returns=monthly_returns,
            signal_log=self.signal_log
        )
    
    def _calculate_drawdown_curve(self, equity_df: pd.DataFrame) -> pd.DataFrame:
        """
        Расчет кривой просадки
        
        Args:
            equity_df: Кривая доходности
            
        Returns:
            Кривая просадки
        """
        if equity_df.empty:
            return pd.DataFrame()
        
        # Расчет максимального значения капитала
        equity_df['peak'] = equity_df['capital'].expanding().max()
        
        # Расчет просадки
        equity_df['drawdown'] = (equity_df['capital'] - equity_df['peak']) / equity_df['peak']
        
        # Максимальная просадка
        equity_df['max_drawdown'] = equity_df['drawdown'].expanding().min()
        
        return equity_df[['date', 'timestamp', 'drawdown', 'max_drawdown']]
    
    def _calculate_monthly_returns(self, equity_df: pd.DataFrame) -> pd.DataFrame:
        """
        Расчет месячных доходностей
        
        Args:
            equity_df: Кривая доходности
            
        Returns:
            Месячные доходности
        """
        if equity_df.empty:
            return pd.DataFrame()
        
        # Группировка по месяцам
        monthly_data = equity_df.set_index('timestamp').resample('M').last()
        
        # Расчет месячных доходностей
        monthly_data['monthly_return'] = monthly_data['capital'].pct_change()
        monthly_data['cumulative_return'] = (1 + monthly_data['monthly_return']).cumprod()
        
        return monthly_data[['monthly_return', 'cumulative_return']]
    
    def plot_results(self, result: BacktestResult, save_path: str = None):
        """
        Построение графиков результатов
        
        Args:
            result: Результаты бэктестинга
            save_path: Путь для сохранения графиков
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # График 1: Кривая доходности
        if not result.equity_curve.empty:
            axes[0, 0].plot(result.equity_curve['timestamp'], result.equity_curve['capital'])
            axes[0, 0].set_title('Кривая доходности')
            axes[0, 0].set_ylabel('Капитал ($)')
            axes[0, 0].grid(True)
        
        # График 2: Кривая просадки
        if not result.drawdown_curve.empty:
            axes[0, 1].fill_between(result.drawdown_curve['timestamp'], 
                                   result.drawdown_curve['drawdown'], 0, alpha=0.3)
            axes[0, 1].plot(result.drawdown_curve['timestamp'], result.drawdown_curve['max_drawdown'])
            axes[0, 1].set_title('Кривая просадки')
            axes[0, 1].set_ylabel('Просадка (%)')
            axes[0, 1].grid(True)
        
        # График 3: Распределение доходностей
        if result.trades:
            pnl_values = [t.pnl_percent for t in result.trades if t.pnl_percent is not None]
            axes[1, 0].hist(pnl_values, bins=20, alpha=0.7, edgecolor='black')
            axes[1, 0].set_title('Распределение доходностей сделок')
            axes[1, 0].set_xlabel('Доходность (%)')
            axes[1, 0].set_ylabel('Количество сделок')
            axes[1, 0].grid(True)
        
        # График 4: Месячные доходности
        if not result.monthly_returns.empty:
            monthly_returns = result.monthly_returns['monthly_return'].dropna()
            axes[1, 1].bar(range(len(monthly_returns)), monthly_returns)
            axes[1, 1].set_title('Месячные доходности')
            axes[1, 1].set_xlabel('Месяц')
            axes[1, 1].set_ylabel('Доходность (%)')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def print_detailed_stats(self, result: BacktestResult):
        """
        Вывод детальной статистики
        
        Args:
            result: Результаты бэктестинга
        """
        stats = result.stats
        
        print("\n" + "="*50)
        print("ДЕТАЛЬНАЯ СТАТИСТИКА БЭКТЕСТИНГА")
        print("="*50)
        
        print(f"Общее количество сделок: {stats.get('total_trades', 0)}")
        print(f"Прибыльных сделок: {stats.get('winning_trades', 0)}")
        print(f"Убыточных сделок: {stats.get('losing_trades', 0)}")
        print(f"Процент успешных сделок: {stats.get('win_rate', 0):.2%}")
        
        print(f"\nОбщий P&L: ${stats.get('total_pnl', 0):,.2f}")
        print(f"Средний P&L на сделку: ${stats.get('avg_pnl', 0):,.2f}")
        print(f"Средняя прибыль: ${stats.get('avg_win', 0):,.2f}")
        print(f"Средний убыток: ${stats.get('avg_loss', 0):,.2f}")
        
        print(f"\nProfit Factor: {stats.get('profit_factor', 0):.2f}")
        print(f"Максимальная просадка: {stats.get('max_drawdown', 0):.2%}")
        print(f"Коэффициент Шарпа: {stats.get('sharpe_ratio', 0):.2f}")
        
        # Анализ сигналов
        if result.signal_log:
            signal_types = [s['signal_type'] for s in result.signal_log]
            long_signals = signal_types.count('long')
            short_signals = signal_types.count('short')
            
            print(f"\nСигналы на покупку: {long_signals}")
            print(f"Сигналы на продажу: {short_signals}")
            
            # Анализ уверенности в сигналах
            confidences = [s['confidence'] for s in result.signal_log]
            print(f"Средняя уверенность в сигналах: {np.mean(confidences):.2f}")
            print(f"Медианная уверенность в сигналах: {np.median(confidences):.2f}")
        
        print("="*50)
    
    def optimize_parameters(self, 
                          start_date: str, 
                          end_date: str,
                          param_ranges: Dict[str, List] = None) -> Dict[str, Any]:
        """
        Оптимизация параметров стратегии
        
        Args:
            start_date: Начальная дата
            end_date: Конечная дата
            param_ranges: Диапазоны параметров для оптимизации
            
        Returns:
            Результаты оптимизации
        """
        if param_ranges is None:
            param_ranges = OPTIMIZATION_CONFIG['parameter_ranges']
        
        logger.info("Начало оптимизации параметров")
        
        best_params = {}
        best_metric = float('-inf')
        results = []
        
        # Генерация всех комбинаций параметров
        from itertools import product
        
        param_names = list(param_ranges.keys())
        param_values = list(param_ranges.values())
        
        total_combinations = np.prod([len(vals) for vals in param_values])
        logger.info(f"Всего комбинаций параметров: {total_combinations}")
        
        for i, combination in enumerate(product(*param_values)):
            # Обновление конфигурации
            test_config = {}
            for name, value in zip(param_names, combination):
                test_config[name] = value
            
            try:
                # Запуск бэктестинга с новыми параметрами
                result = self.run_backtest(start_date, end_date)
                
                # Выбор метрики оптимизации
                metric = result.stats.get(OPTIMIZATION_CONFIG['optimization_metric'], 0)
                
                results.append({
                    'params': dict(zip(param_names, combination)),
                    'metric': metric,
                    'stats': result.stats
                })
                
                # Обновление лучших параметров
                if metric > best_metric:
                    best_metric = metric
                    best_params = dict(zip(param_names, combination))
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Прогресс: {i + 1}/{total_combinations}")
                    
            except Exception as e:
                logger.warning(f"Ошибка при тестировании параметров {combination}: {e}")
                continue
        
        logger.info(f"Оптимизация завершена. Лучшие параметры: {best_params}")
        
        return {
            'best_params': best_params,
            'best_metric': best_metric,
            'all_results': results
        } 