"""
Модуль для визуализации и анализа результатов стратегии ORB
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)

class StrategyVisualizer:
    """Класс для визуализации результатов стратегии"""
    
    def __init__(self):
        """Инициализация визуализатора"""
        # Настройка стилей
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def plot_equity_curve(self, equity_data: pd.DataFrame, save_path: str = None):
        """
        Построение кривой доходности
        
        Args:
            equity_data: Данные кривой доходности
            save_path: Путь для сохранения
        """
        if equity_data.empty:
            logger.warning("Нет данных для построения кривой доходности")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Кривая капитала
        ax1.plot(equity_data['timestamp'], equity_data['capital'], 
                linewidth=2, color='blue', alpha=0.8)
        ax1.set_title('Кривая доходности стратегии ORB', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Капитал ($)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # Количество открытых позиций
        ax2.plot(equity_data['timestamp'], equity_data['open_trades'], 
                linewidth=1, color='red', alpha=0.7)
        ax2.set_title('Количество открытых позиций', fontsize=12)
        ax2.set_ylabel('Количество позиций', fontsize=10)
        ax2.set_xlabel('Время', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_drawdown_analysis(self, drawdown_data: pd.DataFrame, save_path: str = None):
        """
        Анализ просадки
        
        Args:
            drawdown_data: Данные просадки
            save_path: Путь для сохранения
        """
        if drawdown_data.empty:
            logger.warning("Нет данных для анализа просадки")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Кривая просадки
        ax1.fill_between(drawdown_data['timestamp'], 
                        drawdown_data['drawdown'] * 100, 0, 
                        alpha=0.3, color='red')
        ax1.plot(drawdown_data['timestamp'], 
                drawdown_data['max_drawdown'] * 100, 
                linewidth=2, color='darkred', label='Максимальная просадка')
        ax1.set_title('Анализ просадки', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Просадка (%)', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # Распределение просадки
        ax2.hist(drawdown_data['drawdown'] * 100, bins=30, alpha=0.7, 
                color='red', edgecolor='black')
        ax2.set_title('Распределение просадки', fontsize=12)
        ax2.set_xlabel('Просадка (%)', fontsize=10)
        ax2.set_ylabel('Частота', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_trade_analysis(self, trades: List[Any], save_path: str = None):
        """
        Анализ сделок
        
        Args:
            trades: Список сделок
            save_path: Путь для сохранения
        """
        if not trades:
            logger.warning("Нет сделок для анализа")
            return
        
        # Подготовка данных
        trades_data = []
        for trade in trades:
            if trade.pnl_percent is not None:
                trades_data.append({
                    'entry_time': trade.entry_time,
                    'exit_time': trade.exit_time,
                    'pnl_percent': trade.pnl_percent,
                    'signal_type': trade.signal.signal_type.value,
                    'confidence': trade.signal.confidence,
                    'breakout_strength': trade.signal.breakout_strength,
                    'volume_confirm': trade.signal.volume_confirm
                })
        
        if not trades_data:
            logger.warning("Нет данных о сделках")
            return
        
        df = pd.DataFrame(trades_data)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Распределение доходностей
        axes[0, 0].hist(df['pnl_percent'], bins=20, alpha=0.7, 
                        color='green', edgecolor='black')
        axes[0, 0].set_title('Распределение доходностей сделок', fontsize=12)
        axes[0, 0].set_xlabel('Доходность (%)', fontsize=10)
        axes[0, 0].set_ylabel('Количество сделок', fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Доходность по типам сигналов
        signal_pnl = df.groupby('signal_type')['pnl_percent'].mean()
        axes[0, 1].bar(signal_pnl.index, signal_pnl.values, 
                       color=['blue', 'red'], alpha=0.7)
        axes[0, 1].set_title('Средняя доходность по типам сигналов', fontsize=12)
        axes[0, 1].set_ylabel('Средняя доходность (%)', fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Уверенность vs доходность
        axes[1, 0].scatter(df['confidence'], df['pnl_percent'], 
                           alpha=0.6, color='purple')
        axes[1, 0].set_title('Уверенность vs Доходность', fontsize=12)
        axes[1, 0].set_xlabel('Уверенность', fontsize=10)
        axes[1, 0].set_ylabel('Доходность (%)', fontsize=10)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Сила пробоя vs доходность
        axes[1, 1].scatter(df['breakout_strength'], df['pnl_percent'], 
                           alpha=0.6, color='orange')
        axes[1, 1].set_title('Сила пробоя vs Доходность', fontsize=12)
        axes[1, 1].set_xlabel('Сила пробоя', fontsize=10)
        axes[1, 1].set_ylabel('Доходность (%)', fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_monthly_returns(self, monthly_data: pd.DataFrame, save_path: str = None):
        """
        Анализ месячных доходностей
        
        Args:
            monthly_data: Месячные данные
            save_path: Путь для сохранения
        """
        if monthly_data.empty:
            logger.warning("Нет данных для анализа месячных доходностей")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Месячные доходности
        monthly_returns = monthly_data['monthly_return'].dropna()
        colors = ['green' if x > 0 else 'red' for x in monthly_returns]
        
        ax1.bar(range(len(monthly_returns)), monthly_returns * 100, 
                color=colors, alpha=0.7)
        ax1.set_title('Месячные доходности', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Доходность (%)', fontsize=12)
        ax1.set_xlabel('Месяц', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Кумулятивная доходность
        cumulative_returns = monthly_data['cumulative_return'].dropna()
        ax2.plot(range(len(cumulative_returns)), cumulative_returns, 
                linewidth=2, color='blue', alpha=0.8)
        ax2.set_title('Кумулятивная доходность', fontsize=12)
        ax2.set_ylabel('Кумулятивная доходность', fontsize=10)
        ax2.set_xlabel('Месяц', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_interactive_dashboard(self, result: Any, save_path: str = None):
        """
        Создание интерактивной панели управления
        
        Args:
            result: Результаты бэктестинга
            save_path: Путь для сохранения
        """
        # Создание подграфиков
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Кривая доходности', 'Просадка', 
                          'Распределение доходностей', 'Месячные доходности',
                          'Уверенность vs Доходность', 'Статистика'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # График 1: Кривая доходности
        if not result.equity_curve.empty:
            fig.add_trace(
                go.Scatter(x=result.equity_curve['timestamp'], 
                          y=result.equity_curve['capital'],
                          mode='lines', name='Капитал',
                          line=dict(color='blue', width=2)),
                row=1, col=1
            )
        
        # График 2: Просадка
        if not result.drawdown_curve.empty:
            fig.add_trace(
                go.Scatter(x=result.drawdown_curve['timestamp'],
                          y=result.drawdown_curve['drawdown'] * 100,
                          mode='lines', name='Просадка',
                          fill='tonexty', fillcolor='rgba(255,0,0,0.3)',
                          line=dict(color='red')),
                row=1, col=2
            )
        
        # График 3: Распределение доходностей
        if result.trades:
            pnl_values = [t.pnl_percent for t in result.trades if t.pnl_percent is not None]
            fig.add_trace(
                go.Histogram(x=pnl_values, nbinsx=20, name='Доходности',
                           marker_color='green', opacity=0.7),
                row=2, col=1
            )
        
        # График 4: Месячные доходности
        if not result.monthly_returns.empty:
            monthly_returns = result.monthly_returns['monthly_return'].dropna()
            colors = ['green' if x > 0 else 'red' for x in monthly_returns]
            
            fig.add_trace(
                go.Bar(x=list(range(len(monthly_returns))),
                      y=monthly_returns * 100,
                      marker_color=colors, name='Месячные доходности'),
                row=2, col=2
            )
        
        # График 5: Уверенность vs Доходность
        if result.trades:
            confidences = []
            pnls = []
            for trade in result.trades:
                if trade.pnl_percent is not None:
                    confidences.append(trade.signal.confidence)
                    pnls.append(trade.pnl_percent)
            
            fig.add_trace(
                go.Scatter(x=confidences, y=pnls,
                          mode='markers', name='Уверенность vs Доходность',
                          marker=dict(color='purple', size=8, opacity=0.6)),
                row=3, col=1
            )
        
        # График 6: Статистика (текст)
        stats = result.stats
        stats_text = f"""
        Общее количество сделок: {stats.get('total_trades', 0)}<br>
        Винрейт: {stats.get('win_rate', 0):.2%}<br>
        Общий P&L: ${stats.get('total_pnl', 0):,.2f}<br>
        Profit Factor: {stats.get('profit_factor', 0):.2f}<br>
        Максимальная просадка: {stats.get('max_drawdown', 0):.2%}<br>
        Коэффициент Шарпа: {stats.get('sharpe_ratio', 0):.2f}
        """
        
        fig.add_trace(
            go.Scatter(x=[0], y=[0], mode='text', text=[stats_text],
                      textposition='middle center', showlegend=False),
            row=3, col=2
        )
        
        # Обновление макета
        fig.update_layout(
            title_text="Панель управления стратегии ORB",
            showlegend=True,
            height=1200
        )
        
        if save_path:
            fig.write_html(save_path)
        
        fig.show()
    
    def plot_market_analysis(self, data: pd.DataFrame, save_path: str = None):
        """
        Анализ рыночных данных
        
        Args:
            data: Рыночные данные
            save_path: Путь для сохранения
        """
        if data.empty:
            logger.warning("Нет данных для анализа рынка")
            return
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 15))
        
        # График цены с EMA
        axes[0, 0].plot(data.index, data['Close'], label='Цена', alpha=0.8)
        axes[0, 0].plot(data.index, data['EMA_20'], label='EMA(20)', alpha=0.8)
        axes[0, 0].set_title('Цена и EMA(20)', fontsize=12)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # RSI
        axes[0, 1].plot(data.index, data['RSI'], color='purple', alpha=0.8)
        axes[0, 1].axhline(y=70, color='r', linestyle='--', alpha=0.5)
        axes[0, 1].axhline(y=30, color='g', linestyle='--', alpha=0.5)
        axes[0, 1].set_title('RSI(14)', fontsize=12)
        axes[0, 1].grid(True, alpha=0.3)
        
        # MACD
        axes[1, 0].plot(data.index, data['MACD'], label='MACD', alpha=0.8)
        axes[1, 0].plot(data.index, data['MACD_Signal'], label='Signal', alpha=0.8)
        axes[1, 0].bar(data.index, data['MACD_Histogram'], label='Histogram', alpha=0.5)
        axes[1, 0].set_title('MACD', fontsize=12)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Объем
        axes[1, 1].bar(data.index, data['Volume'], alpha=0.6, color='orange')
        axes[1, 1].plot(data.index, data['Volume_SMA'], color='red', linewidth=2)
        axes[1, 1].set_title('Объем', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)
        
        # ATR
        axes[2, 0].plot(data.index, data['ATR_Percent'], color='green', alpha=0.8)
        axes[2, 0].set_title('ATR (%)', fontsize=12)
        axes[2, 0].grid(True, alpha=0.3)
        
        # Bollinger Bands
        axes[2, 1].plot(data.index, data['Close'], label='Цена', alpha=0.8)
        axes[2, 1].plot(data.index, data['BB_Upper'], label='BB Upper', alpha=0.6)
        axes[2, 1].plot(data.index, data['BB_Lower'], label='BB Lower', alpha=0.6)
        axes[2, 1].fill_between(data.index, data['BB_Upper'], data['BB_Lower'], alpha=0.1)
        axes[2, 1].set_title('Bollinger Bands', fontsize=12)
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_performance_report(self, result: Any, save_path: str = None):
        """
        Создание отчета о производительности
        
        Args:
            result: Результаты бэктестинга
            save_path: Путь для сохранения
        """
        stats = result.stats
        
        report = f"""
# ОТЧЕТ О ПРОИЗВОДИТЕЛЬНОСТИ СТРАТЕГИИ ORB

## Общая статистика
- Общее количество сделок: {stats.get('total_trades', 0)}
- Прибыльных сделок: {stats.get('winning_trades', 0)}
- Убыточных сделок: {stats.get('losing_trades', 0)}
- Процент успешных сделок: {stats.get('win_rate', 0):.2%}

## Финансовые результаты
- Общий P&L: ${stats.get('total_pnl', 0):,.2f}
- Средний P&L на сделку: ${stats.get('avg_pnl', 0):,.2f}
- Средняя прибыль: ${stats.get('avg_win', 0):,.2f}
- Средний убыток: ${stats.get('avg_loss', 0):,.2f}

## Анализ рисков
- Profit Factor: {stats.get('profit_factor', 0):.2f}
- Максимальная просадка: {stats.get('max_drawdown', 0):.2%}
- Коэффициент Шарпа: {stats.get('sharpe_ratio', 0):.2f}

## Анализ сигналов
"""
        
        if result.signal_log:
            signal_types = [s['signal_type'] for s in result.signal_log]
            long_signals = signal_types.count('long')
            short_signals = signal_types.count('short')
            
            confidences = [s['confidence'] for s in result.signal_log]
            
            report += f"""
- Сигналов на покупку: {long_signals}
- Сигналов на продажу: {short_signals}
- Средняя уверенность в сигналах: {np.mean(confidences):.2f}
- Медианная уверенность в сигналах: {np.median(confidences):.2f}
"""
        
        report += """
## Рекомендации
- Анализируйте результаты на различных рыночных условиях
- Проводите регулярную оптимизацию параметров
- Следите за качеством данных и исполнения
- Учитывайте рыночные риски и ограничения
"""
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
        
        print(report)
        
        return report 