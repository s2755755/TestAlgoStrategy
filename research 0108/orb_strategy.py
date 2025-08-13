"""
Основной модуль стратегии Opening Range Breakout (ORB)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
from enum import Enum

import config
from data_loader import DataLoader
from indicators import TechnicalIndicators

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SignalType(Enum):
    """Типы торговых сигналов"""
    LONG = "long"
    SHORT = "short"
    NONE = "none"

class EntryType(Enum):
    """Типы входа в позицию"""
    AGGRESSIVE = "aggressive"
    CONSERVATIVE = "conservative"

@dataclass
class TradeSignal:
    """Класс для хранения торгового сигнала"""
    signal_type: SignalType
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    confidence: float
    conditions_met: Dict[str, bool]
    volume_confirm: bool
    breakout_strength: float

@dataclass
class Trade:
    """Класс для хранения информации о сделке"""
    signal: TradeSignal
    entry_time: datetime
    exit_time: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    stop_loss: float
    take_profit: float
    position_size: float
    pnl: Optional[float]
    pnl_percent: Optional[float]
    status: str  # 'open', 'closed', 'stopped'

class ORBStrategy:
    """Основной класс стратегии ORB"""
    
    def __init__(self, strategy_config: Dict[str, Any] = None):
        """
        Инициализация стратегии
        
        Args:
            strategy_config: Конфигурация стратегии
        """
        self.config = strategy_config or {}
        self.data_loader = DataLoader(
            symbol=config.MARKET_CONFIG['symbol'],
            timeframe=config.MARKET_CONFIG['timeframe']
        )
        self.indicators = TechnicalIndicators()
        self.trades: List[Trade] = []
        self.daily_trades = 0
        self.daily_pnl = 0.0
        
    def analyze_market_conditions(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Анализ рыночных условий
        
        Args:
            data: Рыночные данные
            
        Returns:
            Словарь с характеристиками рынка
        """
        if data.empty:
            return {}
        
        # Получение режима рынка
        market_regime = self.data_loader.get_market_regime(data)
        
        # Анализ волатильности
        current_atr = data['ATR_Percent'].iloc[-1]
        avg_atr = data['ATR_Percent'].mean()
        
        # Анализ объема
        current_volume = data['Relative_Volume'].iloc[-1]
        avg_volume = data['Relative_Volume'].mean()
        
        # Анализ диапазона открытия
        opening_range_data = self.data_loader.get_opening_range_data(
            data, config.ORB_CONFIG['range_period']
        )
        
        if not opening_range_data.empty:
            latest_range = opening_range_data.iloc[-1]
            range_percent = latest_range['Opening_Range_Percent']
            range_sufficient = range_percent > config.ORB_CONFIG['min_range_percent']
        else:
            range_sufficient = False
            range_percent = 0
        
        return {
            'market_regime': market_regime,
                    'volatility_sufficient': current_atr > config.VOLATILITY_CONFIG['min_atr_percent'],
        'volume_sufficient': current_volume > config.VOLATILITY_CONFIG['volume_threshold'],
            'range_sufficient': range_sufficient,
            'range_percent': range_percent,
            'current_atr': current_atr,
            'avg_atr': avg_atr,
            'current_volume': current_volume,
            'avg_volume': avg_volume,
                    'market_ready': (
            current_atr > config.VOLATILITY_CONFIG['min_atr_percent'] and
            current_volume > config.VOLATILITY_CONFIG['volume_threshold'] and
            range_sufficient
        )
        }
    
    def detect_breakout(self, data: pd.DataFrame, date: datetime.date) -> Optional[TradeSignal]:
        """
        Обнаружение пробоя диапазона открытия
        
        Args:
            data: Рыночные данные
            date: Дата для анализа
            
        Returns:
            Торговый сигнал или None
        """
        # Получение данных за указанную дату
        day_data = data[data.index.date == date]
        
        if day_data.empty:
            return None
        
        # Для дневных данных используем предыдущий день как диапазон открытия
        prev_date = date - timedelta(days=1)
        prev_day_data = data[data.index.date == prev_date]
        
        if prev_day_data.empty:
            return None
        
        # Определение уровней диапазона открытия (предыдущий день)
        opening_high = prev_day_data['High'].max()
        opening_low = prev_day_data['Low'].min()
        
        # Текущая цена
        current_price = day_data['Close'].iloc[-1]
        
        # Определение пробоя
        breakout_buffer = config.ORB_CONFIG['breakout_buffer']
        
        if current_price > opening_high * (1 + breakout_buffer):
            # Long сигнал
            return self._create_long_signal(
                day_data.iloc[-1], 
                day_data.index[-1],
                opening_high,
                opening_high,
                opening_low,
                day_data
            )
        elif current_price < opening_low * (1 - breakout_buffer):
            # Short сигнал
            return self._create_short_signal(
                day_data.iloc[-1],
                day_data.index[-1],
                opening_low,
                opening_high,
                opening_low,
                day_data
            )
        
        return None
    
    def _create_long_signal(self, 
                           row: pd.Series, 
                           timestamp: pd.Timestamp,
                           breakout_level: float,
                           opening_high: float,
                           opening_low: float,
                           day_data: pd.DataFrame) -> Optional[TradeSignal]:
        """
        Создание сигнала на покупку
        
        Args:
            row: Текущая свеча
            timestamp: Время сигнала
            breakout_level: Уровень пробоя
            opening_high: Максимум диапазона открытия
            opening_low: Минимум диапазона открытия
            day_data: Данные за день
            
        Returns:
            Сигнал на покупку или None
        """
        # Проверка условий для long сигнала
        conditions = self._check_long_conditions(row, day_data)
        
        if not conditions['all_conditions_met']:
            return None
        
        # Расчет уровней
        entry_price = row['Close']
        stop_loss = entry_price * (1 - config.RISK_CONFIG['stop_loss_percent'])
        take_profit = entry_price * (1 + config.RISK_CONFIG['stop_loss_percent'] * config.RISK_CONFIG['take_profit_ratio'])
        
        # Расчет силы пробоя
        breakout_strength = (entry_price - breakout_level) / row['ATR']
        
        # Расчет уверенности
        confidence = self._calculate_confidence(conditions, breakout_strength, row)
        
        return TradeSignal(
            signal_type=SignalType.LONG,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_time=timestamp,
            confidence=confidence,
            conditions_met=conditions,
            volume_confirm=row['Volume'] > row['Volume_SMA'],
            breakout_strength=breakout_strength
        )
    
    def _create_short_signal(self, 
                            row: pd.Series, 
                            timestamp: pd.Timestamp,
                            breakout_level: float,
                            opening_high: float,
                            opening_low: float,
                            day_data: pd.DataFrame) -> Optional[TradeSignal]:
        """
        Создание сигнала на продажу
        
        Args:
            row: Текущая свеча
            timestamp: Время сигнала
            breakout_level: Уровень пробоя
            opening_high: Максимум диапазона открытия
            opening_low: Минимум диапазона открытия
            day_data: Данные за день
            
        Returns:
            Сигнал на продажу или None
        """
        # Проверка условий для short сигнала
        conditions = self._check_short_conditions(row, day_data)
        
        if not conditions['all_conditions_met']:
            return None
        
        # Расчет уровней
        entry_price = row['Close']
        stop_loss = entry_price * (1 + config.RISK_CONFIG['stop_loss_percent'])
        take_profit = entry_price * (1 - config.RISK_CONFIG['stop_loss_percent'] * config.RISK_CONFIG['take_profit_ratio'])
        
        # Расчет силы пробоя
        breakout_strength = (breakout_level - entry_price) / row['ATR']
        
        # Расчет уверенности
        confidence = self._calculate_confidence(conditions, breakout_strength, row)
        
        return TradeSignal(
            signal_type=SignalType.SHORT,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_time=timestamp,
            confidence=confidence,
            conditions_met=conditions,
            volume_confirm=row['Volume'] > row['Volume_SMA'],
            breakout_strength=breakout_strength
        )
    
    def _check_long_conditions(self, row: pd.Series, day_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Проверка условий для long сигнала
        
        Args:
            row: Текущая свеча
            day_data: Данные за день
            
        Returns:
            Словарь с результатами проверки условий
        """
        # Технические условия
        technical_conditions = {
            'ema_trend': row['Close'] > row['EMA_20'],
            'ema_slope': row['EMA_20_Slope'] > 0,
            'rsi_bullish': 45 < row['RSI'] < 70,
            'macd_bullish': row['MACD_Histogram'] > 0,
            'adx_trending': row['ADX'] > 25,
            'di_plus_above': row['DI_Plus'] > row['DI_Minus']
        }
        
        # Условия объема
        volume_conditions = {
            'volume_above_sma': row['Volume'] > row['Volume_SMA'],
            'volume_breakout': row['Breakout_Volume'] > 1.2 if not pd.isna(row['Breakout_Volume']) else False,
            'mfi_bullish': row['MFI'] > 50
        }
        
        # Условия волатильности
        volatility_conditions = {
            'atr_sufficient': row['ATR_Percent'] > config.VOLATILITY_CONFIG['min_atr_percent'],
            'bb_not_squeezed': row['BB_Width'] > day_data['BB_Width'].rolling(20).mean().iloc[-1]
        }
        
        # Условия времени
        time_conditions = {
            'within_time_limit': True,  # Для дневного таймфрейма всегда True
            'after_range_formation': True  # Уже проверено в detect_breakout
        }
        
        all_conditions = {
            **technical_conditions,
            **volume_conditions,
            **volatility_conditions,
            **time_conditions
        }
        
        return {
            'technical_conditions': technical_conditions,
            'volume_conditions': volume_conditions,
            'volatility_conditions': volatility_conditions,
            'time_conditions': time_conditions,
            'all_conditions': all_conditions,
            'all_conditions_met': all(all_conditions.values())
        }
    
    def _check_short_conditions(self, row: pd.Series, day_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Проверка условий для short сигнала
        
        Args:
            row: Текущая свеча
            day_data: Данные за день
            
        Returns:
            Словарь с результатами проверки условий
        """
        # Технические условия
        technical_conditions = {
            'ema_trend': row['Close'] < row['EMA_20'],
            'ema_slope': row['EMA_20_Slope'] < 0,
            'rsi_bearish': 30 < row['RSI'] < 55,
            'macd_bearish': row['MACD_Histogram'] < 0,
            'adx_trending': row['ADX'] > 25,
            'di_minus_above': row['DI_Minus'] > row['DI_Plus']
        }
        
        # Условия объема
        volume_conditions = {
            'volume_above_sma': row['Volume'] > row['Volume_SMA'],
            'volume_breakout': row['Breakout_Volume'] > 1.2 if not pd.isna(row['Breakout_Volume']) else False,
            'mfi_bearish': row['MFI'] < 50
        }
        
        # Условия волатильности
        volatility_conditions = {
            'atr_sufficient': row['ATR_Percent'] > config.VOLATILITY_CONFIG['min_atr_percent'],
            'bb_not_squeezed': row['BB_Width'] > day_data['BB_Width'].rolling(20).mean().iloc[-1]
        }
        
        # Условия времени
        time_conditions = {
            'within_time_limit': True,  # Для дневного таймфрейма всегда True
            'after_range_formation': True  # Уже проверено в detect_breakout
        }
        
        all_conditions = {
            **technical_conditions,
            **volume_conditions,
            **volatility_conditions,
            **time_conditions
        }
        
        return {
            'technical_conditions': technical_conditions,
            'volume_conditions': volume_conditions,
            'volatility_conditions': volatility_conditions,
            'time_conditions': time_conditions,
            'all_conditions': all_conditions,
            'all_conditions_met': all(all_conditions.values())
        }
    
    def _calculate_confidence(self, 
                            conditions: Dict[str, Any], 
                            breakout_strength: float,
                            row: pd.Series) -> float:
        """
        Расчет уверенности в сигнале
        
        Args:
            conditions: Условия сигнала
            breakout_strength: Сила пробоя
            row: Текущая свеча
            
        Returns:
            Уверенность от 0 до 1
        """
        # Базовая уверенность на основе выполнения условий
        met_conditions = sum(conditions['all_conditions'].values())
        total_conditions = len(conditions['all_conditions'])
        base_confidence = met_conditions / total_conditions
        
        # Множитель на основе силы пробоя
        strength_multiplier = min(breakout_strength / 2, 1.0)
        
        # Множитель на основе объема
        volume_multiplier = min(row['Relative_Volume'] / 2, 1.0)
        
        # Множитель на основе RSI
        rsi_multiplier = 1.0
        if row['RSI'] > 50:
            rsi_multiplier = min(row['RSI'] / 70, 1.0)
        else:
            rsi_multiplier = min((100 - row['RSI']) / 30, 1.0)
        
        # Итоговая уверенность
        confidence = base_confidence * strength_multiplier * volume_multiplier * rsi_multiplier
        
        return min(confidence, 1.0)
    
    def execute_trade(self, signal: TradeSignal, position_size: float) -> Trade:
        """
        Выполнение торговой сделки
        
        Args:
            signal: Торговый сигнал
            position_size: Размер позиции
            
        Returns:
            Объект сделки
        """
        trade = Trade(
            signal=signal,
            entry_time=signal.entry_time,
            exit_time=None,
            entry_price=signal.entry_price,
            exit_price=None,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            position_size=position_size,
            pnl=None,
            pnl_percent=None,
            status='open'
        )
        
        self.trades.append(trade)
        self.daily_trades += 1
        
        logger.info(f"Открыта сделка: {signal.signal_type.value} по цене {signal.entry_price}")
        
        return trade
    
    def update_trades(self, current_data: pd.DataFrame) -> List[Trade]:
        """
        Обновление статуса открытых сделок
        
        Args:
            current_data: Текущие рыночные данные
            
        Returns:
            Список обновленных сделок
        """
        if current_data.empty:
            return []
        
        current_price = current_data['Close'].iloc[-1]
        current_time = current_data.index[-1]
        
        updated_trades = []
        
        for trade in self.trades:
            if trade.status != 'open':
                continue
            
            # Проверка стоп-лосса
            if (trade.signal.signal_type == SignalType.LONG and 
                current_price <= trade.stop_loss):
                trade = self._close_trade(trade, current_price, current_time, 'stop_loss')
            elif (trade.signal.signal_type == SignalType.SHORT and 
                  current_price >= trade.stop_loss):
                trade = self._close_trade(trade, current_price, current_time, 'stop_loss')
            
            # Проверка тейк-профита
            elif (trade.signal.signal_type == SignalType.LONG and 
                  current_price >= trade.take_profit):
                trade = self._close_trade(trade, current_price, current_time, 'take_profit')
            elif (trade.signal.signal_type == SignalType.SHORT and 
                  current_price <= trade.take_profit):
                trade = self._close_trade(trade, current_price, current_time, 'take_profit')
            
            # Проверка трейлинг-стопа
            else:
                trade = self._update_trailing_stop(trade, current_price, current_time)
            
            updated_trades.append(trade)
        
        return updated_trades
    
    def _close_trade(self, trade: Trade, exit_price: float, exit_time: datetime, reason: str) -> Trade:
        """
        Закрытие сделки
        
        Args:
            trade: Сделка для закрытия
            exit_price: Цена закрытия
            exit_time: Время закрытия
            reason: Причина закрытия
            
        Returns:
            Обновленная сделка
        """
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.status = 'closed'
        
        # Расчет P&L
        if trade.signal.signal_type == SignalType.LONG:
            trade.pnl = (exit_price - trade.entry_price) * trade.position_size
        else:
            trade.pnl = (trade.entry_price - exit_price) * trade.position_size
        
        trade.pnl_percent = trade.pnl / (trade.entry_price * trade.position_size) * 100
        
        # Обновление дневного P&L
        self.daily_pnl += trade.pnl
        
        logger.info(f"Закрыта сделка: {reason}, P&L: {trade.pnl:.2f} ({trade.pnl_percent:.2f}%)")
        
        return trade
    
    def _update_trailing_stop(self, trade: Trade, current_price: float, current_time: datetime) -> Trade:
        """
        Обновление трейлинг-стопа
        
        Args:
            trade: Сделка
            current_price: Текущая цена
            current_time: Текущее время
            
        Returns:
            Обновленная сделка
        """
        trailing_distance = trade.entry_price * config.RISK_CONFIG['trailing_stop_percent']
        
        if trade.signal.signal_type == SignalType.LONG:
            # Для long позиции трейлинг-стоп движется вверх
            new_stop = current_price - trailing_distance
            if new_stop > trade.stop_loss:
                trade.stop_loss = new_stop
        else:
            # Для short позиции трейлинг-стоп движется вниз
            new_stop = current_price + trailing_distance
            if new_stop < trade.stop_loss:
                trade.stop_loss = new_stop
        
        return trade
    
    def reset_daily_counters(self):
        """Сброс дневных счетчиков"""
        self.daily_trades = 0
        self.daily_pnl = 0.0
    
    def get_strategy_stats(self) -> Dict[str, Any]:
        """
        Получение статистики стратегии
        
        Returns:
            Словарь со статистикой
        """
        if not self.trades:
            return {}
        
        closed_trades = [t for t in self.trades if t.status == 'closed']
        
        if not closed_trades:
            return {}
        
        # Базовая статистика
        total_trades = len(closed_trades)
        winning_trades = len([t for t in closed_trades if t.pnl > 0])
        losing_trades = len([t for t in closed_trades if t.pnl < 0])
        
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # P&L статистика
        total_pnl = sum(t.pnl for t in closed_trades)
        avg_pnl = total_pnl / total_trades if total_trades > 0 else 0
        
        winning_pnl = [t.pnl for t in closed_trades if t.pnl > 0]
        losing_pnl = [t.pnl for t in closed_trades if t.pnl < 0]
        
        avg_win = np.mean(winning_pnl) if winning_pnl else 0
        avg_loss = np.mean(losing_pnl) if losing_pnl else 0
        
        profit_factor = abs(sum(winning_pnl) / sum(losing_pnl)) if losing_pnl else float('inf')
        
        # Максимальная просадка
        cumulative_pnl = np.cumsum([t.pnl for t in closed_trades])
        max_drawdown = 0
        peak = cumulative_pnl[0]
        
        for pnl in cumulative_pnl:
            if pnl > peak:
                peak = pnl
            drawdown = peak - pnl
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_pnl': avg_pnl,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': self._calculate_sharpe_ratio(closed_trades)
        }
    
    def _calculate_sharpe_ratio(self, trades: List[Trade]) -> float:
        """
        Расчет коэффициента Шарпа
        
        Args:
            trades: Список сделок
            
        Returns:
            Коэффициент Шарпа
        """
        if not trades:
            return 0.0
        
        returns = [t.pnl_percent for t in trades]
        avg_return = np.mean(returns)
        std_return = np.std(returns)
        
        if std_return == 0:
            return 0.0
        
        # Годовая доходность (предполагаем 252 торговых дня)
        sharpe_ratio = (avg_return * 252) / (std_return * np.sqrt(252))
        
        return sharpe_ratio 