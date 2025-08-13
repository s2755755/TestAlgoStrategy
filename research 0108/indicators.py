"""
Модуль с техническими индикаторами для стратегии ORB
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
# Замена ta на pandas_ta
import pandas_ta as ta  # Установить: pip install pandas_ta
import logging

logger = logging.getLogger(__name__)

class TechnicalIndicators:
    """Класс для расчета технических индикаторов"""
    
    def __init__(self):
        """Инициализация индикаторов"""
        pass
    
    def calculate_all_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Расчет всех технических индикаторов
        
        Args:
            data: Рыночные данные
            
        Returns:
            Данные с индикаторами
        """
        # Трендовые индикаторы
        data = self._add_trend_indicators(data)
        
        # Осцилляторы
        data = self._add_oscillators(data)
        
        # Индикаторы объема
        data = self._add_volume_indicators(data)
        
        # Индикаторы волатильности
        data = self._add_volatility_indicators(data)
        
        # Специальные индикаторы для ORB
        data = self._add_orb_indicators(data)
        
        return data
    
    def _add_trend_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление трендовых индикаторов
        
        Args:
            data: Рыночные данные
            
        Returns:
            Данные с трендовыми индикаторами
        """
        # EMA
        data['EMA_10'] = data['Close'].ewm(span=10).mean()
        data['EMA_20'] = data['Close'].ewm(span=20).mean()
        data['EMA_50'] = data['Close'].ewm(span=50).mean()
        
        # Наклон EMA
        data['EMA_20_Slope'] = data['EMA_20'].diff(5) / data['EMA_20'].shift(5)
        
        # ADX (Average Directional Index)
        data['ADX'] = ta.trend.adx(data['High'], data['Low'], data['Close'], window=14)
        data['DI_Plus'] = ta.trend.adx_pos(data['High'], data['Low'], data['Close'], window=14)
        data['DI_Minus'] = ta.trend.adx_neg(data['High'], data['Low'], data['Close'], window=14)
        
        # MACD
        data['MACD'] = ta.trend.macd(data['Close'], window_slow=26, window_fast=12)
        data['MACD_Signal'] = ta.trend.macd_signal(data['Close'], window_slow=26, window_fast=12, window_sign=9)
        data['MACD_Histogram'] = data['MACD'] - data['MACD_Signal']
        
        # Parabolic SAR
        data['PSAR'] = ta.trend.psar_down(data['High'], data['Low'], data['Close'])
        
        return data
    
    def _add_oscillators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление осцилляторов
        
        Args:
            data: Рыночные данные
            
        Returns:
            Данные с осцилляторами
        """
        # RSI
        data['RSI'] = ta.momentum.rsi(data['Close'], window=14)
        
        # Stochastic
        data['Stoch_K'] = ta.momentum.stoch(data['High'], data['Low'], data['Close'], window=14)
        data['Stoch_D'] = ta.momentum.stoch_signal(data['High'], data['Low'], data['Close'], window=14)
        
        # Williams %R
        data['Williams_R'] = ta.momentum.williams_r(data['High'], data['Low'], data['Close'], lbp=14)
        
        # CCI (Commodity Channel Index)
        data['CCI'] = ta.trend.cci(data['High'], data['Low'], data['Close'], window=20)
        
        # ROC (Rate of Change)
        data['ROC'] = ta.momentum.roc(data['Close'], window=10)
        
        # ATR (Average True Range)
        data['ATR'] = ta.volatility.average_true_range(data['High'], data['Low'], data['Close'], window=14)
        data['ATR_Percent'] = data['ATR'] / data['Close'] * 100
        
        return data
    
    def _add_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление индикаторов объема
        
        Args:
            data: Рыночные данные
            
        Returns:
            Данные с индикаторами объема
        """
        # Volume SMA
        data['Volume_SMA'] = data['Volume'].rolling(window=20).mean()
        
        # Volume Rate of Change
        data['Volume_ROC'] = data['Volume'].pct_change(periods=10)
        
        # On Balance Volume (OBV)
        data['OBV'] = ta.volume.on_balance_volume(data['Close'], data['Volume'])
        
        # Volume Price Trend (VPT)
        data['VPT'] = ta.volume.volume_price_trend(data['Close'], data['Volume'])
        
        # Money Flow Index (MFI)
        data['MFI'] = ta.volume.money_flow_index(data['High'], data['Low'], data['Close'], data['Volume'], window=14)
        
        # Accumulation/Distribution Line
        data['ADL'] = ta.volume.acc_dist_index(data['High'], data['Low'], data['Close'], data['Volume'])
        
        # Chaikin Money Flow
        data['CMF'] = ta.volume.chaikin_money_flow(data['High'], data['Low'], data['Close'], data['Volume'], window=20)
        
        return data
    
    def _add_volatility_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление индикаторов волатильности
        
        Args:
            data: Рыночные данные
            
        Returns:
            Данные с индикаторами волатильности
        """
        # Bollinger Bands
        data['BB_Upper'] = ta.volatility.bollinger_hband(data['Close'], window=20, window_dev=2)
        data['BB_Lower'] = ta.volatility.bollinger_lband(data['Close'], window=20, window_dev=2)
        data['BB_Middle'] = ta.volatility.bollinger_mavg(data['Close'], window=20)
        data['BB_Width'] = (data['BB_Upper'] - data['BB_Lower']) / data['BB_Middle']
        
        # Keltner Channel
        data['KC_Upper'] = ta.volatility.keltner_channel_hband(data['High'], data['Low'], data['Close'], window=20)
        data['KC_Lower'] = ta.volatility.keltner_channel_lband(data['High'], data['Low'], data['Close'], window=20)
        data['KC_Middle'] = ta.volatility.keltner_channel_mband(data['High'], data['Low'], data['Close'], window=20)
        
        # Donchian Channel
        data['DC_Upper'] = ta.volatility.donchian_channel_hband(data['High'], data['Low'], data['Close'], window=20)
        data['DC_Lower'] = ta.volatility.donchian_channel_lband(data['High'], data['Low'], data['Close'], window=20)
        data['DC_Middle'] = ta.volatility.donchian_channel_mband(data['High'], data['Low'], data['Close'], window=20)
        
        return data
    
    def _add_orb_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление специальных индикаторов для ORB стратегии
        
        Args:
            data: Рыночные данные
            
        Returns:
            Данные с ORB индикаторами
        """
        # Позиция цены относительно диапазона открытия
        data['Price_Position'] = self._calculate_price_position(data)
        
        # Сила пробоя
        data['Breakout_Strength'] = self._calculate_breakout_strength(data)
        
        # Объем при пробое
        data['Breakout_Volume'] = self._calculate_breakout_volume(data)
        
        # Время в диапазоне
        data['Time_In_Range'] = self._calculate_time_in_range(data)
        
        # Ложные пробои
        data['False_Breakouts'] = self._calculate_false_breakouts(data)
        
        return data
    
    def _calculate_price_position(self, data: pd.DataFrame) -> pd.Series:
        """
        Расчет позиции цены относительно диапазона открытия
        
        Args:
            data: Рыночные данные
            
        Returns:
            Серия с позицией цены
        """
        # Группировка по дням
        daily_data = data.groupby(data.index.date)
        price_position = pd.Series(index=data.index, dtype=float)
        
        for date, day_data in daily_data:
            # Получение диапазона открытия (первые 30 минут)
            session_start = pd.Timestamp(date).replace(hour=9, minute=30).tz_localize(None)
            session_end = session_start + pd.Timedelta(minutes=30)
            
            opening_data = day_data[
                (day_data.index >= session_start) & 
                (day_data.index <= session_end)
            ]
            
            if not opening_data.empty:
                opening_high = opening_data['High'].max()
                opening_low = opening_data['Low'].min()
                opening_range = opening_high - opening_low
                
                if opening_range > 0:
                    # Позиция цены в диапазоне (0-1)
                    position = (day_data['Close'] - opening_low) / opening_range
                    price_position.loc[day_data.index] = position
        
        return price_position
    
    def _calculate_breakout_strength(self, data: pd.DataFrame) -> pd.Series:
        """
        Расчет силы пробоя
        
        Args:
            data: Рыночные данные
            
        Returns:
            Серия с силой пробоя
        """
        breakout_strength = pd.Series(index=data.index, dtype=float)
        
        # Группировка по дням
        daily_data = data.groupby(data.index.date)
        
        for date, day_data in daily_data:
            # Получение диапазона открытия
            session_start = pd.Timestamp(date).replace(hour=9, minute=30).tz_localize(None)
            session_end = session_start + pd.Timedelta(minutes=30)
            
            opening_data = day_data[
                (day_data.index >= session_start) & 
                (day_data.index <= session_end)
            ]
            
            if not opening_data.empty:
                opening_high = opening_data['High'].max()
                opening_low = opening_data['Low'].min()
                
                # Сила пробоя = (цена - уровень пробоя) / ATR
                for idx in day_data.index:
                    if day_data.loc[idx, 'Close'] > opening_high:
                        strength = (day_data.loc[idx, 'Close'] - opening_high) / day_data.loc[idx, 'ATR']
                        breakout_strength.loc[idx] = strength
                    elif day_data.loc[idx, 'Close'] < opening_low:
                        strength = (opening_low - day_data.loc[idx, 'Close']) / day_data.loc[idx, 'ATR']
                        breakout_strength.loc[idx] = -strength
        
        return breakout_strength
    
    def _calculate_breakout_volume(self, data: pd.DataFrame) -> pd.Series:
        """
        Расчет объема при пробое
        
        Args:
            data: Рыночные данные
            
        Returns:
            Серия с объемом при пробое
        """
        breakout_volume = pd.Series(index=data.index, dtype=float)
        
        # Группировка по дням
        daily_data = data.groupby(data.index.date)
        
        for date, day_data in daily_data:
            # Получение диапазона открытия
            session_start = pd.Timestamp(date).replace(hour=9, minute=30).tz_localize(None)
            session_end = session_start + pd.Timedelta(minutes=30)
            
            opening_data = day_data[
                (day_data.index >= session_start) & 
                (day_data.index <= session_end)
            ]
            
            if not opening_data.empty:
                opening_high = opening_data['High'].max()
                opening_low = opening_data['Low'].min()
                avg_volume = day_data['Volume'].rolling(window=5).mean()
                
                for idx in day_data.index:
                    if (day_data.loc[idx, 'Close'] > opening_high or 
                        day_data.loc[idx, 'Close'] < opening_low):
                        volume_ratio = day_data.loc[idx, 'Volume'] / avg_volume.loc[idx]
                        breakout_volume.loc[idx] = volume_ratio
        
        return breakout_volume
    
    def _calculate_time_in_range(self, data: pd.DataFrame) -> pd.Series:
        """
        Расчет времени в диапазоне открытия
        
        Args:
            data: Рыночные данные
            
        Returns:
            Серия с временем в диапазоне
        """
        time_in_range = pd.Series(index=data.index, dtype=int)
        
        # Группировка по дням
        daily_data = data.groupby(data.index.date)
        
        for date, day_data in daily_data:
            # Получение диапазона открытия
            session_start = pd.Timestamp(date).replace(hour=9, minute=30).tz_localize(None)
            session_end = session_start + pd.Timedelta(minutes=30)
            
            opening_data = day_data[
                (day_data.index >= session_start) & 
                (day_data.index <= session_end)
            ]
            
            if not opening_data.empty:
                opening_high = opening_data['High'].max()
                opening_low = opening_data['Low'].min()
                
                # Подсчет времени в диапазоне
                in_range_count = 0
                for idx in day_data.index:
                    if opening_low <= day_data.loc[idx, 'Close'] <= opening_high:
                        in_range_count += 1
                        time_in_range.loc[idx] = in_range_count
                    else:
                        in_range_count = 0
                        time_in_range.loc[idx] = 0
        
        return time_in_range
    
    def _calculate_false_breakouts(self, data: pd.DataFrame) -> pd.Series:
        """
        Расчет ложных пробоев
        
        Args:
            data: Рыночные данные
            
        Returns:
            Серия с количеством ложных пробоев
        """
        false_breakouts = pd.Series(index=data.index, dtype=int)
        
        # Группировка по дням
        daily_data = data.groupby(data.index.date)
        
        for date, day_data in daily_data:
            # Получение диапазона открытия
            session_start = pd.Timestamp(date).replace(hour=9, minute=30).tz_localize(None)
            session_end = session_start + pd.Timedelta(minutes=30)
            
            opening_data = day_data[
                (day_data.index >= session_start) & 
                (day_data.index <= session_end)
            ]
            
            if not opening_data.empty:
                opening_high = opening_data['High'].max()
                opening_low = opening_data['Low'].min()
                
                # Подсчет ложных пробоев в первые 15 минут
                early_data = day_data[
                    (day_data.index >= session_start) & 
                    (day_data.index <= session_start + pd.Timedelta(minutes=15))
                ]
                
                false_count = 0
                for idx in early_data.index:
                    if (early_data.loc[idx, 'High'] > opening_high or 
                        early_data.loc[idx, 'Low'] < opening_low):
                        false_count += 1
                
                false_breakouts.loc[day_data.index] = false_count
        
        return false_breakouts
    
    def get_signal_conditions(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Получение условий для сигналов
        
        Args:
            data: Рыночные данные с индикаторами
            
        Returns:
            Словарь с условиями сигналов
        """
        if data.empty:
            return {}
        
        current = data.iloc[-1]
        
        # Условия для long сигнала
        long_conditions = {
            'price_above_ema': current['Close'] > current['EMA_20'],
            'ema_slope_positive': current['EMA_20_Slope'] > 0,
            'rsi_bullish': 45 < current['RSI'] < 70,
            'macd_bullish': current['MACD_Histogram'] > 0,
            'volume_confirm': current['Volume'] > current['Volume_SMA'],
            'adx_trending': current['ADX'] > 25,
            'di_plus_above_di_minus': current['DI_Plus'] > current['DI_Minus']
        }
        
        # Условия для short сигнала
        short_conditions = {
            'price_below_ema': current['Close'] < current['EMA_20'],
            'ema_slope_negative': current['EMA_20_Slope'] < 0,
            'rsi_bearish': 30 < current['RSI'] < 55,
            'macd_bearish': current['MACD_Histogram'] < 0,
            'volume_confirm': current['Volume'] > current['Volume_SMA'],
            'adx_trending': current['ADX'] > 25,
            'di_minus_above_di_plus': current['DI_Minus'] > current['DI_Plus']
        }
        
        # Условия волатильности
        volatility_conditions = {
            'atr_sufficient': current['ATR_Percent'] > 0.5,
            'bb_not_squeezed': current['BB_Width'] > current['BB_Width'].rolling(20).mean().iloc[-1],
            'kc_not_squeezed': (current['KC_Upper'] - current['KC_Lower']) / current['KC_Middle'] > 0.02
        }
        
        return {
            'long_conditions': long_conditions,
            'short_conditions': short_conditions,
            'volatility_conditions': volatility_conditions,
            'all_long_met': all(long_conditions.values()),
            'all_short_met': all(short_conditions.values()),
            'volatility_ok': all(volatility_conditions.values())
        }
        # Моделирование стресс-тестов
    def monte_carlo_orb_test(data: pd.DataFrame, n_simulations=1000):
        results = []
        for _ in range(n_simulations):
            simulated = data.copy()
            simulated['Close'] *= np.random.normal(1, 0.01, len(data))
            results.append(self.get_signal_conditions(simulated))

        return pd.DataFrame(results).describe()
