"""
Модуль для загрузки и обработки рыночных данных
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import pytz
from typing import Optional, Tuple, Dict, Any
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """Класс для загрузки и обработки рыночных данных"""
    
    def __init__(self, symbol: str = '^DJI', timeframe: str = '1d'):
        """
        Инициализация загрузчика данных
        
        Args:
            symbol: Символ инструмента
            timeframe: Таймфрейм данных
        """
        self.symbol = symbol
        self.timeframe = timeframe
        self.est_tz = pytz.timezone('US/Eastern')
        
    def get_market_data(self, 
                       start_date: str, 
                       end_date: str,
                       include_volume: bool = True) -> pd.DataFrame:
        """
        Загрузка рыночных данных
        
        Args:
            start_date: Начальная дата (YYYY-MM-DD)
            end_date: Конечная дата (YYYY-MM-DD)
            include_volume: Включить данные объема
            
        Returns:
            DataFrame с рыночными данными
        """
        try:
            ticker = yf.Ticker(self.symbol)
            
            # Загрузка данных
            data = ticker.history(
                start=start_date,
                end=end_date,
                interval=self.timeframe,
                prepost=True
            )
            
            if data.empty:
                raise ValueError(f"Нет данных для {self.symbol} в указанный период")
            
            # Очистка и обработка данных
            data = self._clean_data(data)

            # ========== НАЧАЛО НОВОГО КОДА ==========
            data = self._add_trend_indicators(data)  # 2. Добавление трендовых индикаторов
            # ========== КОНЕЦ НОВОГО КОДА ==========

            # Добавление технических индикаторов
            if include_volume:
                data = self._add_volume_indicators(data)
            
            logger.info(f"Загружено {len(data)} записей для {self.symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Ошибка при загрузке данных: {e}")
            raise
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Очистка и подготовка данных
        
        Args:
            data: Исходные данные
            
        Returns:
            Очищенные данные
        """
        # Удаление строк с нулевыми значениями
        data = data[data['Volume'] > 0]
        
        # Удаление дубликатов
        data = data[~data.index.duplicated(keep='first')]
        
        # Сортировка по времени
        data = data.sort_index()
        
        # Добавление временных меток
        data['Date'] = data.index.date
        data['Time'] = data.index.time
        data['DateTime'] = data.index
        
        return data
    
    def _add_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление индикаторов объема
        
        Args:
            data: Исходные данные
            
        Returns:
            Данные с индикаторами объема
        """
        # Средний объем за последние 5 дней
        data['Volume_MA5'] = data['Volume'].rolling(window=5).mean()
        
        # Относительный объем
        data['Relative_Volume'] = data['Volume'] / data['Volume_MA5']
        
        # Кумулятивный объем
        data['Cumulative_Volume'] = data['Volume'].cumsum()
        
        # Объем в процентах от дневного объема
        data['Volume_Percent'] = data.groupby(data.index.date)['Volume'].transform(
            lambda x: x / x.sum() * 100
        )
        
        return data
    
    def get_opening_range_data(self, 
                              data: pd.DataFrame, 
                              range_minutes: int = 30) -> pd.DataFrame:
        """
        Получение данных диапазона открытия
        
        Args:
            data: Рыночные данные
            range_minutes: Период диапазона открытия в минутах
            
        Returns:
            Данные с информацией о диапазоне открытия
        """
        # Группировка по дням
        daily_data = data.groupby(data.index.date)
        
        opening_ranges = []
        
        for date, day_data in daily_data:
            # Получение данных за первые range_minutes минут
            session_start = pd.Timestamp(date).replace(
                hour=9, minute=30, second=0, microsecond=0
            ).tz_localize(None)
            session_end = session_start + timedelta(minutes=range_minutes)
            
            opening_data = day_data[
                (day_data.index >= session_start) & 
                (day_data.index <= session_end)
            ]
            
            if not opening_data.empty:
                opening_high = opening_data['High'].max()
                opening_low = opening_data['Low'].min()
                opening_close = opening_data['Close'].iloc[-1]
                opening_volume = opening_data['Volume'].sum()
                
                opening_ranges.append({
                    'Date': date,
                    'Opening_High': opening_high,
                    'Opening_Low': opening_low,
                    'Opening_Close': opening_close,
                    'Opening_Range': opening_high - opening_low,
                    'Opening_Range_Percent': (opening_high - opening_low) / opening_low,
                    'Opening_Volume': opening_volume,
                    'Range_Minutes': range_minutes
                })
        
        return pd.DataFrame(opening_ranges)
    
    def get_session_data(self, 
                        data: pd.DataFrame, 
                        start_time: str = '09:30',
                        end_time: str = '16:00') -> pd.DataFrame:
        """
        Получение данных торговой сессии
        
        Args:
            data: Рыночные данные
            start_time: Время начала сессии
            end_time: Время окончания сессии
            
        Returns:
            Данные торговой сессии
        """
        session_data = []
        
        for date, day_data in data.groupby(data.index.date):
            session_start = pd.Timestamp(date).replace(
                hour=int(start_time.split(':')[0]),
                minute=int(start_time.split(':')[1])
            )
            session_end = pd.Timestamp(date).replace(
                hour=int(end_time.split(':')[0]),
                minute=int(end_time.split(':')[1])
            )
            
            day_session = day_data[
                (day_data.index >= session_start) & 
                (day_data.index <= session_end)
            ]
            
            if not day_session.empty:
                session_data.append(day_session)
        
        if session_data:
            return pd.concat(session_data)
        else:
            return pd.DataFrame()

    def _add_trend_indicators(self, data: pd.DataFrame) -> pd.DataFrame:  # <-- НОВЫЙ МЕТОД
        """Добавление трендовых индикаторов"""
        data[['ADX_14', 'DMP_14', 'DMN_14']] = data.ta.adx(length=14)
        data['EMA_20'] = data.ta.ema(length=20)
        return data
    
    def calculate_volatility_metrics(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Расчет метрик волатильности
        
        Args:
            data: Рыночные данные
            
        Returns:
            Данные с метриками волатильности
        """
        # True Range
        data['TR'] = np.maximum(
            data['High'] - data['Low'],
            np.maximum(
                abs(data['High'] - data['Close'].shift(1)),
                abs(data['Low'] - data['Close'].shift(1))
            )
        )
        
        # Average True Range (ATR)
        data['ATR'] = data['TR'].rolling(window=14).mean()
        
        # ATR в процентах от цены
        data['ATR_Percent'] = data['ATR'] / data['Close'] * 100
        
        # Историческая волатильность (20 периодов)
        data['Returns'] = data['Close'].pct_change()
        data['Historical_Volatility'] = data['Returns'].rolling(window=20).std() * np.sqrt(252)
        
        # Волатильность за последние 5 дней
        data['Volatility_5d'] = data['Returns'].rolling(window=5).std() * np.sqrt(252)

        #  ADX с тремя компонентами не используется
        # data[['ADX', '+DI', '-DI']] = data.ta.adx(length=14)
        return data
    
    def get_market_regime(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Определение режима рынка
        
        Args:
            data: Рыночные данные
            
        Returns:
            Словарь с характеристиками режима рынка
        """
        if data.empty:
            return {}
        
        # Текущая волатильность
        current_atr = data['ATR_Percent'].iloc[-1]
        avg_atr = data['ATR_Percent'].mean()
        
        # Тренд
        ema_20 = data['Close'].ewm(span=20).mean()
        current_trend = 'bullish' if data['Close'].iloc[-1] > ema_20.iloc[-1] else 'bearish'
        
        # Объем
        current_volume = data['Relative_Volume'].iloc[-1]
        avg_volume = data['Relative_Volume'].mean()
        
        # Волатильность
        volatility_regime = 'high' if current_atr > avg_atr * 1.2 else 'low'
        
        return {
            'current_atr': current_atr,
            'avg_atr': avg_atr,
            'trend': current_trend,
            'volume_regime': 'high' if current_volume > 1.2 else 'low',
            'volatility_regime': volatility_regime,
            'market_condition': 'trending' if current_atr > avg_atr else 'ranging'
        } 