"""
Этап 2 пайплайна: препроцессинг.
На выходе 20 признаков, которые ждёт модель.
"""
import numpy as np
import pandas as pd

def haversine(lat1, lon1, lat2, lon2):
    """Расстояние по поверхности Земли между двумя точками (км)."""
    rad = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return rad * c


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создаёт новые признаки и убирает лишние колонки."""
    df_ = df.copy()
    df_["haversine"] = haversine(
        df_["lat"], df_["lon"], df_["merchant_lat"], df_["merchant_lon"]
    )
    df_["transaction_time"] = pd.to_datetime(df_["transaction_time"])
    df_["year"] = df_["transaction_time"].dt.year
    df_["month"] = df_["transaction_time"].dt.month
    df_["day"] = df_["transaction_time"].dt.day
    df_["hour"] = df_["transaction_time"].dt.hour
    df_["minute"] = df_["transaction_time"].dt.minute
    df_["weekend"] = (df_["transaction_time"].dt.dayofweek > 4).astype(int)
    return df_.drop(columns=["transaction_time", "name_1", "name_2", "street"])


def run_preproc(input_df: pd.DataFrame) -> pd.DataFrame:
    output_df = add_features(input_df)
    return output_df
