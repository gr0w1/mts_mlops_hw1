"""
Этап 1 пайплайна: загрузка входного файла.

Сервис ждёт файл ./input/test.csv (в формате test.csv).
Имя файла можно переопределить переменной окружения INPUT_FILENAME.
"""
import os

import pandas as pd

INPUT_DIR = os.getenv("INPUT_DIR", "/app/input")
INPUT_FILENAME = os.getenv("INPUT_FILENAME", "test.csv")


def load_input_data() -> pd.DataFrame:
    input_path = os.path.join(INPUT_DIR, INPUT_FILENAME)

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Не найден входной файл: {input_path}. "
            f"Положите {INPUT_FILENAME} в смонтированную директорию ./input."
        )

    df = pd.read_csv(input_path)
    return df
