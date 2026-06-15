"""
Оркестратор сервиса: связывает 4 этапа ML-пайплайна.

Поток данных:
  ./input/test.csv  -  загрузка  -  препроцессинг  -  скоринг  -  ./output/
"""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from data_loader import load_input_data
from preprocessing import run_preproc
from scorer import make_pred, model
from output_writer import save_submission, save_feature_importances, save_score_density


def main():
    # Этап 1: загрузка
    raw_df = load_input_data()

    # Этап 2: препроцессинг
    processed_df = run_preproc(raw_df)

    # Этап 3: скоринг
    submission, y_proba = make_pred(processed_df)

    # Этап 4: выгрузка
    save_submission(submission, y_proba)

    save_feature_importances(model, top_n=5)
    save_score_density(y_proba)

if __name__ == "__main__":
    main()
