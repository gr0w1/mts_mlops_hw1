"""
Этап 4 пайплайна: выгрузка результата.
Пишет в смонтированную директорию ./output:
  - submission.csv — результат в формате sample_submission.csv
  - feature_importances.json — топ-5 важностей признаков модели
  - scores_density.png — график плотности распределения скоров

Формат submission определяется так:
  если в ./input лежит sample_submission.csv — берём его колонки 
  (id-колонку копируем как есть, последнюю колонку-таргет заполняем предсказаниями)
  иначе пишем дефолтный формат: index,target
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/app/output")
INPUT_DIR = os.getenv("INPUT_DIR", "/app/input")
SAMPLE_SUBMISSION_NAME = os.getenv("SAMPLE_SUBMISSION_NAME", "sample_submission.csv")

def save_submission(submission: pd.DataFrame, y_proba: np.ndarray) -> str:
    """Сохраняет submission.csv в формате sample_submission"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    target_values = submission["fraud_flag"]

    sample_path = os.path.join(INPUT_DIR, SAMPLE_SUBMISSION_NAME)
    if os.path.exists(sample_path):
        sample = pd.read_csv(sample_path)
        if len(sample) != len(target_values):
            raise ValueError(
                f"Число строк в {SAMPLE_SUBMISSION_NAME} ({len(sample)}) не совпадает "
                f"с числом предсказаний ({len(target_values)})."
            )
        target_col = sample.columns[-1]
        sample[target_col] = target_values
        out = sample
    else:
        out = pd.DataFrame({"index": np.arange(len(target_values)), "target": target_values})

    out_path = os.path.join(OUTPUT_DIR, "submission.csv")
    out.to_csv(out_path, index=False)
    return out_path


def save_feature_importances(model, top_n: int = 5) -> str:
    """Сохраняет топ-N важностей признаков в JSON: имя: важность"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    importances = model.get_feature_importance()
    names = model.feature_names_
    pairs = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)[:top_n]
    result = {name: float(round(value, 6)) for name, value in pairs}

    out_path = os.path.join(OUTPUT_DIR, "feature_importances.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return out_path

def save_score_density(y_proba: np.ndarray) -> str:
    """Сохраняет график плотности распределения предсказанных скоров"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        y_proba, bins=50, range=(0, 1), density=True,
        color="#1f77b4", alpha=0.5, label="Гистограмма (плотность)"
    )
    ax.set_title("Плотность распределения предсказанных скоров")
    ax.set_xlabel("вероятность фрода")
    ax.set_ylabel("Плотность")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "scores_density.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
