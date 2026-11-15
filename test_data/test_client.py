"""
test_client.py — клиент для автоматического тестирования API и визуализации.

Отправляет POST-запрос с файлом сигнала на локальный сервер, проверяет
структуру JSON-ответа и строит два графика: исходный сигнал и очищенный
сигнал с метками R- и P-пиков (вариант 5).

Запуск (сервер должен быть запущен: python app.py):
    python test_data/test_client.py
    python test_data/test_client.py --fs 500 --file test_data/raw_signal.txt --no-show
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
DEFAULT_URL = "http://127.0.0.1:8000/analyze"
DEFAULT_FILE = HERE / "raw_signal.txt"
DEFAULT_FS = 500.0
REQUIRED_KEYS = ("status", "fs", "raw_signal", "filtered_signal",
                 "detected_events", "calculated_features")


def request_analysis(url: str, path: Path, fs: float) -> dict:
    """Отправляет файл на сервер и возвращает JSON-ответ."""
    with open(path, "rb") as f:
        response = requests.post(
            url,
            params={"fs": fs},
            files={"file": (path.name, f, "text/plain")},
            timeout=60,
        )
    response.raise_for_status()
    return response.json()


def check_response(data: dict) -> list:
    """Проверяет структуру ответа. Возвращает список найденных проблем."""
    problems = []
    for key in REQUIRED_KEYS:
        if key not in data:
            problems.append(f"в ответе нет поля «{key}»")
    if problems:
        return problems
    if data["status"] != "success":
        problems.append(f"status = {data['status']!r}, ожидалось 'success'")
    if len(data["raw_signal"]) != len(data["filtered_signal"]):
        problems.append("длины raw_signal и filtered_signal не совпадают")
    if not data["detected_events"]:
        problems.append("не обнаружено ни одного R-пика")
    feats = data["calculated_features"]
    for key in ("mean_pr_interval_ms", "p_r_ratio"):
        if feats.get(key) is None:
            problems.append(f"признак «{key}» не рассчитан")
    return problems


def plot_result(data: dict, save_to: Path, show: bool = True) -> None:
    """Строит графики: исходный сигнал и очищенный сигнал с метками событий."""
    fs = data["fs"]
    raw = np.asarray(data["raw_signal"])
    filt = np.asarray(data["filtered_signal"])
    t = np.arange(len(raw)) / fs
    events = data["detected_events"]
    r_idx = np.array([e[0] for e in events], dtype=int)
    p_idx = np.array([e[1] for e in events if e[1] is not None], dtype=int)

    feats = data["calculated_features"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax1.plot(t, raw, color="gray", linewidth=0.8)
    ax1.set_title("Исходный сигнал")
    ax1.set_ylabel("Амплитуда, у.е.")
    ax1.grid(alpha=0.3)

    ax2.plot(t, filt, color="tab:blue", linewidth=0.8, label="Фильтрованный сигнал")
    ax2.plot(t[r_idx], filt[r_idx], "rv", label=f"R-пики ({len(r_idx)})")
    ax2.plot(t[p_idx], filt[p_idx], "go", markersize=4, label=f"P-пики ({len(p_idx)})")
    pr = feats.get("mean_pr_interval_ms")
    ratio = feats.get("p_r_ratio")
    title = "Очищенный сигнал (Баттерворт 0.5–150 Гц) с метками событий"
    if pr is not None and ratio is not None:
        title += f"  |  P-R = {pr:.1f} мс,  P/R = {ratio:.3f}"
    ax2.set_title(title)
    ax2.set_xlabel("Время, с")
    ax2.set_ylabel("Амплитуда, у.е.")
    ax2.set_ylim(top=float(np.max(filt)) * 1.35)  # место под легенду
    ax2.legend(loc="upper right", ncol=3)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_to, dpi=120)
    print(f"График сохранён: {save_to}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Тестовый клиент биосигнального API")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--fs", type=float, default=DEFAULT_FS)
    parser.add_argument("--no-show", action="store_true",
                        help="не открывать окно с графиком, только сохранить PNG")
    args = parser.parse_args()

    try:
        data = request_analysis(args.url, args.file, args.fs)
    except requests.exceptions.ConnectionError:
        print("Не удалось подключиться к серверу. Запустите его командой: python app.py")
        return 2
    except requests.exceptions.HTTPError as e:
        print(f"Сервер вернул ошибку: {e.response.status_code} {e.response.text}")
        return 2

    problems = check_response(data)
    print("Признаки:")
    for k, v in data["calculated_features"].items():
        print(f"  {k}: {v}")
    if problems:
        print("ПРОВЕРКА НЕ ПРОЙДЕНА:")
        for p in problems:
            print(" -", p)
        return 1
    print("Проверка структуры ответа пройдена.")

    plot_result(data, HERE / "result_plot.png", show=not args.no_show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
