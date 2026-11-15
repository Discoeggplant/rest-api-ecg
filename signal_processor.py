"""
signal_processor.py — ядро обработки ЭКГ (вариант 5).

Содержит только «чистые» функции вычислений (NumPy / SciPy). Импорт веб-
фреймворков (FastAPI / Flask) в этом файле запрещён.

Вариант 5:
  * фильтрация: полосовой фильтр Баттерворта 0.5–150 Гц;
  * события: индексы R-пиков и связанных с ними предшествующих P-пиков
    (максимум в окне -250..-100 мс относительно R);
  * признаки: средняя длительность интервала P-R (мс) и коэффициент P/R
    (отношение средних амплитуд P- и R-зубцов).
"""
from typing import List, Optional

import numpy as np
from scipy import signal as sp_signal

import config


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def _butter_bandpass_sos(low_hz: float, high_hz: float, fs: float, order: int) -> np.ndarray:
    """Коэффициенты полосового фильтра Баттерворта в виде секций второго порядка.

    Если верхняя частота среза >= частоты Найквиста, она ограничивается
    значением NYQUIST_MARGIN * fs / 2.
    """
    nyq = fs / 2.0
    if low_hz <= 0:
        raise ValueError("нижняя частота среза должна быть > 0 Гц")
    if low_hz >= nyq:
        raise ValueError(
            f"нижняя частота среза ({low_hz} Гц) должна быть меньше частоты Найквиста ({nyq} Гц)"
        )
    high = high_hz
    if high >= nyq:
        high = config.NYQUIST_MARGIN * nyq
    if high <= low_hz:
        raise ValueError("верхняя частота среза должна быть больше нижней")
    return sp_signal.butter(order, [low_hz, high], btype="bandpass", fs=fs, output="sos")


def _apply_sos(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Нуль-фазовая фильтрация (sosfiltfilt); для коротких сигналов — прямая."""
    # sosfiltfilt требует длину сигнала > padlen
    padlen = 3 * (2 * len(sos) + 1)
    if len(x) > padlen:
        return sp_signal.sosfiltfilt(sos, x)
    return sp_signal.sosfilt(sos, x)


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    """Скользящее среднее с центрированным окном (без сдвига по фазе)."""
    width = max(int(width), 1)
    if width == 1:
        return x.copy()
    kernel = np.ones(width) / width
    return np.convolve(x, kernel, mode="same")


# ---------------------------------------------------------------------------
# 1. Фильтрация
# ---------------------------------------------------------------------------
def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Полосовой фильтр Баттерворта (вариант 5: 0.5–150 Гц).

    Фильтрация нуль-фазовая (прямой + обратный проход), поэтому положения
    зубцов во времени не искажаются — это важно для измерения интервала P-R.

    kwargs: low_hz, high_hz, order — переопределяют значения из config.py.
    """
    low_hz = kwargs.get("low_hz", config.FILTER_LOW_CUTOFF_HZ)
    high_hz = kwargs.get("high_hz", config.FILTER_HIGH_CUTOFF_HZ)
    order = kwargs.get("order", config.FILTER_ORDER)

    x = np.asarray(raw_data, dtype=float)
    if x.size < 2:
        raise ValueError("слишком мало отсчётов для фильтрации")
    if not np.all(np.isfinite(x)):
        raise ValueError("сигнал содержит NaN или бесконечные значения")

    sos = _butter_bandpass_sos(low_hz, high_hz, fs, order)
    return _apply_sos(sos, x)


# ---------------------------------------------------------------------------
# 2. Локализация R- и P-пиков
# ---------------------------------------------------------------------------
def _detect_r_peaks(filtered_data: np.ndarray, fs: float) -> np.ndarray:
    """Индексы R-пиков.

    Алгоритм (в духе Пана—Томпкинса):
      1. выделение энергии QRS полосовым фильтром 5–15 Гц;
      2. первая разность → возведение в квадрат → интегрирование окном
         QRS_INTEGRATION_WINDOW_S;
      3. поиск максимумов огибающей по порогу и с учётом рефрактерного периода;
      4. уточнение положения R как максимума отфильтрованного сигнала в узком
         окне вокруг найденного максимума огибающей.
    """
    n = len(filtered_data)
    nyq = fs / 2.0
    high = min(config.QRS_BAND_HIGH_HZ, config.NYQUIST_MARGIN * nyq)
    if config.QRS_BAND_LOW_HZ >= high or n < 10:
        return np.array([], dtype=int)

    sos = _butter_bandpass_sos(config.QRS_BAND_LOW_HZ, high, fs, config.QRS_BAND_ORDER)
    qrs_band = _apply_sos(sos, filtered_data)

    diff = np.diff(qrs_band, prepend=qrs_band[0])
    energy = _moving_average(diff ** 2, round(config.QRS_INTEGRATION_WINDOW_S * fs))

    top = np.percentile(energy, config.R_THRESHOLD_PERCENTILE)
    if top <= 0:
        return np.array([], dtype=int)
    threshold = config.R_THRESHOLD_RATIO * top

    candidates, _ = sp_signal.find_peaks(
        energy,
        height=threshold,
        distance=max(int(config.R_MIN_DISTANCE_S * fs), 1),
    )

    half = max(int(round(config.R_REFINE_HALF_WINDOW_S * fs)), 1)
    peaks: List[int] = []
    for c in candidates:
        lo, hi = max(c - half, 0), min(c + half + 1, n)
        r = lo + int(np.argmax(filtered_data[lo:hi]))
        # защита от дублей после уточнения
        if peaks and r - peaks[-1] < int(config.R_MIN_DISTANCE_S * fs):
            if filtered_data[r] > filtered_data[peaks[-1]]:
                peaks[-1] = r
            continue
        peaks.append(r)
    return np.array(peaks, dtype=int)


def _find_p_peak(
    smoothed: np.ndarray, r_idx: int, prev_r_idx: Optional[int], fs: float
) -> Optional[int]:
    """Индекс P-пика для данного R-пика или None, если P не найден.

    P — максимум сигнала в окне [R - 250 мс, R - 100 мс]. Если максимум лежит
    на границе окна (т.е. локального пика нет — сигнал монотонно растёт или
    падает), P считается не обнаруженным. Если окно захватывает предыдущий
    R-пик, P также не ищется (слишком высокий ритм).
    """
    start = r_idx + int(round(config.P_WINDOW_START_MS * fs / 1000.0))
    end = r_idx + int(round(config.P_WINDOW_END_MS * fs / 1000.0))
    if start < 0 or end <= start + 2:
        return None
    if prev_r_idx is not None and prev_r_idx >= start:
        return None
    segment = smoothed[start : end + 1]
    k = int(np.argmax(segment))
    if k == 0 or k == len(segment) - 1:
        return None
    return start + k


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    """Локализация R-пиков и предшествующих им P-пиков.

    Возвращает список пар [r_index, p_index], где индексы — номера отсчётов.
    Если P-пик для данного R найти не удалось, p_index = None (null в JSON).
    """
    x = np.asarray(filtered_data, dtype=float)
    r_peaks = _detect_r_peaks(x, fs)

    # Сглаживание используется только для устойчивого поиска положения P
    smoothed = _moving_average(x, round(config.P_SEARCH_SMOOTH_MS * fs / 1000.0))

    events: list = []
    prev: Optional[int] = None
    for r in r_peaks:
        p = _find_p_peak(smoothed, int(r), prev, fs)
        events.append([int(r), None if p is None else int(p)])
        prev = int(r)
    return events


# ---------------------------------------------------------------------------
# 3. Признаки
# ---------------------------------------------------------------------------
def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    """Расчёт признаков варианта 5.

    * mean_pr_interval_ms — средняя длительность интервала P-R (от пика P до
      пика R), мс;
    * p_r_ratio — отношение средней амплитуды P-зубца к средней амплитуде
      R-зубца (амплитуды берутся из отфильтрованного сигнала; изолиния после
      ФВЧ 0.5 Гц близка к нулю).
    Дополнительно: статистика сигнала, число пиков и средняя ЧСС.
    """
    x = np.asarray(filtered_data, dtype=float)
    features = {
        "mean_amplitude": float(np.mean(x)),
        "std_amplitude": float(np.std(x)),
        "n_r_peaks": 0,
        "n_pr_pairs": 0,
        "mean_heart_rate_bpm": None,
        "mean_pr_interval_ms": None,
        "mean_p_amplitude": None,
        "mean_r_amplitude": None,
        "p_r_ratio": None,
    }
    if not event_indices:
        return features

    r_all = np.array([e[0] for e in event_indices], dtype=int)
    features["n_r_peaks"] = int(len(r_all))
    features["mean_r_amplitude"] = float(np.mean(x[r_all]))

    if len(r_all) >= 2:
        mean_rr_s = float(np.mean(np.diff(r_all))) / fs
        features["mean_heart_rate_bpm"] = 60.0 / mean_rr_s

    pairs = [(e[0], e[1]) for e in event_indices if e[1] is not None]
    features["n_pr_pairs"] = len(pairs)
    if pairs:
        r_idx = np.array([p[0] for p in pairs], dtype=int)
        p_idx = np.array([p[1] for p in pairs], dtype=int)
        features["mean_pr_interval_ms"] = float(np.mean(r_idx - p_idx)) * 1000.0 / fs
        mean_p = float(np.mean(x[p_idx]))
        mean_r = float(np.mean(x[r_idx]))
        features["mean_p_amplitude"] = mean_p
        if abs(mean_r) > 1e-12:
            features["p_r_ratio"] = mean_p / mean_r
    return features


# ---------------------------------------------------------------------------
# Конвейер
# ---------------------------------------------------------------------------
def process_biosignal(raw_signal_list: list, fs: float = config.DEFAULT_FS, **kwargs) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)

    # Этап 1: Очистка от шумов
    filtered_np = filter_signal(raw_np, fs, **kwargs)

    # Этап 2: Поиск событий / паттернов
    events = detect_events(filtered_np, fs)

    # Этап 3: Расчет признаков
    features = extract_features(filtered_np, events, fs)

    return {
        "raw_signal": raw_np.tolist(),
        "filtered_signal": filtered_np.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }
