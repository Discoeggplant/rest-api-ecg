"""signal_processor.py — заглушка (каркас). Реализация — в следующем коммите."""
import numpy as np


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    return raw_data.copy()


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    return []


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    return {
        "mean_amplitude": float(np.mean(filtered_data)),
        "std_amplitude": float(np.std(filtered_data)),
    }


def process_biosignal(raw_signal_list: list, fs: float = 500.0, **kwargs) -> dict:
    raw_np = np.array(raw_signal_list, dtype=float)
    filtered_np = filter_signal(raw_np, fs)
    events = detect_events(filtered_np, fs)
    features = extract_features(filtered_np, events, fs)
    return {
        "raw_signal": raw_np.tolist(),
        "filtered_signal": filtered_np.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }
