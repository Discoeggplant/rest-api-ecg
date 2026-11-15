"""
app.py — точка входа веб-сервера (FastAPI).

Здесь только веб-слой: маршруты, валидация входных данных и формирование
JSON-ответа. Вся математика находится в signal_processor.py.
"""
import re
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import config
from signal_processor import process_biosignal

app = FastAPI(
    title="Universal Bio-Signal Processing Server",
    description=(
        "REST API для фильтрации и извлечения параметров физиологических "
        "сигналов. Вариант 5 (ЭКГ): полосовой фильтр Баттерворта 0.5–150 Гц, "
        "детекция R- и P-пиков, интервал P-R и коэффициент P/R."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Единый формат ошибок: {"status": "error", "detail": "..."}
# ---------------------------------------------------------------------------
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "detail": exc.detail},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"status": "error", "detail": str(exc.errors())},
    )


# ---------------------------------------------------------------------------
# Вспомогательные функции веб-слоя
# ---------------------------------------------------------------------------
def parse_signal_text(text: str) -> List[float]:
    """Преобразует текст файла в список отсчётов.

    Поддерживается один отсчёт на строку. Если в строке несколько столбцов
    (разделители: пробел, табуляция, запятая, «;»), берётся первый столбец.
    Пустые строки и строки-комментарии (#) пропускаются.
    """
    values: List[float] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        first = re.split(r"[\s,;]+", line)[0].replace(",", ".")
        try:
            values.append(float(first))
        except ValueError:
            raise ValueError(f"строка {line_no}: «{first}» не является числом")
    return values


# ---------------------------------------------------------------------------
# Маршруты
# ---------------------------------------------------------------------------
@app.get("/health", summary="Проверка работоспособности сервера")
async def health():
    return {"status": "success", "message": "server is running"}


@app.post("/analyze", summary="Обработать загруженный файл сигнала")
async def analyze_signal(
    file: UploadFile = File(
        ...,
        description="Файл .txt или .csv с отсчетами сигнала (одно число на строку)",
    ),
    fs: float = Query(
        config.DEFAULT_FS, description="Частота дискретизации сигнала в Гц"
    ),
    low_hz: Optional[float] = Query(
        None, description="Нижняя частота среза фильтра, Гц (по умолчанию из config.py)"
    ),
    high_hz: Optional[float] = Query(
        None, description="Верхняя частота среза фильтра, Гц (по умолчанию из config.py)"
    ),
    order: Optional[int] = Query(
        None, ge=1, le=10, description="Порядок фильтра Баттерворта (по умолчанию из config.py)"
    ),
):
    # Валидация расширения файла
    if not file.filename or not file.filename.lower().endswith(config.ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail="Неверный формат файла. Разрешены только .txt и .csv",
        )

    # Валидация частоты дискретизации
    if not (config.MIN_FS <= fs <= config.MAX_FS):
        raise HTTPException(
            status_code=400,
            detail=f"fs должна быть в диапазоне {config.MIN_FS}–{config.MAX_FS} Гц",
        )

    try:
        # Чтение файла
        contents = await file.read()
        if len(contents) > config.MAX_UPLOAD_BYTES:
            raise ValueError("файл слишком большой")
        # utf-8-sig — на случай BOM в файлах, сохранённых из Windows
        raw_signal = parse_signal_text(contents.decode("utf-8-sig"))
        if not raw_signal:
            raise ValueError("Файл пуст или не содержит числовых данных")
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Ошибка при парсинге файла: {str(e)}"
        )

    # Необязательные параметры фильтра передаются только если заданы
    filter_kwargs = {
        k: v
        for k, v in (("low_hz", low_hz), ("high_hz", high_hz), ("order", order))
        if v is not None
    }

    # Запуск конвейера обработки биосигналов
    try:
        analysis_result = process_biosignal(raw_signal, fs=fs, **filter_kwargs)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Ошибка обработки сигнала: {str(e)}")

    return {"status": "success", "fs": fs, **analysis_result}


if __name__ == "__main__":
    uvicorn.run("app:app", host=config.SERVER_HOST, port=config.SERVER_PORT, reload=True)
