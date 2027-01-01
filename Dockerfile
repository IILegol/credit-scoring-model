FROM python:3.12-slim-bookworm

# Настройки Python и вычислительных библиотек
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# Рабочий каталог приложения
WORKDIR /app

# Установка зависимостей для прогнозирования
COPY requirements-api.txt .

RUN python -m pip install --prefer-binary -r requirements-api.txt \
    && python -m pip check

# Создание пользователя для запуска сервиса
RUN groupadd --gid 10001 scoring \
    && useradd --uid 10001 --gid scoring \
    --no-create-home scoring

# Исходный код приложения
COPY src/__init__.py src/

COPY src/api/__init__.py src/api/
COPY src/api/app.py src/api/

COPY src/features/__init__.py src/features/
COPY src/features/build_features.py src/features/

COPY src/models/__init__.py src/models/
COPY src/models/predict.py src/models/

# Обученная модель и выбранный порог классификации
COPY models/selection/pipeline.joblib models/selection/pipeline.joblib
COPY models/threshold.json models/threshold.json

# Запуск от непривилегированного пользователя
USER scoring

EXPOSE 8000

# Проверка доступности API
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"

# Запуск сервера
CMD ["python", "-m", "uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
