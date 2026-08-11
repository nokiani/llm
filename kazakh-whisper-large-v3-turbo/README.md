# Kazakh Whisper Large-v3 Turbo — тестовый сервис

REST API для распознавания речи на казахском языке на базе модели:

`shyngys879/kazakh-whisper-large-v3-turbo`

Сервис работает через FastAPI и Hugging Face Transformers.

Модель автоматически загружается из Hugging Face при первом запуске и кэшируется в локальном каталоге `./models`.

## Возможности

- распознавание казахской речи;
- работа на NVIDIA GPU через CUDA;
- FP16 на GPU;
- автоматическая загрузка модели из Hugging Face;
- кэширование модели между перезапусками контейнера;
- REST API;
- поддержка временных меток сегментов;
- endpoint `/health` для проверки состояния сервиса.

## Структура проекта

```text
kazakh-whisper-api/
├── app.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── models/
```

Каталог `models/` создаётся на хосте и используется для хранения кэша Hugging Face.

## Перед запуском

### 1. Проверить NVIDIA

На сервере должна быть установлена NVIDIA GPU и Docker с поддержкой NVIDIA Container Runtime.

Проверить GPU:

```bash
nvidia-smi
```

Проверить Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu24.04 nvidia-smi
```

Если эта команда успешно показывает GPU, Docker может передавать GPU контейнеру.

### 2. Hugging Face

Модель:

```text
shyngys879/kazakh-whisper-large-v3-turbo
```

При первом запуске Transformers скачает необходимые файлы модели из Hugging Face.

Если в вашей инфраструктуре доступ к Hugging Face осуществляется через proxy или требуется авторизация, настройте это отдельно через переменные окружения.

Для публичной модели `HF_TOKEN` обычно не требуется.

## Запуск

Создать каталог для кэша модели:

```bash
mkdir -p models
```

Собрать Docker image:

```bash
docker compose build
```

Запустить сервис:

```bash
docker compose up -d
```

Посмотреть логи:

```bash
docker compose logs -f
```

При первом запуске в логах будет видно загрузку модели:

```text
Loading model: shyngys879/kazakh-whisper-large-v3-turbo
Loading weights: 100%|██████████| ...
Model loaded
```

После успешной загрузки сервис начинает принимать запросы.

## Проверка состояния

Проверить health endpoint:

```bash
curl http://localhost:8802/health
```

Пример ответа:

```json
{
  "status": "ok",
  "model": "shyngys879/kazakh-whisper-large-v3-turbo",
  "cuda": true,
  "device": "cuda"
}
```

## Распознавание аудио

Для тестирования можно отправить WAV-файл:

```bash
curl -X POST -F "file=@example.wav" \
  http://localhost:8802/transcribe | jq
```

Также можно отправлять другие аудиоформаты, поддерживаемые установленным FFmpeg.

Пример ответа:

```json
{
  "text": "сәлем әлем",
  "segments": [
    {
      "start": 0.0,
      "end": 1.86,
      "text": "сәлем"
    },
    {
      "start": 1.86,
      "end": 3.12,
      "text": "әлем"
    }
  ],
  "model": "shyngys879/kazakh-whisper-large-v3-turbo",
  "processing_time_sec": 0.84
}
```

## API

### GET `/health`

Проверяет состояние сервиса.

```http
GET /health
```

Возвращает:

- статус сервиса;
- имя модели;
- наличие CUDA;
- используемое устройство.

### POST `/transcribe`

Распознаёт загруженный аудиофайл.

```http
POST /transcribe
Content-Type: multipart/form-data
```

Параметр:

```text
file
```

Пример:

```bash
curl \
  -X POST \
  -F "file=@example.wav" \
  http://localhost:8802/transcribe
```

Ответ содержит:

```text
text
segments
model
processing_time_sec
```

## CUDA

При наличии GPU сервис автоматически использует CUDA:

```python
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

На GPU используется:

```text
torch.float16
```

На CPU:

```text
torch.float32
```

Проверить использование GPU можно по логам:

```bash
docker exec whisper-kz nvidia-smi
```

## Кэш модели

В Docker Compose используется volume:

```yaml
volumes:
  - ./models:/models
```

В контейнере:

```text
HF_HOME=/models
```

Поэтому после первого скачивания модель сохраняется на хосте:

```text
./models/
```

При пересоздании контейнера модель повторно скачиваться не должна.

Чтобы полностью удалить кэш модели:

```bash
docker compose down
rm -rf ./models/*
```

После следующего запуска модель будет скачана заново.

## Предупреждения Transformers

При запуске могут появляться предупреждения вида:

```text
torch_dtype is deprecated! Use dtype instead!
```

Это предупреждение о новом API Transformers и не является ошибкой.

Также возможны сообщения:

```text
A custom logits processor ...
```

и:

```text
Ignoring clean_up_tokenization_spaces=True for BPE tokenizer WhisperTokenizer
```

Если endpoint `/transcribe` возвращает:

```text
200 OK
```

эти сообщения не означают ошибку распознавания.

## Производительность

Основные параметры, влияющие на скорость:

- GPU;
- объём VRAM;
- длина аудиофайла;
- формат аудио;
- параметры генерации Whisper;
- использование FP16.

Время обработки возвращается в каждом ответе:

```json
{
  "processing_time_sec": 0.84
}
```

Это позволяет сравнивать производительность на одинаковых аудиофайлах.

Для корректного сравнения рекомендуется использовать один и тот же набор тестовых файлов.

## Остановка

```bash
docker compose down
```

Остановка без удаления кэша модели:

```bash
docker compose down
```

Кэш находится отдельно в:

```text
./models/
```

и не удаляется при `docker compose down`.

## Полная пересборка

Если изменились `Dockerfile`, `requirements.txt` или код:

```bash
docker compose down
docker compose build --no-cache
docker compose up -d
```

Просмотр логов:

```bash
docker compose logs -f whisper-kz
```

## Типичные проблемы

### `python-multipart is not installed`

FastAPI использует `UploadFile` и `File`, поэтому требуется пакет:

```text
python-multipart
```

Он должен присутствовать в `requirements.txt`:

```text
python-multipart
```

После добавления необходимо пересобрать image:

```bash
docker compose build --no-cache
docker compose up -d
```

### Контейнер постоянно перезапускается

Проверить:

```bash
docker compose ps
```

и:

```bash
docker compose logs --tail=200 whisper-kz
```

### GPU не определяется

Проверить на хосте:

```bash
nvidia-smi
```

Затем:

```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu24.04 nvidia-smi
```

Если второй тест не работает, проблема находится не в приложении Whisper, а в настройке NVIDIA Container Toolkit / Docker.

### Модель скачивается при каждом запуске

Проверить наличие каталога:

```bash
ls -lah ./models
```

и volume в `docker-compose.yml`:

```yaml
volumes:
  - ./models:/models
```

Также проверить:

```bash
docker exec whisper-kz env | grep HF
```

Должно быть:

```text
HF_HOME=/models
```

## Текущий статус

Сервис успешно:

- загружает `shyngys879/kazakh-whisper-large-v3-turbo`;
- работает на GPU;
- отвечает на `/health`;
- принимает `/transcribe`;
- возвращает HTTP `200 OK` при успешном распознавании.

Пример успешного запроса:

```text
POST /transcribe HTTP/1.1" 200 OK
```