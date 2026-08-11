# GigaAM-v3 — тестовый сервис


## Перед запуском

1. Проверьте версию драйвера NVIDIA: `nvidia-smi`. Базовый образ
   `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` требует драйвер,
   поддерживающий CUDA 12.6 (обычно >=560.x). Если драйвер старее —
   замените тег образа в `Dockerfile` на более раннюю связку CUDA.
2. В `.env` и впишите свой `HF_TOKEN`
   (нужен доступ к `pyannote/segmentation-3.0`, условия должны быть приняты
   на huggingface.co).

## Запуск

Создать каталог для кэша модели:

```bash
mkdir -p models
```

Собрать Docker image и запустить сервис:

```bash
# впишите HF_TOKEN в .env
docker compose up --build
```

Посмотреть логи:

```bash
docker compose logs -f
```

Сервис поднимется на `http://localhost:8800`.

## Проверка состояния

Проверить health endpoint:

```bash
curl http://localhost:8800/health
```

## Распознавание аудио

Для тестирования можно отправить WAV-файл:

```bash
curl -X POST -F "file=@example.wav" \
  http://localhost:8800/transcribe | jq
```

## Известные риски / на что смотреть при первом запуске

- **fp16/autocast на длинных сегментах.** В GigaAM-v3 autocast вокруг
  `transcribe_longform` давал деградацию до мусорных unk-токенов на
  сегментах ~19+ секунд. В этом app.py autocast намеренно не используется.
  Если захотите поэкспериментировать с ускорением через autocast — сначала
  прогоните на файле подлиннее (>15 сек), а не только на коротком примере.
