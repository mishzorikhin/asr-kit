# Офлайн-развёртывание ASR Kit

Комплект включает Docker-образ ASR Kit с CUDA-зависимостями, модель
`bond005/whisper-podlodka-turbo-ct2` и pipeline pyannote для диаризации.
После распаковки интернет, Docker pull, Docker build и Hugging Face не нужны.

Требования целевой машины: Docker Compose v2, NVIDIA GPU, NVIDIA Container
Toolkit и драйвер, совместимый с CUDA 12.8. Комплект предназначен для x86_64.

```bash
tar -xzf asr-kit-offline-*.tar.gz
cd asr-kit-offline-*
./install-offline.sh
```

Установщик проверит контрольные суммы, загрузит образ в Docker и запустит API.
Настройки порта и inference при необходимости задаются в `.env`.

Проверка:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

Исходный код, из которого собран комплект, находится в `source/`. В архив не
включены `.env`, пользовательские аудиозаписи, Git-метаданные и Docker volumes.
