# IHC WSI

Веб-система для загрузки и просмотра whole slide images (WSI), выделения областей интереса (ROI) и, в дальнейшем, автоматического анализа ИГХ-окраски рака молочной железы по маркерам **ER, PR, HER2 и Ki-67**.

Сейчас реализовано: загрузка WSI, регистрация слайдов с диска сервера, просмотр с масштабированием, рисование и редактирование ROI (прямоугольник, полигон) с сохранением в координатах level 0.

## Стек

| Часть | Технологии |
|---|---|
| Backend | Python 3.13, FastAPI, SQLAlchemy 2, OpenSlide |
| База данных | PostgreSQL 17 (в Docker); SQLite при локальной разработке |
| Frontend | React 18, TypeScript, Vite; в Docker раздаётся nginx |
| Просмотр WSI | OpenSeadragon (тайлы Deep Zoom) |
| ROI | Annotorious 3 (`@annotorious/openseadragon`) |

## Запуск в Docker

Нужен Docker Desktop. Из корня репозитория:

```powershell
docker compose up -d --build
```

Откройте http://localhost:8088. Документация API: http://localhost:8088/api/docs.

| Сервис | Что делает |
|---|---|
| `frontend` | nginx: собранный фронт и прокси `/api` → `backend:8000`. Без лимита размера и без буферизации загрузок |
| `backend` | FastAPI + OpenSlide. `data/` смонтирована только для чтения как библиотека слайдов |
| `db` | PostgreSQL 17 |

Данные хранятся в томах Docker: `pgdata` (база) и `storage` (загруженные слайды и превью). Они переживают `docker compose down` и пересборку. Удаляет их только `docker compose down -v`.

Переменные для compose (можно положить в `.env` рядом с `compose.yaml`):

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `IHC_PORT` | `8088` | Порт на хосте |
| `IHC_DATA_DIR` | `./data` | Папка со слайдами, которая монтируется как библиотека |
| `POSTGRES_PASSWORD` | `ihc` | Пароль базы |

Полезные команды:

```powershell
docker compose logs -f backend
```

```powershell
docker compose down
```

После изменения кода: `docker compose up -d --build`.

## Локальная разработка без Docker

Backend (из корня репозитория):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
.venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000 --reload
```

Frontend:

```powershell
npm --prefix frontend install
npm --prefix frontend run dev
```

Откройте http://localhost:5173. Vite проксирует `/api` на `http://127.0.0.1:8000`. Документация API: http://localhost:8000/api/docs. Без `IHC_DATABASE_URL` используется SQLite в `storage/app.db`: это отдельная база, не та, что в Docker.

Тесты:

```powershell
cd backend; ..\.venv\Scripts\python -m pytest
```

```powershell
npm --prefix frontend test
```

## Настройки

Переменные окружения с префиксом `IHC_` (или файл `.env` в папке запуска):

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `IHC_STORAGE_DIR` | `storage/` | Загруженные слайды, превью, SQLite |
| `IHC_LIBRARY_DIR` | `data/` | Слайды на сервере, которые можно добавить без загрузки |
| `IHC_DATABASE_URL` | SQLite в `storage/app.db` | Например `postgresql+psycopg://ihc:ihc@localhost:5432/ihc` (нужен `psycopg[binary]`) |
| `IHC_MAX_UPLOAD_BYTES` | 20 ГБ | Ограничение размера загрузки |
| `IHC_SLIDE_CACHE_SIZE` | 16 | Сколько слайдов держать открытыми |

## Как добавить слайд

- **Загрузка.** SVS, TIFF, NDPI, SCN, BIF и другие однофайловые форматы загружаются как есть. Файл передаётся телом запроса и пишется на диск потоком, без буферизации в памяти.
- **MRXS (3DHISTECH)** состоит из файла `.mrxs` и папки с `.dat`. Его загружают zip-архивом с обоими элементами или регистрируют из библиотеки сервера.
- **Библиотека сервера.** Кнопка «Из библиотеки сервера» показывает слайды из `IHC_LIBRARY_DIR` (по умолчанию `data/`, например HER2match). Файл не копируется. При удалении слайда из системы исходный файл остаётся.

## Координаты ROI

ROI хранятся как GeoJSON-подобный полигон `{"type": "Polygon", "coordinates": [[[x, y], ...]]}` в **пикселях level 0** исходного WSI.

Deep Zoom строится только по области сканирования (`limit_bounds=True`), поэтому координаты просмотрщика сдвинуты:

```
level0_x = viewer_x + viewer_offset_x
level0_y = viewer_y + viewer_offset_y
```

Масштаб 1:1: верхний уровень Deep Zoom совпадает с level 0. Сдвиг хранится у слайда (`viewer_offset_x/y`), перевод выполняется в [frontend/src/coords.ts](frontend/src/coords.ts). Для HER2match сдвиг большой (например, 16384 × 41472 у слайда 001), без него ROI сохранялись бы со смещением.

Прямоугольник сохраняется как 4 угла и может быть повёрнут. Если фигура выходит за изображение, точки обрезаются по краю, и обрезанный прямоугольник сохраняется как полигон. При изменении геометрии `version` ROI увеличивается: задание анализа будет фиксировать снимок ROI вместе с версией.

## API

| Метод | Путь | Описание |
|---|---|---|
| `GET` | `/api/slides` | Список слайдов |
| `POST` | `/api/slides?filename=…` | Загрузка (тело — файл, `application/octet-stream`) |
| `GET` | `/api/library` | Слайды в библиотеке сервера |
| `POST` | `/api/slides/import` | Регистрация из библиотеки: `{"path": "HER2match/raw/IHC/001.mrxs"}` |
| `GET` / `DELETE` | `/api/slides/{id}` | Метаданные / удаление |
| `GET` | `/api/slides/{id}/thumbnail.jpg` | Превью |
| `GET` | `/api/slides/{id}/image.dzi` | Описание Deep Zoom |
| `GET` | `/api/slides/{id}/image_files/{level}/{col}_{row}.jpeg` | Тайл |
| `GET` / `POST` | `/api/slides/{id}/rois` | Список / создание ROI |
| `PUT` / `DELETE` | `/api/rois/{id}` | Изменение / удаление ROI |

## Структура

```
backend/
  app/
    main.py          приложение FastAPI
    config.py        настройки (IHC_*)
    db.py, models.py SQLAlchemy: Slide, Roi
    schemas.py       Pydantic-схемы API
    wsi.py           OpenSlide: открытие, кэш, превью, тайлы
    geometry.py      площадь, bbox, проверка границ
    routers/         slides.py, rois.py
  tests/
frontend/
  src/
    api.ts           клиент API, загрузка с прогрессом
    coords.ts        перевод координат просмотрщика <-> level 0
    components/      SlideList, SlideViewer
compose.yaml         Docker: db, backend, frontend
data/                датасет (не в git)
storage/             загрузки, превью, SQLite (не в git)
```

## Дальше

1. Миграции Alembic (сейчас таблицы создаются при старте).
2. Задания анализа: Celery + Redis, снимок ROI, отдельные очереди CPU/GPU.
3. Чтение ROI по патчам и ML-pipeline для HER2, затем ER, PR, Ki-67.
4. Слои результатов поверх слайда (тепловые карты, детекции).
5. Докачка больших загрузок (tus) и пользователи.
