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
| `IHC_HER2_CHECKPOINT` | `models/her2.pt` | Чекпоинт HER2 для воркера (`runs/<версия>/best.pt`) |
| `IHC_TUMOR_CHECKPOINT` | `models/tumor.pt` | Модель опухоли (`runs/tumor-*/best.pt`). Нет файла — HER2 считается по всей ткани |
| `IHC_TUMOR_THRESHOLD` | 0.5 | С какой вероятности патч считается опухолью |
| `IHC_HER2_MIN_SHARE` | 0.10 | Правило 10 %: доля опухолевых патчей, которой хватает для класса |
| `IHC_WORKER_DEVICE` | `auto` | `cuda` (без GPU воркер не стартует), `cpu` или `auto` |
| `IHC_WORKER_BATCH_SIZE` | 64 | Патчей за батч инференса; отмена срабатывает между батчами |
| `IHC_WORKER_POLL_SECONDS` | 2 | Как часто воркер проверяет очередь |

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

## Патчи из ROI

[backend/app/patches.py](backend/app/patches.py) превращает ROI в поток патчей для модели:

1. `plan_patches(slide, ring, PatchSpec(...))` кладёт сетку на bbox ROI (level 0) и оставляет патчи, у которых внутри полигона не меньше `min_roi_fraction` площади и не меньше `min_tissue_fraction` ткани. Ткань определяется по насыщенности миниатюры с порогом Otsu. Уровень OpenSlide выбирается по `target_mpp`: берётся самый грубый уровень, который ещё не хуже цели, и патч досэмплируется до `patch_size`. Фактический mpp лежит в `grid.plan`.
2. `iter_patches` / `iter_batches` читают патчи через `read_region` по одному. В памяти одновременно только один патч или батч, поэтому расход не зависит от размера ROI.

```python
grid = plan_patches(slide, roi_ring(roi.geometry), PatchSpec(patch_size=256, target_mpp=0.5))
for refs, batch in iter_batches(slide, grid, batch_size=64):  # batch: (n, 256, 256, 3) uint8
    ...  # refs[i].x, refs[i].y, refs[i].col, refs[i].row — координаты level 0 и ячейка сетки
```

## Подготовка датасета HER2match

Датасет: [zenodo.org/records/15797050](https://zenodo.org/records/15797050), лицензия CC BY-NC-SA 4.0. Нужны `IHC_slides.zip` (распаковать в корень репозитория, получится `IHC_slides/IHC/*.mrxs`) и `HER2match_scores.csv` (положить в `IHC_slides/`). Папка `IHC_slides/` в `.gitignore`. Если имена слайдов другие, поправьте `slide_path` в [backend/ml/configs/her2match.toml](backend/ml/configs/her2match.toml). Ткань отделяется от стекла по оптической плотности: бледная ткань без DAB на слайдах 0/1+ не теряется.

Из папки `backend`:

```powershell
..\.venv\Scripts\python -m ml prepare --config ml/configs/her2match.toml --dry-run
```

```powershell
..\.venv\Scripts\python -m ml prepare --config ml/configs/her2match.toml --workers 4
```

`--dry-run` только считает патчи. Результат пишется в `data/her2match_patches/`: `patches/<slide>/<x>_<y>.jpg`, `manifest.csv` (путь, слайд, сплит, балл, координаты, mpp), `stats.json` (слайды и патчи по сплитам и баллам) и `config.json`. Таблица сплитов сохраняется в `backend/ml/splits/her2match.csv` для коммита. Сплиты по умолчанию авторские (колонка `set`); `split_mode = "stratified"` строит свои с фиксированным seed. Всем патчам слайда присваивается его балл HER2 (weak labels). Повторный запуск с тем же конфигом даёт те же сплиты и патчи.

Без настоящих данных пайплайн можно прогнать на синтетическом датасете того же формата:

```powershell
..\.venv\Scripts\python -m ml mock --out ../data/mock_her2match
```

```powershell
..\.venv\Scripts\python -m ml prepare --config ml/configs/mock.toml --overwrite
```

## Обучение HER2 на GPU-сервере

Весь ML-пайплайн запускается в Docker-образе с PyTorch + CUDA 12.8 ([backend/Dockerfile.ml](backend/Dockerfile.ml), [compose.ml.yaml](compose.ml.yaml)). На сервере нужны только драйвер NVIDIA (≥ 570), Docker и [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). CUDA и cuDNN приходят вместе с колёсами PyTorch.

1. Склонировать репозиторий и положить датасет в корень:

   ```
   IHC_slides/
     IHC/001.mrxs, IHC/001/…   распакованный IHC_slides.zip
     HER2match_scores.csv      с той же страницы Zenodo
   ```

   Если слайды лежат в другом месте: `export IHC_SLIDES_DIR=/путь/к/IHC_slides`.

2. Запустить всё одной командой (сборка → проверка → нарезка патчей → обучение):

   ```bash
   ./scripts/ml_pipeline.sh
   ```

   Переменные: `EPOCHS`, `BATCH_SIZE`, `PREPARE_WORKERS`, `REPREPARE=1` (нарезать заново). Остальные аргументы уходят в `ml train`, например `./scripts/ml_pipeline.sh --run-name her2-baseline`.

То же по шагам:

```bash
docker compose -f compose.ml.yaml build
docker compose -f compose.ml.yaml run --rm ml check
docker compose -f compose.ml.yaml run --rm ml prepare --config ml/configs/her2match.toml --workers 8
docker compose -f compose.ml.yaml run --rm ml train --config ml/configs/train_her2.toml
docker compose -f compose.ml.yaml run --rm ml evaluate --run ../runs/<версия>
```

`ml check` проверяет GPU (включая пробное умножение на CUDA), OpenSlide, слайды и CSV и завершается с кодом 1, если чего-то не хватает. Конфиги монтируются из репозитория, поэтому их можно менять без пересборки: [ml/configs/train_her2.toml](backend/ml/configs/train_her2.toml) (бэкбон, эпохи, batch, lr, балансировка классов) и [ml/configs/her2match.toml](backend/ml/configs/her2match.toml) (патчи). По умолчанию ResNet-50 с весами ImageNet, 256 px при 0.5 мкм/px, AMP, батч 64 (~8 ГБ памяти GPU; на меньших картах `BATCH_SIZE=32`).

Результат лежит в `runs/<версия>/`: `best.pt` и `last.pt` (в чекпоинте есть классы, нормализация, размер патча и mpp, всё, что нужно для инференса), `metrics.json` (accuracy, macro-F1, QWK и матрицы ошибок по патчам и по слайдам на val и test), `history.json`, `train.log`, `predictions_<split>.csv` и `slides_<split>.csv`. Оценка слайда — argmax среднего вероятностей его патчей.

Без Docker (Linux, Python 3.12):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r backend/requirements-ml.txt
cd backend && ../.venv/bin/python -m ml check
```

Проверить пайплайн целиком без GPU и без датасета можно на синтетических данных: `python -m ml mock --out ../data/mock_her2match`, `python -m ml prepare --config ml/configs/mock.toml --overwrite` и `python -m ml train --config ml/configs/train_mock.toml`.

## Анализ ROI (HER2)

Задание анализа создаётся на ROI: `POST /api/rois/{id}/analyses`. Геометрия и версия ROI копируются в задание, поэтому дальнейшие правки ROI на него не влияют. Очередь хранится в базе. Её разбирает воркер (`python -m ml worker`): он один раз загружает модели, нарезает ROI патчами с теми же размером и mpp, что при обучении, и прогоняет их батчами. После каждого батча воркер обновляет `patches_done` / `patches_total` и проверяет, не запросили ли отмену.

Каждый патч проходит через модель HER2 и, если есть `models/tumor.pt`, через модель опухоли на той же сетке. Обе модели должны быть обучены на одинаковых патчах (256 px при 0.5 мкм/px), иначе воркер не стартует. Балл ROI считается по правилу ASCO/CAP «больше 10 % опухоли» ([ml/scoring.py](backend/ml/scoring.py)):

1. Учитываются только патчи, где P(опухоль) ≥ 0.5.
2. Каждый патч относится к своему самому вероятному классу.
3. Балл — старший класс k, для которого патчей класса k и выше больше 10 %. Например, 80 % «0» и 20 % «3+» дают 3+, хотя в среднем модель за «0».

Без модели опухоли учитываются все патчи ткани. Если модель опухоли не нашла опухоль в ROI, балл тоже считается по всей ткани, и результат это помечает (`basis = "no_tumor"`). Итог: балл, доли патчей по классам, средние вероятности, число патчей ткани и опухолевых, версии обеих моделей и карта предсказаний. Результаты, посчитанные до правила 10 %, остались как были: argmax среднего вероятностей, без `basis`.

Запуск вместе с приложением (модели в `models/her2.pt` и `models/tumor.pt`):

```powershell
docker compose --profile worker up -d --build
```

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml --profile worker up -d --build
```

Вторая команда для машины с GPU. Без Docker из папки `backend`: `..\.venv\Scripts\python -m ml worker` (`--once` обработает очередь и завершится).

В просмотрщике у каждой ROI есть кнопка «HER2». Под списком ROI блок «Анализы» показывает задания слайда. Пока задание в очереди или выполняется, блок обновляется раз в 1,5 с, рисует прогресс по патчам и даёт его отменить. Для готового задания видны балл и по каким патчам он посчитан, доли патчей по классам с отметкой 10 %, число патчей и версии моделей; ошибка показывается текстом. «Показать карту» накладывает карту предсказаний на слайд. Режим «Класс» — цвет самого вероятного класса, тем плотнее, чем увереннее модель. Режим «Балл» — ожидаемый балл на шкале 0 → 3+. В обоих режимах патчи, которые модель опухоли сочла не опухолью, почти прозрачные: в балл они не входят. Режим «Опухоль» (есть, если работала модель опухоли) показывает P(опухоль) розовым. Прозрачность регулируется ползунком.

Карта предсказаний: `GET /api/analyses/{id}/heatmap` отдаёт сетку в level 0 (`origin_x/y`, `step`, `cols`, `rows`) и `[col, row, p_0, p_1+, p_2+, p_3+]` по каждому патчу, а также `tumor` — P(опухоль) по патчам в том же порядке (или `null`). `heatmap.png` отдаёт ту же сетку картинкой, по пикселю на патч, цвет по предсказанному классу: её растягивают на прямоугольник `origin + (cols, rows) * step` (в координатах просмотрщика вычесть `viewer_offset_x/y`).

## Разметка опухоли

Вторая модель отличает опухоль от остальной ткани. Она нужна, чтобы HER2 считался только по опухоли внутри ROI. Обучающие данные размечаются в самом приложении.

У каждой ROI есть назначение: «Анализ» (по умолчанию), «Опухоль» или «Не опухоль». Оно выбирается в списке ROI, и область раскрашивается по нему. У разметки есть статус «черновик» или «проверено» и автор. Черновики рисуются бледнее. Подтвердить можно каждую область отдельно или все черновики слайда сразу.

Начальная разметка 17 слайдов HER2match сделана Claude: области 0,5 мм просматривались при 2,2 и 0,7 мкм/px, и отмечались только однозначные участки. «Опухоль» — пласты и гнёзда атипичного эпителия. «Не опухоль» — фиброзная строма, сосуды, нормальные протоки и дольки, лимфоидные скопления. Сомнительные места пропускались. Это черновик (`review = draft`, `author = claude`): разметку не проверял патолог, поэтому модель на ней — прототип, а не валидированный инструмент.

Сейчас в [backend/ml/annotations/tumor.json](backend/ml/annotations/tumor.json) 309 областей: 135 «опухоль» на 12 слайдах и 174 «не опухоль» на всех 17. На слайдах 015, 018, 022 и 025 уверенной карциномы не нашлось, там размечена только ткань без опухоли. Нарезка даёт около 4 750 патчей. Слайды разделены так: val — 008, 010, 015; test — 009, 022, 025; остальные — train.

Известный шум разметки. В инфильтративных опухолях область 0,5 мм захватывает строму между гнёздами. По выборочной проверке примерно каждый четвёртый патч «опухоль» почти без опухолевых клеток. Хуже всего было на слайде 005 (железы в строме), его области «опухоль» удалены. Отсеять такие патчи по плотности ядер не вышло: бледные опухолевые ядра по этой метрике не отличаются от стромы. Места, которые стоит показать патологу: 016 (веретеноклеточный компонент), 018 (E9, G9: тубулярная карцинома или склерозирующий аденоз), 028 (гнёзда с некрозом: инвазия или DCIS).

Выгрузка разметки в репозиторий (пути слайдов в файле относительно библиотеки):

```powershell
curl.exe -o backend/ml/annotations/tumor.json "http://localhost:8088/api/annotations"
```

`?include_drafts=false` оставляет только проверенные области. На GPU-сервере после `git pull`:

```bash
./scripts/tumor_pipeline.sh                  # черновики тоже идут в обучение
VERIFIED_ONLY=1 ./scripts/tumor_pipeline.sh  # только проверенные
```

Скрипт режет размеченные области сеткой 256 px при 0.5 мкм/px (`python -m ml prepare-annotations`, [ml/configs/tumor.toml](backend/ml/configs/tumor.toml)) и обучает ResNet-18 ([ml/configs/train_tumor.toml](backend/ml/configs/train_tumor.toml)). Патч берётся, если он минимум на 75 % внутри области и минимум на 50 % покрыт тканью; с одной области берётся не больше 300 патчей. Слайды делятся на train / val / test (60 / 20 / 20) целиком, поэтому патчи одного слайда не попадают в разные части. В `metrics.json` уровень «slide» для этой модели означает «по размеченной области». Чекпоинт `runs/tumor-*/best.pt` содержит `task = "tumor"` и классы `non_tumor`, `tumor`. Чтобы воркер его использовал, скопируйте его в `models/tumor.pt` и перезапустите воркер.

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
| `PUT` / `DELETE` | `/api/rois/{id}` | Изменение / удаление ROI (`label`, `review`, `author` необязательны: не переданы — не меняются) |
| `GET` | `/api/annotations` | Разметка опухоли / не опухоли для обучения (`?include_drafts=false` — только проверенная) |
| `POST` | `/api/rois/{id}/analyses` | Поставить ROI в очередь анализа: `{"kind": "her2"}` |
| `GET` | `/api/analyses?slide_id=&roi_id=&status=` | Список заданий |
| `GET` / `DELETE` | `/api/analyses/{id}` | Статус, прогресс и результат / удаление |
| `POST` | `/api/analyses/{id}/cancel` | Отмена (запущенное останавливается после текущего батча) |
| `GET` | `/api/analyses/{id}/heatmap` | Карта предсказаний (JSON) |
| `GET` | `/api/analyses/{id}/heatmap.png` | Карта предсказаний (PNG-оверлей) |

## Структура

```
backend/
  app/
    main.py          приложение FastAPI
    config.py        настройки (IHC_*)
    db.py, models.py SQLAlchemy: Slide, Roi, AnalysisJob, AnalysisResult; новые колонки добавляются при старте
    schemas.py       Pydantic-схемы API
    wsi.py           OpenSlide: открытие, кэш, превью, тайлы
    geometry.py      площадь, bbox, проверка границ
    patches.py       ROI -> сетка патчей, выбор уровня, отсев фона, чтение батчами
    routers/         slides.py, rois.py, analyses.py, annotations.py
  ml/                python -m ml check | prepare | train | evaluate | mock
    her2match.py     CSV баллов, сплиты
    prepare_dataset.py  нарезка слайдов в патчи с манифестом
    prepare_annotations.py  нарезка разметки опухоли в патчи
    annotations/     tumor.json: разметка, выгруженная из приложения
    train.py         обучение и оценка классификатора HER2
    model.py         бэкбоны torchvision, формат чекпоинта
    metrics.py       accuracy, macro-F1, QWK, матрица ошибок
    check_env.py     проверка GPU и датасета
    worker.py        воркер заданий анализа: HER2 и модель опухоли по ROI
    scoring.py       балл ROI по правилу 10 % среди опухолевых патчей
    mock_dataset.py  синтетический HER2match для разработки
    configs/         her2match.toml, train_her2.toml, mock.toml, train_mock.toml
  Dockerfile.ml      образ PyTorch + CUDA для ML
  requirements-ml.txt
  tests/
frontend/
  src/
    api.ts           клиент API, загрузка с прогрессом
    coords.ts        перевод координат просмотрщика <-> level 0
    heatmap.ts       карта предсказаний: цвета, пиксели, место на слайде
    useAnalyses.ts   задания анализа слайда с опросом статуса
    roiLabels.ts     назначения ROI и их цвета
    components/      SlideList, SlideViewer, AnalysisPanel
compose.yaml         Docker: db, backend, frontend, worker (профиль)
compose.gpu.yaml     GPU для воркера анализа
compose.ml.yaml      Docker: ML-пайплайн на GPU
models/              чекпоинты для воркера, her2.pt и tumor.pt (не в git)
scripts/ml_pipeline.sh  сборка, проверка, нарезка и обучение HER2 одной командой
scripts/tumor_pipeline.sh  то же для модели опухоли по разметке
IHC_slides/          слайды HER2match (не в git)
data/                патчи и мок-данные (не в git)
runs/                чекпоинты и метрики обучения (не в git)
storage/             загрузки, превью, SQLite (не в git)
```

## Дальше

1. Обучить baseline HER2 и модель опухоли на сервере и зафиксировать метрики.
2. Показать черновую разметку патологу, подтвердить или исправить, переобучить модель опухоли только на проверенном.
3. Ki-67, затем ER и PR.
