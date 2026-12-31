# Состояние DiffusionHub

Все этапы **01–11** и настройка доступа по домашней локальной сети (HTTP без Nginx и HTTPS) выполнены и проверены на целевом мини-ПК `hs` (Ubuntu 26.04.1 LTS, Ryzen 5 5500U, Vega 7 `RADV RENOIR`, Mesa 26.2.4, 14 GiB RAM + 32 GiB swap, LAN `192.168.0.100/24`). Рабочие установки `/opt/stable-diffusion`, `/var/lib/stable-diffusion/models` и `/opt/diffusionhub/engines/vanilla` сохранены без изменений. Публикация релиза не выполнялась.

| Этап | Задача | Статус |
| --- | --- | --- |
| 01–07 | Ядро, очередь, `sd-server`, профили, галерея, LAN/мониторинг, сборки Vega | Выполнены |
| 08–10 | Бенчмарки, развёртывание `managed`, аппаратные испытания на `hs` | Выполнены |
| 11 | Оптимизация производительности на мини-ПК `hs` (TAE, DMD2, `vega-current`, память, сравнение) | Выполнен |
| LAN HTTP | Доступ исключительно из домашней подсети `192.168.0.0/24` по HTTP без Nginx/HTTPS | Выполнен |
| UI + Vega | Переключение сервера `hs` на `vega-current`, доработки UI/UX и исправление метрик бенчмарков | Выполнен |
| Code review | Исправление всех 19 замечаний ревью (`P1-01..P1-02`, `P2-01..P2-15`, `P3-01..P3-02`), деплой `0.1.5-review-fixes` | Выполнен |

## Проверено

### 1. Код, линтеры, тесты и сборка (на `hs` в `~/dh-work`)
- `uvx ruff check backend tests engine` — **All checks passed!**
- `uvx ruff format --check backend tests engine` — **32 files already formatted**.
- `uv run --locked pytest -q` — **60 passed in 23.33s** (включая `backend/test_stage11.py`: выбор декодеров `vae`/`tae`/`auto` с фильтрацией по семействам, профили `wai_dmd2`/`janku_dmd2`, `DIFFUSIONHUB_EXTRA_MODELS_DIRS`, парсеры Memory PSI / `smaps_rollup` / `stat` / `io` / `vmstat`, `/api/benchmarks/compare`, и полный набор проверок `DIFFUSIONHUB_LAN_HTTP=1` — запрет без пароля, `HttpOnly`, `SameSite=strict`, `Max-Age=2592000`, CSRF/`Origin`, отклонение внешних подсетей, `0.0.0.0/0`, заголовков прокси и стороннего `Host`, а также автоматическое возвращение `Secure` при HTTPS).
- `npm --prefix web run typecheck && npm --prefix web run build` — **0 ошибок**, сборка `web/dist` за `410 мс`.
- `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python -m pytest -q tests/browser_acceptance.py` — **1 passed in 12.54s**.

### 2. Облегчённые декодеры (TAE) и DMD2 LoRA (подробно в [docs/MODELS.md](MODELS.md))
- Загружены из официальных репозиториев в `/var/lib/diffusionhub/models/` (без изменения `/var/lib/stable-diffusion/models`):
  - `vae_approx/taesdxl.safetensors` (`madebyollin/taesdxl` @ `b20258aa...`, MIT, 9.4 MiB, SHA-256 `ff4824ac...`)
  - `vae_approx/taeqi2_1.safetensors` (`madebyollin/taeqi2_1` @ `5d62f11f...`, MIT, 30 MiB, SHA-256 `6578b31c...`)
  - `loras/dmd2_sdxl_4step_lora_fp16.safetensors` (`tianweiy/DMD2` @ `be227676...`, CC-BY-NC-4.0, 376 MiB, SHA-256 `b3d91738...`)
- Добавлены гибкие раздельные рецепты `wai-sdxl-flex.json` и `janku-sdxl-flex.json`, выбор декодера в UI для каждой модели (`Авто`, `Полноценный VAE`, `Облегчённый TAE`) с сохранением полноценного VAE по умолчанию, экспериментальные профили `WAI Illustrious v8 · DMD2` и `Janku v5 · DMD2` (не заменяют `sdxl_lightning_8step_lora.safetensors`), а также быстрые пресеты (`Максимальное качество`, `Сбалансированный`, `Максимальная скорость`).
- Подтверждено по логам `sd-cli` и `sd-server`, что TAE используется именно для **финального декодирования** (`VAE weights: 4.67 MiB` / `29.18 MiB`, `phase vae_decode: load_tae`, `taesd Vulkan0 tiling`), а не только для предпросмотра.

### 3. Перенос патчей Vega на `400a530 + 1b15aef` (`vega-current`, подробно в [docs/PATCHES.md](PATCHES.md))
- Проведён аудит всех 7 областей оптимизаций (`GCN Matmul Tiles`, `Fused Normalization`, `Fused Matmul + Bias`, `Устранение лишних копирований`, `Tiled im2col`, `Оптимизации свёрток / conv_direct`, `Flash Attention D=64`) с исключением дублирования уже перенесённого в upstream GQA-кода и небезопасной для динамических LoRA упаковки весов.
- В [engine/patches-current](../engine/patches-current) созданы 7 модульных патчей, зафиксированных в [engine/upstream.lock](../engine/upstream.lock) (`reviewed_current`).
- Собраны и установлены в `/opt/diffusionhub/engines/vega-current/bin/` (без изменения `vanilla`):
  - `bin/sd-cli` SHA-256 `751829d544fbfb82f7909b532a9c329efdd7d0c5c112cbd97d9652dddd243b70`
  - `bin/sd-server` SHA-256 `c4da1c8640a08a936a2b2e61da3e15bb8953cc913e0eef0540f59fdab5092cf2`
- Проверены `sha256sum -c SHA256SUMS` (для `vanilla` и `vega-current`), `engine/check-conv.sh` (`N=1`, `N=2`), `tests.sd_read`, CPU-vs-Vulkan тест точности ядер (`GROUP_NORM` max diff `1e-6`, `MUL_MAT` bias 0/1, `CONV2D`), а также сквозной прогон `vega-current/bin/sd-server` через стек `Managed` + `External`:
  1. WAI раздельные веса SDXL + TAESDXL + Lightning LoRA (`29.67 с`, `conv2d direct auto -> off: im2col 7.187 ms vs direct 13.699 ms`);
  2. динамическая смена LoRA `Lightning → DMD2` **без перезапуска `sd-server`** (`24.59 с`, отличный PNG);
  3. переключение на Qwen-Image 2.1 GGUF + TAEQI2.1 + 4-step LoRA (`78.80 с`).

### 4. Сравнительные A/B-испытания на 1024×1024 и диагностика памяти (подробно в [docs/HARDWARE.md](HARDWARE.md))
- Выполнены последовательно (1 генерация за раз, `seed=424242`, `--vae-tiling` для Full VAE, нативный `fp16: 1`, без изменений BIOS/ядра/GTT/лимитов мощности):
  - **WAI 1024×1024 (4 ш., CFG 5):** `vanilla+VAE` `155.11 с` → `vanilla+TAE` `93.77 с` (`1.65×`) → `vega-current+VAE` **`109.30 с` (`1.42×`, `SSIM 0.9689 / 34.79 dB`)** → `vega-current+TAE` **`71.90 с` (`2.16×`, VAE `1.97 с`)**.
  - **WAI 1024×1024 (4 ш., CFG 1, LoRA):** `DMD2 + lcm/discrete` дал чёткое естественное изображение (тогда как 8-шаговая Lightning мягкая на 4 шагах, а `DMD2 + euler` перенасыщает): `vega-current + DMD2 + Full VAE` **`86.72 с` (`1.79×`)**, `vega-current + DMD2 + TAESDXL` **`48.65 с` (`3.19×`, VAE `1.97 с`)**.
  - **Janku v5 1024×1024 (4 ш.):** `vanilla+VAE` `149.37 с` → `vanilla+TAE` `94.53 с` (`1.58×`) → `vega-current+VAE` **`108.30 с` (`1.38×`, `SSIM 0.9707 / 31.82 dB`)** → `vega-current+TAE` **`71.44 с` (`2.09×`)**; с `DMD2 lcm/discrete`: **`86.20 с`** (Full VAE) и **`49.08 с` (`3.04×`, `SSIM 0.8815 / 25.80 dB` vs DMD2+VAE)**.
  - **Qwen-Image 2.1 GGUF 1024×1024 (4 ш., CFG 1, 4-step LoRA):** `vanilla+VAE` `443.54 с` (VAE `121.20 с`) → `vega-current+VAE` **`429.52 с` (`SSIM 1.0000`, побитово идентично)** → `vanilla+TAE` **`317.60 с` (`1.40×`, TAE `1.07 с`, `SSIM 0.9250 / 26.43 dB`)** → `vega-current+TAE` **`317.49 с` (`1.40×`, TAE `0.51 с` — 237× быстрее Full VAE, `SSIM 0.9250 / 26.43 dB`)**.
  - **Повторные A/B-замеры (3× чередование, WAI DMD2 `lcm/discrete` 1024×1024):**
    - `vanilla + Full VAE`: медиана `125.35 с` (разброс `16.51 с` из-за нестабильной штатной автопробы `conv_direct`);
    - `vega-current + Full VAE`: медиана **`86.59 с`** (**`1.448×`**, разброс **`0.66 с`**, побитово идентично во всех 3 повторах, `Tpeak 67.0 °C`);
    - `vanilla + TAESDXL`: медиана `61.55 с` (разброс `1.42 с`);
    - `vega-current + TAESDXL`: медиана **`48.51 с`** (**`1.269×`** vs `vanilla+TAE`, **`2.584×`** vs `vanilla+VAE`, разброс **`0.25 с`**).
- **Диагностика памяти:** `proc_swap_peak = 0`, `MemAvailable` мин. `2.59–7.06 GiB`, `PSS` `0.79–5.05 GiB`, `GTT` `5.58–6.82 GiB` (не суммируется с RAM), Memory PSI `43.9–474.9 мс` (`avg10 ≤ 1.09%`), температуры `63–74 °C` (без троттлинга, OOM и swap-шторма).
- Все 4 серии реальных замеров этапа 11 (33 прогона с PNG 1024×1024) импортированы в `/var/lib/diffusionhub/database.sqlite3` и доступны в интерфейсе сравнения `#performance`.

### 5. Домашняя LAN (HTTP без Nginx и HTTPS) и деплой `0.1.2-stage11`
- Определена сеть сервера `hs`: интерфейс `enp2s0`, адрес **`192.168.0.100/24`**, домашняя подсеть **`192.168.0.0/24`**, проверен фактический порт `sshd`.
- Настроен `ufw`: `default deny incoming`, `default allow outgoing`, разрешён фактический порт SSH (`<SSH_PORT>/tcp`) и `from 192.168.0.0/24 to 192.168.0.100 port 8000 proto tcp` (`DiffusionHub LAN`); проверен свежий вход по SSH (`SSH_AFTER_UFW_OK`).
- Развёрнут релиз `0.1.2-stage11` через `sudo bash deploy/install.sh --source /home/kyasu/dh-work --version 0.1.2-stage11` с сохранёнными дефолтами движка (`DIFFUSIONHUB_ENGINE=vanilla`, `DIFFUSIONHUB_VAE_TILING=1`, `DIFFUSIONHUB_DISABLE_F16=0`, `DIFFUSIONHUB_EXTRA_MODELS_DIRS=/var/lib/diffusionhub/models`) и LAN-привязкой `192.168.0.100:8000` (`DIFFUSIONHUB_LAN_HTTP=1`, `DIFFUSIONHUB_LAN_SUBNETS=192.168.0.0/24`).
- Подтверждено через `ss -tlnp`: `uvicorn` слушает `192.168.0.100:8000`, управляемый `sd-server` остаётся строго на **`127.0.0.1:8370`**, `diffusionhub.service` в состоянии `active`. Nginx не устанавливался и не настраивался, TLS-сертификаты не создавались.
- Выполнена живая проверка `http://192.168.0.100:8000` (API + реальный Google Chrome Playwright с временным одноразовым паролем и последующей очисткой таблицы `owner`):
  - до настройки пароля `GET /` → `200`, `GET /api/auth` → `403`;
  - с паролем: `401` без входа, `403` без `X-DH-CSRF`, при чужом `Origin` и при `X-Forwarded-For`;
  - вход с «Запомнить на 30 дней» → cookie `dh_session` с `HttpOnly; Max-Age=2592000; Path=/api; SameSite=strict` (без `Secure` по HTTP), сохраняется после перезапуска Chrome;
  - обычный (незапомненный) вход работает во второй вкладке через `BroadcastChannel`;
  - `/api/config`, `/api/benchmarks`, `/api/benchmarks/compare`, `/api/monitor` (`gpuTemp`, `gtt`, `psiSomeAvg10`, `procPss`, `procRss`), селектор `#decoder-mode` и таблица `.compareTable` работают штатно;
  - после очистки временного пароля `GET /api/auth` вновь возвращает `403` (ни один тестовый пароль на сервере не оставлен).

### 6. Переключение на `vega-current`, доработки UI/UX и метрик бенчмарков (`0.1.3-ui-vega`)
- На сервере `hs` в `/etc/diffusionhub/config.env` включена сборка **`DIFFUSIONHUB_ENGINE=vega-current`** (контрольная `vanilla` сохранена без изменений, проверены `SHA256SUMS` обеих сборок); `diffusionhub.service` обновлён до релиза `0.1.3-ui-vega` и запущен (пароль владельца и база данных сохранены, `sd-server` из `/opt/diffusionhub/engines/vega-current/bin/sd-server` слушает строго `127.0.0.1:8370`, `uvicorn` — `192.168.0.100:8000`).
- В [AGENTS.md](../AGENTS.md) добавлена памятка по переключению активной сборки (`vega-current` ↔ `vanilla`) и проверке через `SHA256SUMS` и `/api/config`.
- Исправления бенчмарков ([backend/benchmark.py](../backend/benchmark.py), [web/src/Performance.tsx](../web/src/Performance.tsx)):
  - В `_stat_block` добавлено стандартное отклонение `stdev`, а в UI убрано математически некорректное `± (max - min)` — отображается фактический диапазон `min – max` и СКО (`σ`).
  - В `GET /api/benchmarks/compare` добавлены поля `same_model` и `image_warning` (`different_models` / `different_images`); при сравнении разных моделей (например, WAI vs Qwen) интерфейс выводит явное предупреждение о неинформативности SSIM/PSNR и приглушает показатель.
- Доработки UI/UX (9 пунктов по замечаниям владельца):
  - Статус `sd-server` и заметный бейдж активной сборки (`Vega-current` / `Vanilla`, из `engineBuild` в `/api/config`) перенесены в шапку; постоянная фиолетовая полоса убрана в штатном режиме.
  - Кастомный список выбора моделей с SVG-превью (`appearance: base-select` с fallback-листбоксом), очищенный от дублей `WAI · DMD2` / `Janku · DMD2`.
  - Выбор ускорения (`Стандарт`, `DMD2 · 4 шага`, `Lightning · 8 шагов`) отделён от выбора модели; активный профиль скорости/качества подсвечивается (`aria-pressed="true"`).
  - Прогресс генерации и очереди обновлён: цветной индикатор с процентами, текущим шагом (`Шаг X из Y`), прошедшим и оценкой оставшегося времени (живой прогресс из `backend/worker.py` / `backend/external.py` / `backend/store.py`).
  - Человекочитаемые названия LoRA и компонентов (`DMD2 SDXL (4-step) · FP16`, `SDXL Lightning (8-step)`, `TAESDXL`, `TAEQI2.1`) и форматирование длительностей (`2 мин 21 с` вместо `140970 ms`) в бенчмарках, галерее и очереди.
  - В разделе «Производительность» добавлен переключатель **Диаграммы** (упрощённый режим по умолчанию со stacked-диаграммами по этапам и визуальным A/B-сравнением) / **Таблицы** (подробные адаптивные таблицы с фиксированными заголовками).
- **Профиль Z-Image Turbo v2 (`0.1.4-zimage`):** добавлен четвёртой моделью (`zimage`, рецепт `z-image-turbo-v2-q8`, `z_image_nsfw_v2-Q8_0.gguf` + `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` + `flux-ae.safetensors`, `768×768`, 8 шагов, CFG 1, `euler/discrete`, `vae_tiling=True`) в список моделей, пресеты и фильтр галереи; для слота `tae` исключены несовместимые 4-канальные `taesdxl`/`taeqi2_1` (допускается только FLUX `taef1`). Проверено тестами (`ruff`, `60 passed`, `tsc`, `vite build`, `tests/browser_acceptance.py`) и живой генерацией через активный `vega-current sd-server` (`512×512`, 4 ш., `76.15 с`, PNG `614 KiB`, `stddev=[66.6, 55.8, 67.5]`).
- Проверено на `hs`: `uvx ruff check`, `uvx ruff format --check` (`32 files`), `uv run --locked pytest -q` (**60 passed**), `tsc --noEmit`, `vite build`, `tests/browser_acceptance.py` (**1 passed**), `tests/browser_external.py` (**passed**), визуальная проверка в реальном Google Chrome (0 ошибок и предупреждений в консоли).

### 7. Исправление замечаний code-review (`0.1.5-review-fixes`, все 19 пунктов)
- **P1-01, P1-02 (`deploy/install.sh`):** убрано подавление ошибок `|| true` перед миграцией; резервное копирование выполняется через SQLite online backup во временный файл с `PRAGMA integrity_check`, проверкой `PRAGMA user_version`, `fsync` + атомарным `os.replace` и метаданными `metadata.json` (SHA-256, версия схемы, исходный/целевой релиз). При сбое бэкапа или миграции предыдущий сервис восстанавливается без переключения ссылок. Для отката сохранена явная связь релиз ↔ `db_snapshot` (`v3 → v1` и последовательный `v3 → v2 → v1` восстанавливают точную БД целевого релиза с предварительной подтверждённой остановкой сервиса, online safety-бэкапом WAL, предупреждением о новых outputs/метаданных и пост-проверкой `Store.migrate()` + `integrity_check`).
- **P2-01 (`backend/lease.py`, `backend/store.py`, `backend/worker.py`, `backend/benchmark.py`):** внедрён единый межпоточный и межпроцессный (`flock`) эксклюзивный GPU-lease (`ExecutionLease`); задания могут ставиться в очередь во время бенчмарка, но не стартуют параллельно с CLI/серверным бенчмарком.
- **P2-02 (`backend/profiles.py`, `backend/benchmark.py`, `web/src/Generation.tsx`):** добавлена явная классификация LoRA по семейству/роли/шагам (`classify_lora`, `match_accelerator`, `accelerators` в `/api/config`); стилистические адаптеры и LoRA чужого семейства (включая SDXL DMD2 для Qwen) не подставляются, отсутствующие ускорители явно блокируют пресет/вариант без дублирующих запросов, а эффективные параметры записываются в `metadata.effective_variants` и `raw_metrics.effective`.
- **P2-03, P2-04 (`backend/profiles.py`, `backend/external.py`, `backend/main.py`, `web/src/Generation.tsx`):** убран fallback `family or pool` для VAE/TAE (несовместимые декодеры не предлагаются); `wire_models` отправляет явное `""` для отключения дефолтного слота пользовательского рецепта (контракт pinned `stable-diffusion.cpp 400a530`). В `managed`-режиме с `DIFFUSIONHUB_VAE_TILING=1` чекбокс `VAE tiling` закреплён (`tilingLocked: true`) с пояснением в UI и сохранением эффективного значения в `snapshot`; в редактируемых режимах отправляется явное `vae_tiling_params: {"enabled": false|true}`.
- **P2-05, P2-06 (`backend/worker.py`, `backend/managed.py`, `backend/main.py`):** `managed` и `external` одинаково переводят неопределённый исход в `review` с автопаузой очереди; при рестарте или исчерпании `MAX_RESTARTS` ожидающие задания сохраняются в `queued`; добавлен read-only маршрут `GET /api/jobs/{job}/remote`. В `Managed` введено отдельное состояние готовности `_ready` — зависшие после рестарта процессы без готовности `/capabilities` завершаются, засчитываются в `MAX_RESTARTS` и корректно синхронизируются с `stop()`.
- **P2-07, P2-08 (`backend/external.py`, `backend/benchmark.py`):** разделены попытка и подтверждение отмены с ограниченными повторами при временных 503/сетевых сбоях и обработкой гонки `completed`. В серверном бенчмарке добавлены общий deadline, реальный `time.sleep(poll_interval_s)` после отмены (без busy-spin), ожидание терминального статуса перед возвратом `overheat`/`cancelled`/`timeout` и блокировка последующих запусков с паузой очереди и статусом `stopUnconfirmed`, если остановку не удалось подтвердить.
- **P2-09..P2-13 (`backend/main.py`, `backend/gallery.py`, `backend/history.py`, `backend/restore.py`, `web/src/main.tsx`, `web/src/Queue.tsx`, `web/src/Gallery.tsx`):**
  - Безопасные локальные команды очереди (`pause`, `up`/`down`, `cancel` для `queued`) работают даже при `wrongMode`, тогда как `resume`/`retry`/запуск и отмена `running` требуют активного движка.
  - Локальная галерея (`GET /api/gallery`) гидратируется из неизменяемого `jobs.snapshot` (оригинальные промпты с пунктуацией и URL сохраняются без искажения), при этом переносимый sidecar и `/api/gallery/{id}/json` остаются санитизированными, а импортированные неполные записи явно помечаются.
  - Нормализация ID профилей `wai_dmd2`/`janku_dmd2`/`dmd2` (`normalizeProfileId` + `draftRevision`) при восстановлении параметров в `Gallery`/`main.tsx` предотвращает открытие старого черновика, а проверка `requiredAny` в `Gallery.tsx` исключает отправку неполных повторов.
  - `backend/restore.py` получил CLI (`--data`, `--db`, `--layout`), автоопределение `outputs/` при потере `database.sqlite3` и явные предупреждения при 0 импорта.
  - `history.backfill` идемпотентно извлекает старые `done` PNG BLOB из `legacy_jobs` с проверкой PNG и атомарной записью без удаления `legacy_jobs`.
- **P2-14, P2-15, P3-01, P3-02 (`web/src/perfChart.ts`, `web/src/Performance.tsx`, `engine/build.py`, `.github/workflows/{engine,release}.yml`):**
  - Диаграмма этапов (`computeStageBreakdown`) хранит `null`, показывает нейтральный остаток `segOther` вместо отнесения неизвестного времени к семплированию и явно отмечает неполные/перекрывающиеся медианы.
  - `loadDetail` в `Performance.tsx` защищён `AbortController` и счётчиком поколений запроса; ссылки экспорта всегда соответствуют выбранной записи.
  - `engine/build.py` формирует согласованные `SHA256SUMS` для корня сборки (`build/bin/*`) и архива (`bin/*` через `package_archive`/`--archive`), а `engine.yml` и `release.yml` компилируют и проверяют `vega-current` (включая `sd-server`, `check-conv.sh`, распаковку архива и `sha256sum -c`).
- **Проверено на `hs` (`~/dh-work`) и живом сервисе (`0.1.5-review-fixes`):**
  - `bash -n deploy/install.sh` — OK.
  - `uvx ruff check backend tests engine` — **All checks passed!**
  - `uvx ruff format --check backend tests engine` — **35 files already formatted**.
  - `uv run --locked pytest -q backend` — **76 passed** (включая новый набор `backend/test_review_fixes.py` по всем пунктам P1/P2/P3-01).
  - `node --test tests/perf_chart.test.mjs` — **4 passed**.
  - `npm --prefix web run typecheck && npm --prefix web run build` — **0 ошибок**, сборка за `~380 мс`.
  - `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python -m pytest -q tests/browser_acceptance.py tests/browser_review_fixes.py tests/browser_gallery.py tests/browser_external.py` — **4 passed** (включая `tests/browser_review_fixes.py` для P2-11, P2-14 и P3-02).
  - Развёрнут релиз `0.1.5-review-fixes` (`sudo bash deploy/install.sh --source /home/kyasu/dh-work --version 0.1.5-review-fixes`): `diffusionhub.service` `active`, `uvicorn` слушает `192.168.0.100:8000`, `vega-current/bin/sd-server` — `127.0.0.1:8370` с `--vae-tiling`, `SHA256SUMS` (`vega-current` и `vanilla`) `OK`, `GET / -> 200`, `GET /api/auth -> 200`, сохранён проверенный pre-migrate бэкап `0.1.4-zimage` (`db_snapshot` + `metadata.json`), владелец/пароль/модели не затронуты.

## Пропущено

- Публикация релиза, `git commit` / `git push` и слияние веток — не выполнялись (ожидают отдельной команды владельца).
- Повтор заведомо аварийного прогона 1024×1024 без `--vae-tiling` и симуляция перегрева на реальном железе — сознательно пропущены (проверено на фикстурах и fake-сенсоре).
- Реальная компиляция `vega-current` внутри GitHub Actions — не запускалась (проверено локально через `package_archive` + `sha256sum -c` + `resolve_engine_binary` и проверку workflow-файлов; локальный `vega-current` уже собран и проверен на `hs`).

## Заблокировано / Ограничения

- **Лицензия DMD2:** загруженная экспериментальная LoRA `tianweiy/DMD2` имеет лицензию `CC-BY-NC-4.0` (только некоммерческое использование).
- **Ускорение Qwen-Image 2.1 GGUF на `vega-current`:** на шагах диффузии (`Q4_K_S`) ускорение умеренное (~2%, `315.6 → 309.8 с`), так как Qwen упирается в квантованные ядра `MMQ`; основной выигрыш для Qwen даёт `TAEQI2.1` (`121.2 → 0.51–1.07 с`, суммарно `1.40×` при `SSIM 0.925`).

## Следующий шаг

1. При желании закоммитить и отправить правки (`0.1.4-zimage` + `0.1.5-review-fixes`) в GitHub (по отдельной команде владельца) и запустить workflow `engine.yml` для облачной проверки компиляции `vega-current`.
2. При необходимости отката релиза — выполнить `sudo bash deploy/install.sh --rollback 0.1.4-zimage`; для отката только движка на `vanilla` — заменить `DIFFUSIONHUB_ENGINE=vanilla` в `/etc/diffusionhub/config.env` и выполнить `sudo systemctl restart diffusionhub.service`.
