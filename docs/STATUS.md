# Состояние DiffusionHub

## 01.01.2027 • Уведомления, результаты и галерея

Добавлены общие уведомления RU/EN (успех 4,8 с, ошибки до закрытия, защита от повторов SSE), действия под результатом и предыдущий кадр во время генерации. База разрешения и семь пропорций выбираются отдельно от профиля качества. В галерее появились сортировка, серии по общему времени постановки в очередь, выбор на нескольких страницах, ZIP, перенос с отменой и настраиваемая закрепляемая панель. Очистка всей корзины выбранного источника доступна и при пустом фильтре. PhotoSwipe листает всю отфильтрованную выборку. Для Full VAE показан исходный черновик, срок хранения берётся из кэша с поправкой на часы сервера.

**Проверено.** Локально прочитаны документы и git status, сохранена существующая запись JANKU. На hs в ~/dh-work после синхронизации через tar и ssh выполнены uvx ruff check backend tests engine, uvx ruff format --check backend tests engine, uv run --locked pytest -q (123 passed), npm --prefix web run typecheck и npm --prefix web run build. Vite предупреждает о JS-файле свыше 500 КБ. С PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable выполнены uv run --locked python -m pytest -q tests/browser_{ux_components,gallery,acceptance,external,progress_and_wai,review_fixes}.py (8 passed) и uv run --locked python -m tests.browser (два клиента, перезапуск, PNG, 1366×768, 390×844, 2048×1152). Использованы изолированные тестовые БД и фикстуры. Проверены повторное подключение SSE, стрелки PhotoSwipe, ZIP, отмена переноса, сортировка серий, откат транзакции и истечение латента.

После просмотра снимков уведомления на десктопе перенесены выше действий результата. Запрос параметров результата ждёт загрузки режима из конфигурации. Повторные проверки на hs — typecheck, build, browser_ux_components.py, browser_gallery.py и tests.browser.

**Пропущено.** Установка в рабочий сервис, запуск GPU, commit и push. Веса и настройки движка не менялись.

**Заблокировано.** Нет. Выбор ограничен 100 изображениями на операцию, ZIP ограничен 512 МиБ. Для старых записей без времени постановки в очередь и импортов выводятся отдельные серии.

**Следующий шаг.** После установки проверить связку TAE → Full VAE на реальном задании.

## 01.01.2027 • Развёртывание 0.1.10-tiles на hs

**Проверено.** В отдельном каталоге /opt/diffusionhub/engines/vega-tiles установлен сервер варианта D и собранный из того же дерева sd-cli. Управляемый сервер получает DH_LAB_LARGE_Q=1 и DH_LAB_Z3840=1 при совпадении сборки, хеша и vulkan0. Проверены процесс и окружение после запуска. FP16, disk, tiling и рабочие пресеты по умолчанию сохранены. [Результаты UI](PRIORITY.md#ui-tiles) и [откат движка](../engine/experiments/README.md#установка-на-hs).

На hs два новых теста воспроизвели отсутствие активации и допуска латентов до исправления. Затем uvx ruff check backend tests engine, uvx ruff format --check backend tests engine, uv run --locked pytest -q (121 passed), npm --prefix web run typecheck и npm --prefix web run build успешны. В ~/dh-lab/tuning выполнено cmake --build build -j 3 --target sd-cli. Из ~/dh-work выполнено sudo bash deploy/install.sh --source /home/kyasu/dh-work --version 0.1.10-tiles. Сохранены версия 0.1.9-benchmarks, резервная копия БД pre-migrate-0.1.10-tiles-20270101T105625Z-277898 и конфигурация /var/backups/diffusionhub/pre-tiles.env (0600).

Через systemd-run и ~/dh-work/.venv/bin/python -u test_ui.py в ~/dh-lab/ui-tiles выполнено семь заданий на GPU из Chrome. Сверены через SQLite, PIL, журнал sd-server и выборки /proc/PID/io. На временном экземпляре проверен запуск с DIFFUSIONHUB_ENGINE=vega-current без DH_LAB_*, затем восстановлен рабочий vega-tiles. В 14:09 МСК systemctl is-active и is-enabled показали active/enabled у diffusionhub и inactive/disabled у stable-diffusion. Временные службы остановлены. В рабочей БД 24 завершённых задания. sha256sum -c SHA256SUMS успешен для всех трёх сборок. Один sd-server на 127.0.0.1:8370, capabilities доступны, /api/auth вернул 200, /api/config без сессии — 401.

**Пропущено.** Повторный замер медиан, изменение штатных весов, замена vanilla и vega-current, откат БД.

По отдельной команде владельца изменения подготовлены для main. Команды публикации и сверки — git commit, git push origin main, git ls-remote origin refs/heads/main и git status -sb. В qtiles.patch сохранён пробел, обозначающий пустую строку контекста unified diff.

**Заблокировано.** В Chrome на hs нет сессии владельца. Проверен установленный релиз через loopback с отдельной БД и реальным движком. Авторизованная рабочая галерея не использовалась.

**Следующий шаг.** При расширении оптимизаций сверить дополнительные формы тензоров и разрешения с vega-current. При регрессии вернуть vega-current по инструкции выше.

## 01.01.2027 • Серверные замеры, прогноз и повторное декодирование

[Подробный отчёт и ограничения](PRIORITY.md) · [Изолированные эксперименты Vulkan](../engine/experiments/README.md)

**Проверено.** На hs через sd-server vega-current проведены 60 контрольных запросов, визуальная серия из 24 кадров WAI v17 (17 новых), 18 проверок LoRA, 24 запроса со сменой моделей и два профиля Vulkan. Дополнительно получен граф v17. Qwen 768 TAE — 164,29 с, Full — 222,05 с. Размещение auto-fit на Z ускоряет прогретые повторы на 6,25–7,75%, но смешанная очередь с перезапусками занимает 512,63 против 511,26 с у disk. После контролируемого отказа проверки готовности тестовый контроллер вернул disk. На WAI v8 merge сократил медиану с 97,14 до 86,23 с при изменении изображения. После отключения LoRA хеш исходника восстановился.

В рабочей копии добавлены Qwen «Черновик», варианты Z 4/6/8 при 768² с сохранением 1024², отдельные прогнозы этапа и готовности и время в очереди. Добавлен опциональный кэш FP32 до 64 МиБ на 24 ч и отдельное задание Full VAE по ID. Проверены реальные задания с временной БД на hs через create → Worker → decode → Worker для Qwen 768, WAI v8 и v17 1024. По одному прямому контролю на каждый. Тензоры совпали побайтно, различий RGB нет, текст и семплирование в дочерних заданиях отсутствуют. Отдельный Full занял 59,19 / 40,99 / 45,62 с.

Команды в ~/dh-work на hs — uvx ruff check backend tests engine, uvx ruff format --check backend tests engine, uv run --locked pytest -q (119 passed, включая миграции, откат, очередь, отмену и очистку), npm --prefix web run typecheck, npm --prefix web run build, node --test tests/perf_chart.test.mjs (4 passed). С PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable — uv run --locked python -m pytest -q tests/browser_*.py (8 passed), uv run --locked python tests/browser.py и uv run --locked python tests/browser_owner.py /usr/sbin/nginx. Проверены external, RU/EN, ширина 375, разрыв SSE и повтор, TLS и отзыв активной сессии. У Vite осталось предупреждение о размере чанка.

Стендовые команды запускались через одноразовые systemd-run с проверкой очереди и восстановлением DiffusionHub. В приватном каталоге /var/lib/diffusionhub/benchmarks/priority-20270101 остались bench.py, lab.py, latent_trial.py, tuning.py, tuning_z.py и обработчики summary.py, audit.py, lab_report.py, vk_report.py, lat_metrics.py, tiles_report.py, render.py и report.py. Сборка экспериментов — cmake --build build -j 3 --target sd-server в ~/dh-lab/tuning после применения патчей к отдельной копии. Рабочие движки и веса не менялись.

Ещё 24 запроса в изолированных A/B с disk и четырьмя шагами при 768². Увеличение матричного блока до 128×128 дало 164,40 → 145,90 с на Qwen TAE и 169,08 → 151,98 с на Z. RGB совпали во всех 24 случаях. 10:41 МСК — после завершения тестов systemctl is-active и is-enabled подтвердили active/enabled у diffusionhub и inactive/disabled у stable-diffusion, sha256sum -c SHA256SUMS успешен у vega-current и vanilla. Один sd-server на 127.0.0.1:8370, capabilities доступны, /api/auth вернул 200, /api/config без авторизации — 401. Тестовые наблюдатели остановлены.

**Пропущено.** Автоматическая смена размещения, глобальный auto-fit, замена дефолтов LoRA, декодера и движка, установка новой версии приложения, commit и push. Схема БД остаётся 010. Откат приложения при последующей установке — дождаться пустой очереди, сохранить БД и данные, выбрать предыдущий релиз штатным механизмом. Старый код не поддерживает decode_from. Не оставлять такие задания в очереди при откате.

**Заблокировано.** Штатная телеметрия не разделяет время встроенной деквантизации, передачи весов, аллокаций и ожиданий. Доли этих затрат отдельно не измерены.

**Следующий шаг.** Перед возможным расширением эксперимента проверить дополнительные разрешения и семена. Отложенное декодирование включено в исходниках только для проверенного бинарника и комплектов файлов. Данные и сырые логи остаются вне Git.

## Предыдущие этапы

Все этапы **01–11** и настройка доступа по домашней локальной сети (HTTP без Nginx и HTTPS) выполнены и проверены на целевом мини-ПК `hs` (Ubuntu 26.04.1 LTS, Ryzen 5 5500U, Vega 7 `RADV RENOIR`, Mesa 26.2.4, 14 GiB RAM + 32 GiB swap, LAN `192.168.0.100/24`). Рабочие установки `/opt/stable-diffusion`, `/var/lib/stable-diffusion/models` и `/opt/diffusionhub/engines/vanilla` сохранены без изменений. Публикация релиза не выполнялась.

| Этап | Задача | Статус |
| --- | --- | --- |
| 01–07 | Ядро, очередь, `sd-server`, профили, галерея, LAN/мониторинг, сборки Vega | Выполнены |
| 08–10 | Бенчмарки, развёртывание `managed`, аппаратные испытания на `hs` | Выполнены |
| 11 | Оптимизация производительности на мини-ПК `hs` (TAE, DMD2, `vega-current`, память, сравнение) | Выполнен |
| LAN HTTP | Доступ исключительно из домашней подсети `192.168.0.0/24` по HTTP без Nginx/HTTPS | Выполнен |
| UI + Vega | Переключение сервера `hs` на `vega-current`, доработки UI/UX и исправление метрик бенчмарков | Выполнен |
| Code review | Исправление всех 19 замечаний ревью (`P1-01..P1-02`, `P2-01..P2-15`, `P3-01..P3-02`), деплой `0.1.5-review-fixes` | Выполнен |
| UX + Компоненты | Доработки UX (история, пропорции, SSE-галерея, миниатюры, навигация, компактный мониторинг, «Сервер», длительность) и автоподбор компонентов моделей, деплой `0.1.6-ux-components` | Выполнен |
| Повторное ревью + CI | Исправление всех замечаний повторного ревью v0.1.6 (`P1`, `P2-1..P2-11`, `P3`), починка `tests/browser.py` и GitHub CI, деплой `0.1.7-review-fixes` | Выполнен |
| Прогресс, ускорение и WAI v17 | Точность прогресса/таймингов (`sd-progress-timing.patch`, миграция `010.sql`, UI), оптимизация Qwen/Z-Image на `sd-server`, подключение WAI v17.0 рядом с v8, визуальное сравнение v8 vs v17.0, деплой `0.1.8-progress-wai` | Выполнен |

## Автозапуск на hs после проверки 0.1.9

- **Проверено.** Команда `sudo systemctl disable stable-diffusion.service` убрала ссылку из `multi-user.target.wants`. По `systemctl show` служба stable-diffusion имеет состояние disabled/inactive, списки WantedBy, RequiredBy и TriggeredBy пусты. DiffusionHub остаётся enabled/active, запускается через multi-user.target. По `ps -C sd-server` работает один процесс пользователя diffusionhub. Запрос к /api/auth вернул HTTP 200.
- **Пропущено.** Сервер не перезагружался. Установка stable-diffusion и веса не менялись.
- **Заблокировано.** Нет.
- **Следующий шаг.** При очередной плановой перезагрузке проверить, что работает один sd-server под пользователем diffusionhub.

## Развёртывание 0.1.9-benchmarks и проверка на GPU, 01.01.2027 МСК

### Проверено

- На hs после проверки пустой очереди выполнены `sudo systemctl stop stable-diffusion.service` и `sudo bash deploy/install.sh --source /home/kyasu/dh-work --version 0.1.9-benchmarks`. Установщик проверил резервную копию БД до миграций. Проверены `sha256sum -c SHA256SUMS` в vega-current, хеш установленного benchmark.py, выдача frontend и /api/auth. Служба diffusionhub активна, NRestarts=0, очередь не приостановлена.
- `sudo systemd-run --unit=dh-verify019 --uid=diffusionhub …` запустил установленный Runner.run_sync с общей GPU-блокировкой и реальным управляемым sd-server. Выполнены 4 быстрые пары, все 8 PNG проверены по размерам и SHA-256. Веса и дефолты не менялись. Vulkan FP16, params-backend=disk, tiling, CFG 1, seed 424242. Время в секундах, в скобках данные executor.cpp. Чтение измерено отдельно по /proc/PID/io с шагом 0,25 с.

| Профиль и режим | Всего | Сэмплинг (лог) | Декод (лог) | Чтение, GiB |
| --- | ---: | ---: | ---: | ---: |
| Qwen 1024², 4-step | 434,06 | 313,164 (313,15) | 112,945 (112,92) | 14,62 |
| Qwen 768², 4-step | 227,40 | 163,831 (163,81) | 57,905 (57,87) | 14,05 |
| Qwen 768², 4-step, повтор | 220,88 | 162,499 (162,54) | 57,969 (57,94) | 8,20 |
| Qwen 768², 8-step | 374,51 | 316,115 (316,17) | 57,987 (57,95) | 8,00 |
| WAI v8 1024², DMD2, VAE | 105,33 | 60,806 (60,75) | 40,278 (40,27) | 10,27 |
| WAI v8, TAESDXL | 62,34 | 57,357 (57,41) | 4,453 (4,48) | 3,84 |
| WAI v17 1024², DMD2, встроенный VAE | 110,55 | 60,708 (60,61) | 45,683 (45,68) | 11,74 |
| WAI v17, TAESDXL | 61,95 | 56,661 (56,70) | 4,446 (4,47) | 5,62 |

- Повтор Qwen 768² дал тот же SHA-256, preparing 4 мс при пустом loading. В первом Qwen nested_loading составил 312,955 с при 313,164 с sampling. Из 311,02 с внутри фазы около 228,31 с счётчик чтения не рос. Суммарное чтение Runner и независимого наблюдения расходится менее чем на 1 MiB. Фаза prompt отличается от охвата encode_prompt в логе. На Qwen 768² без попадания в кэш loading 4,509 с и prompt 0,514 с вместе соответствуют 5,02 с в логе. При смене модели загрузка может выходить за границы encode_prompt.
- На hs в `/var/lib/diffusionhub/benchmarks/verification-019/` сохранены index.html, results.csv, results.zip, логи, запросы, PNG и счётчики. В истории сервиса доступны 4 серии. План отклонил подмену параметров процесса и отключение обязательного tiling.

### Пропущено

CLI-генерации и статистические повторы не выполнялись. В парах WAI вторые варианты использовали кэш текста.

### Заблокировано

Блокировок нет. После испытаний владелец согласовал отключение автозапуска второй службы.

### Следующий шаг

Для устойчивой оценки скорости сравнивать медианы чередующихся повторов после прогрева.

## Предыдущая проверка бенчмарков после 0.1.8

Изменения находятся в рабочей копии. План и запуск проверяют все варианты до первой генерации. Для сервера сравнивается полное тело запроса без ID варианта. Для CLI проверяются бинарник и аргументы. Сравнение готовых режимов Qwen одновременно меняет адаптер и шаги. Ускорение и дельты между разными путями исполнения не рассчитываются.

### Проверено

- На `hs` в `~/dh-work` до исправлений выполнены `uv run --locked pytest backend/test_bench_effective.py -q` и выборочные проверки `-k "mixed_cli or nested_io"`. Воспроизведены 11 падений. Разные шаги и настоящие дубликаты различались корректно уже до изменений. Дополнительно тест `-k unbound` воспроизвёл подстановку первого checkpoint из общего шаблона.
- Итоговый `uv run --locked pytest -q --tb=line` — 114 passed за 64,08 с.
- `uvx ruff check backend tests engine`, `uvx ruff format --check backend tests engine`, `npm --prefix web run typecheck` и `npm --prefix web run build` прошли. Vite предупредил о размере основного JS более 500 kB.
- `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python -m pytest tests/browser_acceptance.py tests/browser_review_fixes.py -q` — 2 passed. Проверены динамический список рецептов, отображение плана, сброс устаревшего плана и блокировка старта при ошибке.
- Вызовы `Runner.plan` по каталогу действующего managed-сервера и `_resolve_model_cli_args` по локальным каталогам весов на hs проверили разрешения Qwen, 4/8 шагов с соответствующими LoRA, раздельную WAI v8 и WAI v17 со встроенным VAE, переключение на TAE. Тесты перехватывают тело на границе `client.submit`. При наличии VAE по умолчанию в рецепте он отключается пустой строкой, при отсутствии такого значения слот опускается.
- В `raw_metrics.phase_io` сохраняются дельты чтения и записи процесса за интервалы опроса по фазе в начале интервала. Вложенное событие loading входит в sampling. Длительность события не показывает длительность чтения с диска. Отсутствующие показания остаются пустыми.

### Пропущено

Деплой, перезапуск служб, GPU-генерации и замеры ускорения не выполнялись. Установки движков и веса не изменялись.

### Заблокировано

При активных `sd-server` обеих служб команда `uv run --locked python -m backend.benchmark plan --series sweep --profile qwen --sweep-param lora_variant --execution-mode cli --fast` ожидаемо вернула `engineRunning`. Тесты параметров процесса требуют отдельного CLI-запуска в отсутствие работающих движков.

### Следующий шаг

При отдельном аппаратном прогоне проверить результаты и интервалы I/O на одной активной генерации. Сравнения CLI и сервера вести раздельно.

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

### 8. Доработки UX и система выбора компонентов моделей (`0.1.6-ux-components`)
- **Очистка истории и корзина галереи (`backend/migrations/008.sql`, `backend/store.py`, `backend/gallery.py`, `backend/main.py`, `web/src/Queue.tsx`, `web/src/Gallery.tsx`):**
  - Миграция `008.sql` добавляет `jobs.duration_ms`, `jobs.archived` и триггер `removed` на `DELETE` для обновления `queue.revision`.
  - В очереди добавлены действия `clear_history` («Очистить историю») и `remove` (удалить запись из истории): связанные с галереей задания архивируются (`archived=1`) с сохранением неискажённых снимков в галерее, несвязанные удаляются; активные/ожидающие задания не затрагиваются.
  - Перенос изображения в корзину (`PATCH /api/gallery/{id}`) немедленно блокирует `GET /api/jobs/{id}/image` (`404`), помечает запись в очереди как удалённую и обновляет клиентов через SSE. В корзине добавлены безвозвратное удаление (`DELETE /api/gallery/{id}`) и «Очистить корзину» (`DELETE /api/gallery/trash`) с очисткой PNG, sidecar JSON, миниатюры WebP и записей БД.
- **Пропорции, время генерации, SSE-галерея, миниатюры и технические сведения (`web/src/Generation.tsx`, `web/src/Gallery.tsx`, `web/src/main.tsx`, `web/src/format.ts`):**
  - Быстрый выбор пропорций `1:1`, `2:3`, `3:2`, `16:9` с автоматическим вычислением допустимых разрешений с учётом `multiple`, `min/max` и `max_generation_pixels` модели.
  - Автоматическое фоновое обновление галереи по SSE (`galleryTick` в `useQueue()` при завершении задания или изменении корзины).
  - Переключатель размера миниатюр `S / M / L / XL` (сохраняется в `localStorage`) и сворачиваемый блок `<details>` «Технические сведения» в правой панели галереи.
  - Под результатом генерации выводится компактная строка вида `Janku v5 · 1024×1024 · 4 шага · 49 с` (+ Seed), а в очереди рядом со статусом — `Готово · 49 с`.
- **Навигация, индикатор очереди, компактный мониторинг и раздел «Сервер» (`web/src/main.tsx`, `web/src/Monitor.tsx`, `web/src/ServerStatus.tsx`, `backend/server_info.py`):**
  - В шапке на всех страницах закреплены постоянные вкладки «Генерация», «Галерея», «Производительность», «Сервер» (`aria-current="page"`) и живой индикатор очереди (`.queueIndicator`).
  - Мониторинг в шапке и раскрытой панели сфокусирован на 4 ключевых показателях (`GPU`, температура, доступная RAM, активность swap), а остальные 18 метрик вынесены в сворачиваемый раздел «Подробные метрики».
  - Добавлен маршрут `GET /api/server` и вкладка `#server` с версиями и `SHA256SUMS` установленных движков, доступностью и размером моделей и свободным местом на диске.
- **Автоматический подбор компонентов моделей (`backend/components.py`, `backend/profiles.py`, `backend/external.py`, `web/src/Generation.tsx`, `web/src/i18n.ts`):**
  - Совместимость, квантизация, размер файла и роль определяются по рецептам движка (включая смежные user-рецепты), заголовкам локальных GGUF/safetensors (с кэшированием по `stat`) и структурированному разбору имён (для удалённого `external` и `mock`), с автообнаружением новых моделей/рецептов в будущем.
  - Исключены ошибочная подстановка `mmproj` в слот текстового энкодера (`mmprojInTextSlot`) и смешивание архитектур (`Qwen3VL-8B` + `mmproj` для Qwen-Image 2.1, `Qwen3-4B` + FLUX AE для Z-Image, CLIP-L/G + 4-ch VAE/TAESDXL + SDXL LoRA для SDXL).
  - По умолчанию в списках отображаются только совместимые компоненты с читаемыми названиями (без `@hash/` и служебных путей), типом квантизации, размером и отметкой `★ Рекомендуется`; переключатель «Показать все компоненты» открывает несовместимые с явными предупреждениями и флагом `allow_incompatible`. Ручной выбор сохраняется отдельно для каждой модели между сеансами, доступна кнопка «Восстановить рекомендуемые», локализация RU/EN.
- **Проверено на `hs` (`~/dh-work`) и живом сервисе (`0.1.6-ux-components`):**
  - `uvx ruff check backend tests engine` — **All checks passed!**
  - `uvx ruff format --check backend tests engine` — **39 files already formatted**.
  - `npm --prefix web run typecheck && npm --prefix web run build` — **0 ошибок**, сборка за `399 мс`.
  - `uv run --locked pytest -q backend` — **80 passed in 46.17s** (включая новый `backend/test_components_and_ux.py`).
  - `node --test tests/perf_chart.test.mjs` — **4 passed**.
  - `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python -m pytest -q tests/browser_acceptance.py tests/browser_review_fixes.py tests/browser_gallery.py tests/browser_external.py tests/browser_ux_components.py` — **6 passed in 47.01s** (включая новый `tests/browser_ux_components.py` для всех 8 UX-пунктов, мобильной ширины 390 px, RU/EN и умного подбора компонентов).
  - Развёрнут релиз `0.1.6-ux-components` (`sudo bash deploy/install.sh --source /home/kyasu/dh-work --version 0.1.6-ux-components`): `diffusionhub.service` `active`, `uvicorn` слушает `192.168.0.100:8000`, `vega-current/bin/sd-server` — `127.0.0.1:8370`, `SHA256SUMS` (`vega-current`, `vanilla`) `OK`, SQLite `user_version=8` + `integrity_check=ok`, `GET / -> 200`, `GET /api/auth -> 200`, 0 ошибок в `journalctl` и консоли Chrome; на реальных весах `hs` подтверждён корректный автоподбор для `qwen`, `wai`, `janku`, `zimage` и корректный ответ `/api/server`.

### 9. Исправление замечаний повторного ревью v0.1.6 и починка CI (`0.1.7-review-fixes`)
- **P1 — Защитная копия при откате (`deploy/install.sh`):** в `backup_db()` добавлены явные проверки (`mkdir`, `python3` online backup через `if ! python3 ...`, наличие `database.sqlite3` + `metadata.json`, `verify_sqlite_backup`), исключающие пропуск ошибок внутри `if ! safety_backup="$(backup_db ...)"`; в `do_rollback()` добавлена внешняя проверка существования, `metadata.json` и `verify_sqlite_backup` перед `restore_db_atomic` с восстановлением сервиса и выходом `1` без изменения текущей БД при ошибке.
- **P2-1, P2-2, P2-3, P2-9 — Атомарное удаление, защита корзины, сохранность истории и независимый `galleryRevision` (`backend/migrations/009.sql`, `backend/gallery.py`, `backend/history.py`, `backend/store.py`, `backend/main.py`, `web/src/Gallery.tsx`, `web/src/Queue.tsx`):**
  - Добавлена таблица `gallery_purges` (долговечные tombstones) и колонка `queue.gallery_revision`.
  - `DELETE /api/gallery/{id}` атомарно проверяет `trash=1` (возвращает `409 notInTrash` при конфликте с другой вкладкой и обновляет список), записывает tombstone в транзакции и при ошибке `unlink` возвращает `503 purgeIncomplete`; `reconcile_purges()` повторяет очистку при старте и перед `history.restore()`, а `restore()` и `original()` блокируют возврат удалённых PNG по `id`/`sha256`.
  - `clear_history` всегда архивирует `done` (`archived=1`) без удаления `jobs`/`legacy_jobs`, не трогает `review` и активные задания; `remove` возвращает `409 unresolvedReview` для `review`; `backfill` читает `legacy_jobs` потоково с проверкой `length(png) <= PNG_LIMIT` до загрузки BLOB.
  - Каждая мутация галереи увеличивает `queue.gallery_revision`, пробуждая SSE `/api/events` и `Queue.tsx` независимо от окна последних 50 заданий.
- **P2-4, P2-7 — Персистентная блокировка GPU и единый каталог для CLI-бенчмарков (`backend/lease.py`, `backend/benchmark.py`, `backend/main.py`):**
  - `ExecutionLease` атомарно сохраняет состояние блокировки в `<lock>.block.json` (`fsync` + `os.replace`, fail-closed при повреждении), доступное между процессами и рестартами.
  - Неопределённый `POST` (`EngineError.uncertain`) в `_exec_real_server` переводит прогон в `stop_unconfirmed=True` (`uncertainSubmit`) и блокирует GPU; `_queue_busy()` учитывает неразобранные `review`; `POST /api/queue {action:"resume"}` сверяет удалённый `engine_id` на `sd-server` и отказывает (`409 stopUnconfirmed`), пока задача не завершится.
  - `_resolve_model_cli_args()` переведён на единый инспектор `backend/components.py` (`_scan_cli_catalog`, `_pick_cli_slot`, `_pick_cli_lora`), поддерживающий переименованные GGUF/safetensors по заголовкам и `req.components` с записью ID и имён файлов в эффективные метаданные.
- **P2-5, P2-6, P2-8 — Жёсткие проверки совместимости, точный выбор вариантов FLUX и честность пресетов (`backend/components.py`, `backend/profiles.py`, `web/src/Generation.tsx`, `web/src/i18n.ts`):**
  - Жёсткие барьеры совместимости: проверка `embedding_length == projection_dim` (`dimMismatch`) и базового семейства `llm_variant` на сервере (`template`/`validate`) и динамически в UI при ручной смене энкодера; проверка размерности/размера LLM (`wrongEncoderSize`, Z-Image отклоняет Qwen3 0.6B/8B); исключение `sd15/sd3-turbo-*step` из Qwen-ускорителей и чистого `taesd` из SDXL; статус `compatibilityStatus: "unknown"` (без отметки `★`) для файлов неизвестной архитектуры; fallback поиска файлов в `trusted_roots`.
  - `discover_extra_recipes()` сопоставляет варианты `flux1-dev`, `flux1-schnell`, `flux2-klein-4b`/`9b` строго по `_detect_model_variant()` и не подставляет `flux1-dev` для неоднозначных файлов.
  - В `Generation.tsx` введена единая функция `resolvePreset()`: при отсутствии Full VAE пресеты `Quality`/`Balanced` отключены с подсказкой `Требуется полноценный VAE`, а при наличии только Lightning подпись и применяемые параметры честно указывают `Lightning · 8 ш.`.
- **P2-10, P2-11, P3 (`backend/server_info.py`, `backend/monitor.py`, `web/src/Monitor.tsx`, `web/src/ServerStatus.tsx`, `tests/browser.py`, `.github/workflows/ci.yml`):**
  - `server_info.py` проверяет `SHA256SUMS` для **всех** присутствующих бинарников (`sd-server` и `sd-cli`), отклоняет симлинки/выход за каталог, читает пассивные манифесты (`BUILD_INFO.json`/`VERSION`) и никогда не запускает `--version` у неактивных или непроверенных бинарников; дополнительно возвращает `gpuBlock`.
  - `Sampler.sample()` вычисляет синхронный `swapActivity = swapIn + swapOut` для точного пика в `Monitor.tsx`; расширена подсказка `seedHelp` (RU/EN).
  - Исправлен `tests/browser.py` (`[role="progressbar"][aria-valuenow]:not([aria-valuenow="0"])`, центрирование `summary.last` при проверке перекрытия `.launch`, поддержка `PLAYWRIGHT_EXECUTABLE_PATH`); в `.github/workflows/ci.yml` добавлены `node --test tests/perf_chart.test.mjs`, `tests/browser_review_fixes.py` и `tests/browser_ux_components.py`.
- **Проверено на `hs` (`~/dh-work`) и живом сервисе (`0.1.7-review-fixes`):**
  - `bash -n deploy/install.sh` — OK.
  - `uvx ruff check backend tests engine` — **All checks passed!**
  - `uvx ruff format --check backend tests engine` — **40 files left unchanged**.
  - `npm --prefix web run typecheck` — **0 ошибок**; `node --test tests/perf_chart.test.mjs` — **4/4 passed**; `npm --prefix web run build` — **built in 394ms**.
  - `uv run --locked pytest -q` — **90 passed in 56.04s** (включая новый регрессионный набор `backend/test_review_v017.py` по всем пунктам P1, P2-1..P2-10, P3).
  - `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python tests/browser.py` — **OK** (`Two clients... PNG OK`, `layout OK 1366×768`, `390×844`, `2048×1152`).
  - `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python -m pytest -q tests/browser_gallery.py tests/browser_external.py tests/browser_acceptance.py tests/browser_review_fixes.py tests/browser_ux_components.py` — **7 passed in 48.88s** (включая новый тест честности пресетов P2-8).
  - Прогон чистой установки/обновления/отката/удаления из CI (`deploy/install.sh` `--dry-run`, `v1`, `v2`, `--rollback -> v1`, `--uninstall` с сохранением БД и `config.env`) — **PASSED**.
  - Развёрнут релиз `0.1.7-review-fixes` (`sudo -n bash deploy/install.sh --source /home/kyasu/dh-work --version 0.1.7-review-fixes`): создан проверенный pre-migrate бэкап `0.1.6-ux-components`, `diffusionhub.service` `active`, `uvicorn` слушает `192.168.0.100:8000` (`GET /api/auth` → `200`, unauthenticated `/api/config` → `401`), `vega-current/bin/sd-server` — `127.0.0.1:8370`, `SHA256SUMS` (`vega-current`, `vanilla`) `OK`, SQLite `user_version=9` + `integrity_check=ok` + `gallery_purges` + `queue.gallery_revision`, 0 ошибок в `journalctl`. На живых реальных весах `hs` (`sd-server`) подтверждён точный автоподбор без ошибок для `wai`, `janku`, `qwen` и `zimage`, а также пассивная инвентаризация движков (`SERVER_ENGINES`: `vega-current` активен с версией `400a530`, неактивные сборки не запускались, `checksumOk=true`).

### 10. Воспроизведение проблемы прогресса и таймингов на `hs` (`0.1.7-review-fixes`, `vega-current 400a530`)
- Проверен живой стенд `hs` (Ubuntu 26.04.1 LTS, Ryzen 5 5500U, Vega 7, 146 GiB свободно, активный `diffusionhub.service` `0.1.7-review-fixes`, `vega-current/bin/sd-server` на `127.0.0.1:8370`, `--params-backend disk --max-ram 8 --max-vram 5 --vae-tiling`, `GGML_VK_DISABLE_F16` выключен).
- Изучены исходники закреплённой ревизии `stable-diffusion.cpp` `400a530` (`/tmp/sdcpp-400a530`): `src/dgl/models/model_base.cpp`, `src/dgl/run_events.cpp`, `src/dgl/ops/predictor.cpp`, `src/dgl/ops/sampling_observer.cpp`, `src/dgl/models/lora.cpp`, `src/model_loader.cpp`, `examples/server/async_jobs.cpp`, `examples/server/model_catalog.cpp`.
- Выполнено 9 последовательных прогонов (1 смена модели + 2 повтора на каждую из 3 моделей) напрямую через активный managed `sd-server` (`/tmp/dh-repro-stage1.py` → `/tmp/dh-repro-stage1.json`, опрос `0.2 с` + имитация `External.poll` `1.0 с`, сверка с `managed-sd-server.log` и системными счётчиками без сброса кэша):
  - **WAI Illustrious v8 (`wai-sdxl-flex`, 1024×1024, DMD2 4 ш., CFG 1, `lcm/discrete`, Full VAE + tiling):**
    - прогон 1 (смена модели, `reused=False`): `104.17 с` (`sample 60.06 с`, `vae_decode 40.50 с`); при опросе `1 с` интерфейс показывал `preparing` («Подготовка и загрузка модели») **`62.20 с`**, `generating` («Генерация») **`40.87 с`**, шагов замечено **`[]`**;
    - прогоны 2–3 (повторы, `reused=True`, `conditioning cache hit`): `97.46 с` / `97.39 с` (`sample 57.11 / 56.98 с`, `vae_decode 39.88 / 39.92 с`); при опросе `1 с` — `preparing` **`56.58 / 56.55 с`**, `generating` **`39.79 / 39.75 с`**, шагов **`[]`**; `io_read` `6.82–15.47 GiB`, `LoRA apply mode: forward`.
  - **Z-Image Turbo v2 (`z-image-turbo-v2-q8`, 768×768, 8 ш., CFG 1, `euler/discrete`, FLUX AE + tiling):**
    - прогон 1 (смена модели, `reused=False`): `313.83 с` (`sample 290.76 с`, `vae_decode 20.14 с`); при опросе `1 с` — `preparing` **`216.49 с`** (3 мин 36 с), `sampling` **`76.12 с`** (только шаги `[2..7]`, шаги `0` и `1` не видны), `generating` **`19.29 с`**;
    - прогоны 2–3 (повторы, `reused=True`, `conditioning cache hit`): `314.00 с` / `312.74 с` (`sample 293.41 / 291.92 с`, `vae_decode 20.16 / 20.60 с`); при опросе `1 с` — `preparing` **`202.84 / 210.30 с`**, `sampling` **`89.72 / 80.76 с`** (`[2..7]`), `generating` **`20.34 с`**; `io_read` **`28.15–32.67 GiB`** за генерацию, `proc_majflt` `38.7k–47.0k`.
  - **Qwen-Image 2.1 Omni v0.2 (`qwen-image-21`, 1024×1024, 4-step LoRA, 4 ш., CFG 1, `euler`, Full VAE + tiling):**
    - прогон 1 (смена модели, `reused=False`): `431.24 с` (`sample 312.69 с`, `vae_decode 113.11 с`); при опросе `1 с` — `preparing` **`317.13 с`** (5 мин 17 с), `generating` **`112.81 с`**, шагов **`[]`**;
    - прогоны 2–3 (повторы, `reused=True`, `conditioning cache hit`): `425.63 с` / `425.42 с` (`sample 312.62 / 311.15 с`, `vae_decode 112.44 / 113.84 с`); при опросе `1 с` — `preparing` **`311.78 / 310.56 с`**, `generating` **`111.84 / 112.91 с`**, шагов **`[]`**; `io_read` `9.17–15.68 GiB`.
- **Подтверждённые первопричины:**
  1. `Model::ExecutionScope` (`src/dgl/models/model_base.cpp:54`) вызывается внутри `predict_model` уже после `begin_sample(total)` и перезаписывает `stage` с `"sampling"` на `"preparing"` (при этом `pass` остаётся `1`).
  2. В режиме `--params-backend disk` сегментированное выполнение на каждом шаге вызывает `model_loader.cpp:1571` (`pretty_bytes_progress` → `RunEvents::report_loading`), мгновенно перезаписывая `stage="sampling"` на `stage="loading"` (`unit="tensors"`), а `backend/external.py` отображал и `preparing`, и `loading` в `preparing` («Подготовка и загрузка модели»), скрывая почти всё или всё время семплирования.
  3. Во время декодирования VAE с `--vae-tiling` движок шлёт `stage="tiling"` (`unit="tiles"`), который не обрабатывался в `backend/external.py` и падал в `"generating"` («Генерация»).
  4. Повторное использование модели по совпадению рецепта и файлов (`set_current_model`, `examples/server/model_catalog.cpp:849`) подтверждено (`revision` не росла на повторах, срабатывал `conditioning cache hit`), но `--params-backend disk` продолжает потоково перечитывать веса на каждом шаге (`7–33 GiB` на прогон) и принудительно включает `LoRA apply mode: forward` (`src/dgl/models/lora.cpp:32`), замедляя WAI DMD2 на `~15–18 с`.
- Проверена актуальная версия WAI-illustrious-SDXL (Civitai ID `827184`): последняя официальная версия — **v17.0** (`modelVersionId 2883731`, файл `WAI-Nsfw-Illustrious-17.safetensors`, `6 938 040 682` байт, FP16 SafeTensor, SHA-256 `f116b0c78ff441467b0cdc8f1936e1ed18ea31e9997c7b132b1b8db533f0bd04`).

### 11. Исправление прогресса/таймингов, оптимизация Qwen/Z-Image, WAI v17.0 и деплой `0.1.8-progress-wai`
- **Патч движка и точный трекинг прогресса (`engine/patches-current/sd-progress-timing.patch`, `engine/upstream.lock`, `backend/migrations/010.sql`, `backend/{external,worker,store,history,main}.py`, `web/src/{Queue,main,Gallery,Art,i18n,style}.tsx/.ts/.css`):**
  - Добавлен минимальный воспроизводимый патч `sd-progress-timing.patch` (SHA-256 `08eea053...`, `src/dgl/ops/prompt.cpp`, `examples/server/async_jobs.{h,cpp}`): `prompt_encoding`, сохранение `stage="sampling"` и `completed/total/pass` поверх вложенных `preparing`/`loading` (`substage`), запись `step_ms` и непересекающихся `progress.timings`. Сборка `vega-current` пересобрана на `hs` (`sd-cli` `3178d1de...`, `sd-server` `fb6627d0...`, `check-conv.sh` `N=1`/`N=2` OK, `SHA256SUMS` OK, `vanilla` не затронута, прежняя `vega-current` сохранена в `/tmp/vega-current-prev-backup`).
  - В `backend/external.py` реализован `ProgressTracker` (поддерживает и патченый, и немодифицированный внешний `sd-server`): защита `sampling → preparing/loading → sampling`, честный ETA (только после подтверждённых шагов), разделение `loading` / `preparing` / `prompt` / `sampling` / `decoding` (`tiling`) / `saving` (`encoding`), отделение `queue_wait_ms` от `execution_ms`, сохранение `timings` в `jobs` (миграция `010.sql`) и `history.Record` (старые записи без `timings` открываются штатно).
  - На странице генерации и в «Технических сведениях» галереи выводится полное время и раскрываемая разбивка этапов (RU/EN + мобильная вёрстка).
  - Живой smoke-прогон на `hs` (WAI v8 DMD2 4 ш., 1024×1024) подтвердил: вместо `62.2 с` сплошной «подготовки» и `0` шагов в UI отображаются `waiting` (`82 мс`) → `loading` (`4.66 с`, `tensors`) → `sampling` (`59.25 с`, шаги `1/4..4/4`, ETA `54 → 32.5 → 15.3 с`, `nested_loading_ms = 58.88 с`) → `decoding` (`39.36 с`, `tiles 0/49..49/49`) → `saving` (`0.19 с`); учтено `99.93%` (`103.55 / 103.62 с`).
- **Оптимизация Qwen 2.1 и Z-Image на реальном `sd-server` (`backend/benchmark.py`, подробно в [docs/HARDWARE.md](HARDWARE.md) §6):**
  - `backend/benchmark.py` расширен поддержкой `zimage`, однофайлового SDXL (`-m`, `builtin_vae`/TAESDXL), `execution_mode=auto|server|cli`, `--attn-type`/`--params-backend`, PID-телеметрии и явного флага `mixed_execution_paths` (предупреждение в `web/src/Performance.tsx`).
  - **Qwen 2.1 Omni v0.2 (1024×1024, 4 ш., Full VAE, 4 прогона: 1+3):** база (`disk`, `attn=auto`) медиана **`423.98 с`** (разброс `0.48 с`); `off,diffusion=flash` `427.56 с` (нет выигрыша, `auto` уже включает Vulkan FA); `disk,diffusion=cpu` медиана **`413.17 с`** (**−2.6%**, битово идентично, RAM `11.03 GiB`); `--auto-fit on` `413.31 с` (RAM `13.00 GiB` — слишком близко к 14 GiB). Опциональные режимы (`disk`): **`TAEQI2.1`** медиана **`312.01 с`** (**−26.4%**, декод `1.71 с`), черновик **`768×768`** (Full VAE) медиана **`220.20 с`** (**−48.1%**).
  - **Z-Image Turbo v2 (768×768, 8 ш., FLUX AE, 4 прогона: 1+3):** база (`disk`, `attn=auto`) медиана **`309.80 с`** (разброс `2.08 с`); `off,diffusion=flash` `310.10 с` (нет выигрыша); `--auto-fit on` медиана **`285.48 с`** (**−7.9%**, `#2/#3 = 285.1 с`, `io_read 0.00 GiB`, `majflt 0–1`, битово идентично, RAM `11.06 GiB`). Опциональные режимы (`disk`, FLUX AE): **6 шагов** медиана **`239.24 с`** (**−22.8%**), **4 шага** медиана **`167.49 с`** (**−45.9%**). `TAEF1` на `hs` не установлен.
  - В `/etc/diffusionhub/config.env` безопасным универсальным дефолтом сохранён `DIFFUSIONHUB_SD_RESIDENCY=disk` (запас ~6 GiB RAM при переключении всех моделей); сырые JSON-отчёты сохранены в `/var/lib/diffusionhub/benchmarks/stage3-qwen-zimage/`.
- **Подключение WAI Illustrious v17.0 рядом с v8 и визуальное сравнение (`backend/components.py`, `backend/profiles.py`, `backend/history.py`, `web/src/Generation.tsx`, `web/src/format.ts`, подробно в [docs/MODELS.md](MODELS.md)):**
  - Загружен и проверен по SHA-256 официальный `/var/lib/diffusionhub/models/checkpoints/WAI-Nsfw-Illustrious-17.safetensors`, создан рецепт `/var/lib/diffusionhub/models/recipes/wai-illustrious-v17.json` (профиль `recipe_wai-illustrious-v17`, `builtinVae=True`, без подмены внешним VAE/CLIP). Исправлено затенение пользовательского рецепта скрытым legacy-профилем `dmd2` в `discover_extra_recipes()`; `Generation.tsx` переведён на архитектуру/возможности рецепта (неизвестная архитектура не считается SDXL).
  - Выполнено 20 последовательных прогонов сравнения WAI v8 vs WAI v17.0 на `sd-server` (`disk`, 1024×1024, 5 сцен DMD2 `seed 424242`, 2 сцены DMD2 `seed 20261231`, 2 сцены стандарт 20 ш. CFG 5 `euler_a/discrete`, плюс проверочные запуски v17.0 с Lightning 8-step `149.0 с` и DMD2+TAESDXL `60.0 с`). Оригиналы PNG, параметры JSON и 4 контакт-листа сохранены в `/var/lib/diffusionhub/benchmarks/wai-comparison/`. Обе версии сохранены рядом.
- **Полная верификация и обратимый деплой `0.1.8-progress-wai` на `hs`:**
  - `bash -n deploy/install.sh` — OK.
  - `uvx ruff format --check backend tests engine` (`42 files`) и `uvx ruff check backend tests engine` — **All checks passed!**
  - `uv run --locked pytest -q` — **98 passed in 64.75s** (включая новый `backend/test_progress_and_wai.py`).
  - `npm --prefix web run typecheck` — **0 ошибок**; `node --test tests/perf_chart.test.mjs` — **4/4 passed**; `npm --prefix web run build` — **built in 438ms**.
  - `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python tests/browser.py` — **OK** (`1366×768`, `390×844`, `2048×1152`).
  - `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python -m pytest -q tests/browser_gallery.py tests/browser_external.py tests/browser_acceptance.py tests/browser_review_fixes.py tests/browser_ux_components.py tests/browser_progress_and_wai.py` — **8 passed in 51.56s**.
  - Развёрнут релиз `0.1.8-progress-wai` (`sudo bash deploy/install.sh --source /home/kyasu/dh-work --version 0.1.8-progress-wai`): создан проверенный pre-migrate бэкап `pre-migrate-0.1.8-progress-wai-20261231T204408Z-119331`, `diffusionhub.service` и `stable-diffusion.service` `active`, `uvicorn` слушает `192.168.0.100:8000`, `vega-current/bin/sd-server` — строго `127.0.0.1:8370`, `SHA256SUMS` (`vega-current`, `vanilla`, `/var/lib/diffusionhub/models`) `OK`, SQLite `user_version=10` + `integrity_check=ok` (`jobs.enqueued_at`, `jobs.timings`), `GET / -> 200`, `GET /api/auth -> 200`, `GET /api/config (unauth) -> 401`, в живом каталоге присутствуют `wai`, `recipe_wai-illustrious-v17`, `qwen`, `zimage`, `janku` (`errors={}`), в `journalctl` 0 ошибок.

## Пропущено

- **Janku v5** не скачивался, не обновлялся и не включался в аппаратные прогоны (совместимость проверена автотестами и живым каталогом) — согласно условию задачи.
- **TAEF1 для Z-Image** не устанавливался и не бенчмаркался, так как файл отсутствует в каталогах `hs`, а FLUX AE уже занимает лишь ~20.2 с (6.5% времени генерации).
- `git commit`, `git push`, слияние веток и публикация релиза не выполнялись без явной команды пользователя.

## Заблокировано / Ограничения

- **Лицензия DMD2:** загруженная экспериментальная LoRA `tianweiy/DMD2` имеет лицензию `CC-BY-NC-4.0` (только некоммерческое использование).
- **16 ГБ общей памяти APU (14 GiB доступно в ОС):** `--auto-fit on` ускоряет Z-Image на −7.9%, но на Qwen 2.1 доводит потребление RAM до `13.0 GiB`, поэтому безопасным дефолтом сервиса оставлен `DIFFUSIONHUB_SD_RESIDENCY=disk`.
- **Выбор между WAI v8 и WAI v17.0:** обе модели оставлены установленными; окончательный выбор остаётся за владельцем после просмотра листов сравнения в `/var/lib/diffusionhub/benchmarks/wai-comparison/sheets/`.

## Следующий шаг

- Владельцу оценить контакт-листы сравнения WAI v8 vs WAI v17.0 и при желании закоммитить изменения в Git.
