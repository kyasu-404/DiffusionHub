# Состояние DiffusionHub

Все этапы **01–10** выполнены и проверены, включая аппаратные испытания на целевом мини-ПК `hs` (Ubuntu 26.04.1 LTS, Ryzen 5 5500U, Vega 7 `RADV RENOIR`, Mesa 26.2.4, 14 GiB RAM + 32 GiB swap). Приложение развёрнуто рядом с исходной установкой в `/opt/diffusionhub`, `/var/lib/diffusionhub` и `/etc/diffusionhub`.

| Этап | Задача | Статус |
| --- | --- | --- |
| 01 | Рабочее приложение с симулятором | Выполнен |
| 02 | Очередь, переживающая закрытие вкладки | Выполнен |
| 03 | Подключение официального sd-server | Выполнен |
| 04 | Форма генерации и профили трёх моделей | Выполнен (+ раздельные SDXL-рецепты) |
| 05 | Галерея и восстановление параметров | Выполнен (+ режим `managed`) |
| 06 | Вход по LAN и мониторинг AMD | Выполнен |
| 07 | Воспроизводимые сборки и проверка патчей Vega | Выполнен |
| 08 | Бенчмарки сборок и профилирование | Выполнен |
| 09 | Поставка, установка, обновление и проверка с нуля | Выполнен |
| 10 | Диагностика и аппаратные испытания на мини-ПК | Выполнен |

## Этапы 08–10 · Проверено

### Код, тесты, линтеры и сборка (на `hs` в `~/dh-work`)
- `uv run --locked pytest -q` — **55 passed** (0 warnings), включая `backend/test_benchmark.py` (SSIM/PSNR на известных PNG, парсер логов с пропусками, расписание A/B, перегрев, отмена, CSV/JSON-экспорт, CLI и API) и `backend/test_managed.py` (верификация `SHA256SUMS`, запрет симлинков/path traversal, жизненный цикл `sd-server`, ключ `0600`, ограниченный перезапуск `managedCrashed`, раздача статики SPA с одного адреса).
- `uvx ruff check backend tests engine` и `uvx ruff format --check backend tests engine` — **0 ошибок** (31 файл).
- `npm --prefix web ci && npm --prefix web run typecheck && npm --prefix web run build` — **0 ошибок**, статическая сборка `web/dist` (369 мс).
- `PLAYWRIGHT_EXECUTABLE_PATH=/usr/bin/google-chrome-stable uv run --locked python -m pytest -q tests/browser_acceptance.py` (Google Chrome `159.0.8154.112`) — **1 passed (12.73 s)**: вход по паролю → постановка задания → закрытие и повторное открытие вкладки → галерея → восстановление параметров → повтор с тем же seed → раздел «Производительность» (фикстура с бейджем `FIXTURE`).
- Изолированный тест установщика `deploy/install.sh` во временном каталоге (`--dry-run` → `v1` → сохранение пользовательского `config.env` при обновлении на `v2` + pre-migration бэкап SQLite → `--rollback` на `v1` с восстановлением БД → `--uninstall` с сохранением БД и конфигурации) — **успешно**.

### Изолированные Release Vulkan-сборки на `hs` (GCC 15.2.0, CMake 4.2.3, Ninja 1.13.2, Vulkan 1.4.341, `glslc` shaderc 2026.1)
- `/opt/diffusionhub/engines/vanilla/` (`current`, `400a530` + `1b15aef`):
  - `bin/sd-cli` SHA-256 `0b1c665a98c71abcd93dabf059bd2b03c258ef71019d41292c6b8e10afe9e015`
  - `bin/sd-server` SHA-256 `0a712647681e5b2c46f55198d8ce02c06eb56f42925672c69cba9bf53a12a999`
  - Проверены `sha256sum -c SHA256SUMS`, `--help` и `tests.sd_read`.
- `/opt/diffusionhub/engines/experimental/` (`historical` чистый контроль A, `4c870cc` + `a5915eb`):
  - `bin/sd-cli` SHA-256 `49076e582610af6977197ae651c7697a3c4f730e46eb35ce013e100312f9c28b`
  - Проверены `sha256sum -c SHA256SUMS`, `--help`, `engine/check-conv.sh` (N=1, N=2).
- `/opt/diffusionhub/engines/vega/` (`vega` патченный B, `4c870cc` + `a5915eb` + 4 патча `conv`, `fa64`, `im2col`, `tiles`):
  - `bin/sd-cli` SHA-256 `200e7a8eec2e33f31e7a423c1dbc79d77a53a849d7f7f6672f0eea966e301348`
  - Проверены `sha256sum -c SHA256SUMS`, `--help`, `engine/check-conv.sh` (N=1, N=2).

### Развёртывание на `hs`
- Выполнена установка `0.1.0-stage09` и обновление до `0.1.1-stage10` через `sudo bash deploy/install.sh` (с сохранённым pre-migration бэкапом `/var/lib/diffusionhub/backups/pre-migrate-0.1.1-stage10/database.sqlite3` и записью `previous=0.1.0-stage09` для мгновенного отката).
- Целевая структура: `/opt/diffusionhub/{backend,frontend,engines/{vanilla,vega,experimental}}`, `/var/lib/diffusionhub/{database.sqlite3,outputs,thumbnails,trash,benchmarks,backups}`, `/etc/diffusionhub/config.env`.
- Веса `/var/lib/stable-diffusion/models` подключены в режиме чтения без копирования; исходная установка `/opt/stable-diffusion` и её unit `stable-diffusion.service` не изменялись (остановлены по разрешению владельца, возвращаются командой `sudo systemctl stop diffusionhub.service && sudo systemctl start stable-diffusion.service`).
- `diffusionhub.service` активен на `127.0.0.1:8000` под непривилегированным пользователем `diffusionhub` (`SupplementaryGroups=render`, `DeviceAllow=/dev/dri/renderD128 rw`), режим `managed` (`vanilla 400a530`, нативный `fp16: 1`), живой мониторинг читает AMD GPU `0000:04:00.0` и `k10temp`.

### Аппаратные замеры на Vega 7 (`hs`, Mesa 26.2.4 `RADV RENOIR`, seed `424242`)

| Сценарий | Движок / режим | Итого | Загрузка | Текст | Шаги | VAE | RAM / GTT / Swap пик | Темп. пик | Отличие (SSIM / PSNR) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| WAI 1024×1024, 4 ш., CFG 5 (`vae_tiling=on`) | `external` owner `400a530` (`fp16: 1`) | 152.4 с (DGL 147.4 с) | — | 4.58 с | 82.95 с | 58.74 с | 9.52 / 6.94 / 0.03 GiB | 59.3 °C | контроль |
| WAI 1024×1024, 4 ш., CFG 5 (`vae_tiling=on`, FA) | `vanilla 400a530` CLI (`fp16: 1`) | **149.78 с** | 1.84 с | 3.52 с | 82.58 с | 62.67 с | 11.60 / 5.81 / 2.57 GiB | 68.0 °C | база серии 3 |
| WAI 1024×1024, 4 ш., CFG 5 (`vae_tiling=off`) | `vanilla 400a530` CLI (`fp16: 1`) | **сбой на 95.9 с** | 2.43 с | 3.40 с | 83.33 с | **ErrorDeviceLost** | 11.21 / 5.81 / 2.57 GiB | 68.0 °C | падение GPU на VAE |
| WAI 1024×1024, 4 ш., CFG 5 (`--clip-on-cpu`) | `vanilla 400a530` CLI (`fp16: 1`) | 151.29 с | 1.82 с | 4.38 с | 83.04 с | 62.84 с | 11.49 / 5.80 / 2.57 GiB | 74.9 °C | 0.7942 / 25.31 dB |
| WAI 1024×1024, 4 ш., CFG 5 (`GGML_VK_DISABLE_F16=1`) | `vanilla 400a530` CLI (`fp16: 0`) | 249.98 с | 2.00 с | 5.06 с | 168.36 с | 75.14 с | 11.62 / 4.85 / 2.57 GiB | 66.0 °C | 0.7683 / 25.07 dB |
| WAI 1024×1024, 4 ш., CFG 1 + SDXL-Lightning LoRA | `vanilla 400a530` CLI (`fp16: 1`) | **115.97 с** | 4.43 с | 2.34 с | 51.83 с | 60.12 с | 12.25 / 6.82 / 2.57 GiB | 65.0 °C | другая схема CFG 1 |
| Janku v5 1024×1024, 4 ш., CFG 5 (`vae_tiling=on`) | `vanilla 400a530` CLI (`fp16: 1`) | **149.37 с** | 3.00 с | 3.56 с | 84.73 с | 59.70 с | 9.80 / 5.81 / 3.43 GiB | 69.0 °C | база Janku |
| Janku v5 1024×1024, 4 ш., CFG 5 (`fp16: 0`) | `managed 400a530` (`fp16: 0`) | 263.26 с | — | 7.54 с | 177.56 с | 76.00 с | 10.39 / 5.36 / 2.57 GiB | 57.1 °C | 0.8422 / 22.97 dB |
| Qwen-Image 2.1 GGUF + 4-step LoRA, 1024×1024, 4 ш. | `vanilla 400a530` CLI (`fp16: 1`) | **446.33 с** | 6.48 с | 5.13 с | 317.01 с | 122.49 с | 7.65 / 5.58 / 3.43 GiB | 73.0 °C | база Qwen |
| Qwen-Image 2.1 GGUF + 4-step LoRA (`fp16: 0`) | `managed 400a530` (`fp16: 0`) | 701.84 с | — | 5.75 с | 534.59 с | 159.78 с | 9.24 / 5.85 / 2.57 GiB | 68.3 °C | 0.7600 / 18.49 dB |
| A/B `4c870cc` чистый A (Z-Image Q8_0, 768×768, 4 ш.) | `experimental` (`4c870cc+a5915eb`) | 212.53 с | 12.10 с | 2.97 с | 175.78 с | 32.07 с | 8.43 / 6.82 / 3.43 GiB | 72.0 °C | база A |
| A/B `4c870cc` патченный B (Z-Image Q8_0, 768×768, 4 ш.) | `vega` (`4c870cc+a5915eb+4 patches`) | **183.77 с** | 10.81 с | 2.34 с | 154.76 с | 25.00 с | 8.42 / 6.82 / 3.43 GiB | 72.0 °C | **SSIM 1.0000 (идентично)** |

## Пропущено

- Замер `TAESDXL` vs обычный VAE: файл `taesdxl` отсутствует в `/var/lib/stable-diffusion/models/vae/`.
- Профиль `DMD2` на реальных весах: адаптер DMD2 не установлен на сервере (установлен `sdxl_lightning_8step_lora.safetensors`).
- Настройка живого Nginx/TLS и пароля владельца на `hs`: оставлены за владельцем (пример в [deploy/nginx-lan.conf](../deploy/nginx-lan.conf), команда пароля в [README.md](../README.md)). До настройки пароля сервис слушает только `127.0.0.1:8000`.
- Длинные серии из ≥3 повторов A/B с чередованием (~30+ минут на серию) и публикация релиза / слияние веток не запускались без отдельного согласования.
- `tests/browser_gallery.py`, `tests/browser_external.py`, `tests/browser.py` не перепрогонялись с системным Chrome (эти старые скрипты вызывают встроенный браузер Playwright, загрузка которого с `cdn.playwright.dev` недоступна с `hs`); приёмочный сценарий `tests/browser_acceptance.py` выполнен в реальном Google Chrome.

## Заблокировано / Ограничения

- Историческая пара `4c870cc + a5915eb` (`experimental` vs `vega`) не загружает разделённые Diffusers-веса SDXL (`wai/unet.safetensors` + `clip_l` + `clip_g` + `vae`): завершается с `get sd version from file failed: ''`. Для парного A/B на `4c870cc` использован установленный на сервере GGUF (`z_image_nsfw_v2-Q8_0.gguf`, подтверждено ускорение 1.16× при SSIM 1.0). Чтобы применить эти патчи к WAI/Janku (разделённые веса SDXL) и `sd-server`, требуется отдельный перенос патчей `tiles`/`fa64`/`conv`/`im2col` на актуальную ветку `400a530 + 1b15aef`.
- На Vega 7 отключение `--vae-tiling` при 1024×1024 приводит к `vk::Queue::submit: ErrorDeviceLost` на этапе VAE decode; оставлять `--vae-tiling` всегда включённым.

## Следующий шаг

1. При желании владельца задать локальный пароль (`backend.password`) и подключить Nginx HTTPS по [deploy/nginx-lan.conf](../deploy/nginx-lan.conf) для доступа по LAN.
2. По отдельному запросу — перенести проверенные патчи Vega (`tiles`, `conv`, `im2col`, `fa64`) на базу `400a530 + 1b15aef` (чтобы ускорить и SDXL WAI/Janku, и Qwen, и `sd-server`) и прогнать длинную серию ≥3 повторов.
