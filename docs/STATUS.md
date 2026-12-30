# Состояние DiffusionHub

Все этапы **01–11** и настройка доступа по домашней локальной сети (HTTP без Nginx и HTTPS) выполнены и проверены на целевом мини-ПК `hs` (Ubuntu 26.04.1 LTS, Ryzen 5 5500U, Vega 7 `RADV RENOIR`, Mesa 26.2.4, 14 GiB RAM + 32 GiB swap, LAN `192.168.0.100/24`). Рабочие установки `/opt/stable-diffusion`, `/var/lib/stable-diffusion/models` и `/opt/diffusionhub/engines/vanilla` сохранены без изменений. Публикация релиза не выполнялась.

| Этап | Задача | Статус |
| --- | --- | --- |
| 01–07 | Ядро, очередь, `sd-server`, профили, галерея, LAN/мониторинг, сборки Vega | Выполнены |
| 08–10 | Бенчмарки, развёртывание `managed`, аппаратные испытания на `hs` | Выполнены |
| 11 | Оптимизация производительности на мини-ПК `hs` (TAE, DMD2, `vega-current`, память, сравнение) | Выполнен |
| LAN HTTP | Доступ исключительно из домашней подсети `192.168.0.0/24` по HTTP без Nginx/HTTPS | Выполнен |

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

## Пропущено

- Публикация релиза и слияние веток — не выполнялись.
- Автоматическое назначение `vega-current`, TAE или DMD2 настройками по умолчанию — оставлено за владельцем после проверки качества (в `/etc/diffusionhub/config.env` по умолчанию сохранён `DIFFUSIONHUB_ENGINE=vanilla`, в UI по умолчанию — полноценный VAE).
- Повтор заведомо аварийного прогона 1024×1024 без `--vae-tiling` — сознательно пропущен (подтверждено `ErrorDeviceLost` на этапе 10).
- Установка постоянного пароля владельца на `hs` — оставлена владельцу, чтобы не сохранять сторонний пароль в БД и логах.

## Заблокировано / Ограничения

- **Доступ по LAN до установки пароля владельца:** `diffusionhub.service` запущен на `http://192.168.0.100:8000`, но API намеренно отвечает `403`, пока владелец не задаст свой пароль на сервере `hs`.
- **Лицензия DMD2:** загруженная экспериментальная LoRA `tianweiy/DMD2` имеет лицензию `CC-BY-NC-4.0` (только некоммерческое использование).
- **Ускорение Qwen-Image 2.1 GGUF на `vega-current`:** на шагах диффузии (`Q4_K_S`) ускорение умеренное (~2%, `315.6 → 309.8 с`), так как Qwen упирается в квантованные ядра `MMQ`; основной выигрыш для Qwen даёт `TAEQI2.1` (`121.2 → 0.51–1.07 с`, суммарно `1.40×` при `SSIM 0.925`).

## Следующий шаг

1. На сервере `hs` задать свой пароль владельца (12+ символов):
   ```bash
   sudo -u diffusionhub env PYTHONPATH=/opt/diffusionhub/backend DIFFUSIONHUB_DB=/var/lib/diffusionhub/database.sqlite3 \
     /opt/diffusionhub/backend/.venv/bin/python -m backend.password
   ```
   После этого открыть `http://192.168.0.100:8000` с устройств домашней сети `192.168.0.0/24` (с возможностью «Запомнить это устройство на 30 дней»).
2. В разделе **Производительность** сравнить импортированные замеры этапа 11 и изображения 1024×1024; при желании переключить движок на экспериментальный `vega-current` можно одной строкой `DIFFUSIONHUB_ENGINE=vega-current` в `/etc/diffusionhub/config.env` + `sudo systemctl restart diffusionhub.service` (откат на `vanilla` — обратная замена).
