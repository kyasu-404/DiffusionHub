# DiffusionHub

Локальный веб-интерфейс и менеджер генерации изображений поверх [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) для домашнего сервера на интегрированной графике AMD (Vulkan/RADV) без внешних облачных зависимостей.

## Возможности

- **Генерация и очередь:** профили **WAI Illustrious v8** (SDXL), **Janku v5** (SDXL) и **Qwen-Image 2.1** (GGUF), серии 1–16 с автоинкрементом seed, пауза, перестановка, отмена и переживание закрытия вкладки (SQLite + SSE).
- **Выбор декодера и ускорители:** для каждой модели доступен выбор финального декодера (**Авто**, **Полноценный VAE**, **Облегчённый TAE** — `TAESDXL` и `TAEQI2.1`, по умолчанию сохранён полный VAE), экспериментальные 4-шаговые профили **DMD2** (`lcm/discrete`, CFG 1) и пресеты *Максимальное качество / Сбалансированный / Максимальная скорость*.
- **Галерея и воспроизводимость:** хранение оригинальных PNG и JSON-снимков параметров, поиск по промптам/модели/LoRA/seed, избранное, коллекции, обратимая корзина, сравнение двух изображений, экспорт PNG без метаданных, «Восстановить параметры» и «Повторить с тем же seed».
- **Мониторинг и диагностика памяти:** телеметрия CPU/RAM/swap, AMD GPU (`amdgpu` busy %, GTT, VRAM, частоты, `k10temp`), Memory PSI (`/proc/pressure/memory`), major page faults и RSS/PSS/дисковый I/O процесса движка (RAM и GTT не суммируются).
- **Бенчмарки и сравнение сборок:** воспроизводимые серии (`existing`, `ab`, `sweep`), разбивка по этапам (`load/text/sample/vae/save`), расчёт SSIM/PSNR и сравнение сохранённых замеров и PNG прямо в интерфейсе.
- **Безопасность и интерфейс:** один владелец (Argon2id), cookie `HttpOnly` + `SameSite=Strict`, CSRF (`X-DH-CSRF` + `Origin`), запоминание устройства на 30 дней, по умолчанию `127.0.0.1:8000` (поддержка HTTPS через Nginx и opt-in режим домашней LAN по HTTP с ограничением подсети). Интерфейс RU/EN, тёмная/светлая тема, все шрифты и ассеты локальные.

## Архитектура и компоненты

```text
Браузер (LAN / localhost)
   │  HTTP / HTTPS (:8000, статика + /api/* + SSE)
   ▼
FastAPI + Uvicorn (backend/)  ◄──►  SQLite + outputs / thumbnails / benchmarks
   │  HTTP loopback (127.0.0.1:8370, Bearer-ключ 0600)
   ▼
Управляемый или внешний sd-server (stable-diffusion.cpp, Vulkan/RADV)
   ├── /var/lib/stable-diffusion/models   (общие веса, только чтение, без копирования)
   └── /var/lib/diffusionhub/models       (TAESDXL, TAEQI2.1, DMD2 LoRA, flex-рецепты)
```

| Слой | Стек и назначение |
| --- | --- |
| **Frontend** (`web/`) | React, TypeScript, Vite, Tailwind, shadcn/ui, Lucide, i18next (RU/EN), PhotoSwipe. Собирается в статику `web/dist` и отдаётся FastAPI с одного адреса. |
| **Backend** (`backend/`) | FastAPI, SQLite (миграции `001–007`), исполнитель очереди (`worker.py`), авторизация (`auth.py`), профили (`profiles.py`), режимы `managed` / `external` / `mock`, телеметрия (`monitor.py`), бенчмарки (`benchmark.py`). |
| **Движки** (`engine/`) | Воспроизводимая сборка изолированных Vulkan-бинарников (`engine/build.py`, `engine/upstream.lock`): чистая `vanilla` (`400a530 + 1b15aef`), экспериментальная `vega-current` (+7 патчей из `engine/patches-current/`), историческая A/B-пара `experimental` / `vega` (`4c870cc + a5915eb`). |
| **Развёртывание** (`deploy/`) | Идемпотентный `deploy/install.sh` (установка, обновление с бэкапом БД, `--rollback`, `--uninstall`), `systemd`-юнит `diffusionhub.service` под непривилегированным пользователем `diffusionhub` (`render`, `/dev/dri/renderD128`). |

Раскладка на сервере: `/opt/diffusionhub/{backend,frontend,engines/,releases/}`, `/var/lib/diffusionhub/{database.sqlite3,outputs,thumbnails,trash,benchmarks,backups,models}`, `/etc/diffusionhub/config.env`.

## Тестовый стенд и достигнутые результаты

Испытания проведены на реальном мини-ПК: **AMD Ryzen 5 5500U** (6C/12T), **Radeon Vega 7** (`RADV RENOIR`, Mesa `26.2.4`, Vulkan `1.4`, 512 MiB VRAM + 7.25 GiB GTT), **14 GiB доступной DDR4 + 32 GiB swap**, **Ubuntu Server 26.04.1 LTS**, нативный Vulkan FP16 (`fp16: 1`), `--vae-tiling` для полного VAE, разрешение **1024×1024**, `seed=424242`, 4 шага, без изменения BIOS, ядра, GTT и лимитов мощности.

| Модель (1024×1024, 4 ш.) | База (`vanilla` + Full VAE) | `vega-current` + Full VAE | Сбалансированный (`vega-current` + DMD2 + Full VAE) | Макс. скорость (`vega-current` + TAE) | Качество / примечание |
| --- | ---: | ---: | ---: | ---: | --- |
| **WAI Illustrious v8** (SDXL) | 155.1 с (VAE 66.5 с) | **109.3 с** (**1.42×**) | **86.6 с** (медиана 3×, разброс 0.66 с) | **48.5 с** (**3.19×**, TAE 1.97 с) | Full VAE: SSIM `0.969`; DMD2 `lcm/discrete` чётко на 4 ш. |
| **Janku v5** (SDXL) | 149.4 с (VAE 61.0 с) | **108.3 с** (**1.38×**) | **86.2 с** | **49.1 с** (**3.04×**, TAE 1.97 с) | Full VAE: SSIM `0.971`; DMD2+TAE vs VAE: SSIM `0.882` |
| **Qwen-Image 2.1** (GGUF, 4-step LoRA) | 443.5 с (VAE 121.2 с) | **429.5 с** (1.03×, **SSIM 1.0**) | 429.5 с | **317.5 с** (**1.40×**, TAE **0.51 с** — **237×**) | TAEQI2.1 vs Full VAE: **SSIM `0.925` / 26.4 dB** |

**Ключевые технические выводы:**
- Перенос 7 оптимизаций Vega на `400a530 + 1b15aef` (`vega-current`, включая исправление автопробы `conv_direct.cpp` для реальных диффузионных форм, где `im2col` быстрее `direct` в **2.01×**) ускорил SDXL на **1.38–1.45×** и снизил разброс времени с `16.5 с` до `0.25–0.66 с` при полной совместимости с разделёнными весами SDXL, Qwen GGUF и динамической сменой LoRA без перезапуска `sd-server`.
- Отключение `--vae-tiling` при 1024×1024 на Vega 7 приводит к `ErrorDeviceLost`, а отключение FP16 замедляет генерацию в `1.6–1.8×` — оба параметра зафиксированы в безопасном состоянии (`vae_tiling=1`, `disable_f16=0`).
- Во всех прогонах `proc_swap_peak = 0`, минимальная `MemAvailable` `2.6–7.1 GiB`, Memory PSI `≤ 0.47 с`, температуры `63–74 °C` (без троттлинга, OOM и swap-шторма).

## Быстрый старт

### Установка на Ubuntu Server 26.04 x86_64

```bash
# Проверка окружения без изменений
sudo bash deploy/install.sh --dry-run

# Установка (веса подключаются в режиме чтения без копирования)
sudo bash deploy/install.sh --mode managed --models-dir /var/lib/stable-diffusion/models

# Задание пароля владельца (12+ символов)
sudo -u diffusionhub env PYTHONPATH=/opt/diffusionhub/backend \
  DIFFUSIONHUB_DB=/var/lib/diffusionhub/database.sqlite3 \
  /opt/diffusionhub/backend/.venv/bin/python -m backend.password
sudo systemctl restart diffusionhub.service
```

Откат на предыдущий релиз и бэкап БД: `sudo bash deploy/install.sh --rollback`. Удаление кода с сохранением данных, БД и весов: `sudo bash deploy/install.sh --uninstall`.

### Локальная разработка (Linux)

```bash
./dev   # Vite на http://127.0.0.1:5173 + FastAPI на http://127.0.0.1:8000 (по умолчанию mock)
```

## Документация

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — архитектура backend, очереди, галереи, телеметрии и `managed`-режима
- [docs/HARDWARE.md](docs/HARDWARE.md) — аппаратные бенчмарки на Vega 7, диагностика памяти и профили моделей
- [docs/PATCHES.md](docs/PATCHES.md) — перенос патчей Vega (`vega-current`), анализ 7 оптимизаций и сборка движков
- [docs/MODELS.md](docs/MODELS.md) — источники, коммиты, лицензии и SHA-256 для TAESDXL, TAEQI2.1 и DMD2
- [docs/LAN.md](docs/LAN.md) — настройка пароля, домашняя LAN по HTTP (без Nginx) и переход на HTTPS
- [docs/ENGINE.md](docs/ENGINE.md) — контракт нативного API `sd-server`
- [docs/STATUS.md](docs/STATUS.md) — актуальный статус этапов, результаты проверок и следующий шаг
