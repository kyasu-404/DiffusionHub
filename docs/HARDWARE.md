# Аппаратные проверки на мини-ПК (Ryzen 5 5500U / Vega 7)

Этот документ перечисляет проверки, которые можно выполнить только на целевом оборудовании с реальным AMD iGPU Vega 7, драйвером Vulkan (`radv`), 16 ГБ общей памяти DDR4, 32 ГБ swap и весами моделей.

## 1. Инвентаризация до изменений

1. Зафиксировать текущую версию и SHA-256 бинарников `/opt/stable-diffusion/bin/{sd-server,sd-cli}` и конфигурацию `stable-diffusion.service` (без вывода `api-key` и приватных промптов/изображений).
2. Проверить доступ к `/dev/dri/renderD128` под непривилегированной группой `render`:
   ```bash
   sudo -g render env VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json vulkaninfo --summary
   ```
3. Проверить датчики `amdgpu` и `k10temp` в `/sys/class/drm/card*/device/` и `/sys/class/hwmon/` (busy %, GTT, VRAM, температуры, частоты) и убедиться, что мониторинг DiffusionHub корректно выбирает PCI-адрес без привязки к `card0`.
4. Проверить каталог весов `/var/lib/stable-diffusion/models` и доступные рецепты (`/sdcpp/v1/recipes`, `/sdcpp/v1/model-files`).

## 2. Проверка в режиме external

1. Запустить DiffusionHub на свободном порту `127.0.0.1` в режиме `external`, указав адрес работающего `sd-server` и ключ через окружение.
2. Выполнить контрольную генерацию WAI (и отдельно Janku, Qwen) с фактическим профилем и зафиксированным `seed`.
3. Подтвердить по логам `sd-server`, что вычисления идут на Vulkan-устройстве (`RADV RENOIR`), а не на CPU.
4. Проверить:
   - разбивку времени (загрузка, текст, шаги, VAE, запись);
   - пики RAM, GTT, swap и температуры (не складывать RAM и GTT);
   - сохранение результата при закрытой вкладке браузера;
   - индексацию в галерее и «Восстановить параметры» / «Повторить с тем же seed».

## 3. Проверка режима managed и изолированных сборок

1. Собрать изолированные бинарники Vulkan в `/opt/diffusionhub/engines/`:
   - `vanilla/`: актуальный чистый `400a530` (`sd-server`, `sd-cli`, `SHA256SUMS`);
   - `experimental/`: контрольный чистый `4c870cc` + `a5915eb` (`sd-cli`, `SHA256SUMS`);
   - `vega/`: модифицированный `4c870cc` + `a5915eb` + 4 проверенных патча (`sd-cli`, `SHA256SUMS`).
2. **Никогда не загружать две модели одновременно в 16 ГБ RAM.** Перед переключением с `stable-diffusion.service` на `managed` или CLI-бенчмарки остановить внешний сервис.
3. Запустить DiffusionHub в режиме `managed` с `/var/lib/stable-diffusion/models` (подключённым без копирования), проверить готовность, генерацию и корректную остановку дочернего `sd-server`.

## 4. Сравнительные замеры и безопасность железа

1. Провести короткие серии с изменением одного параметра (VAE tiling, Flash Attention, CLIP на CPU, LoRA).
2. Провести A/B-сравнение `experimental` (A) и `vega` (B) строго на одной ревизии (`4c870cc` + `a5915eb`), одних и тех же весах, разрешении, шагах и `seed`.
3. Сравнить изображения по SSIM и PSNR, проверить отсутствие NaN/артефактов.
4. Немедленно прерывать серию при перегреве (порог `--max-temp`), зависании GPU или признаках OOM/swap-шторма.

## 5. Результаты этапа 11 (1024×1024, `hs`, Vega 7, `seed=424242`, `fp16: 1`, `--diffusion-fa`)

Все испытания выполнены последовательно (строго 1 генерация за раз), с `--vae-tiling` для полного VAE (аварийный режим без tiling не повторялся), нативным Vulkan FP16 (`fp16: 1`) и без изменения BIOS, параметров ядра, GTT, лимитов мощности, частот, напряжений или RyzenAdj. **RAM и GTT используют общую память APU DDR4 и никогда не суммируются.**

### 5.1. Сводная таблица времени по этапам и визуального качества

#### WAI Illustrious v8 (раздельные Diffusers-веса SDXL, 1024×1024, 4 шага)

| Конфигурация | Сборка | Декодер | LoRA / сэмплер / CFG | Итого | Загр. | Текст | Шаги | VAE | Ускор. | T пик | Качество / SSIM vs база |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `wai_vanilla_vae` | `vanilla` | Full VAE (tiled) | нет · `euler_a/discrete` · CFG 5 | 155.11 с | 3.02 с | 3.38 с | 84.08 с | 66.49 с | 1.00× | 65.0 °C | база |
| `wai_vanilla_tae` | `vanilla` | TAESDXL (финал) | нет · `euler_a/discrete` · CFG 5 | 93.77 с | 1.80 с | 3.48 с | 82.97 с | 6.18 с | 1.65× | 68.0 °C | SSIM 0.6638 / 19.45 dB |
| `wai_vega_vae` | `vega-current` | Full VAE (tiled) | нет · `euler_a/discrete` · CFG 5 | **109.30 с** | 3.20 с | 3.45 с | **65.28 с** | **38.91 с** | **1.42×** | 71.0 °C | **SSIM 0.9689 / 34.79 dB** |
| `wai_vega_tae` | `vega-current` | TAESDXL (финал) | нет · `euler_a/discrete` · CFG 5 | **71.90 с** | 3.40 с | 3.40 с | 64.77 с | **1.97 с** | **2.16×** | 71.0 °C | SSIM 0.9736 vs `vanilla+tae` |
| `wai_vega_lightning_vae` | `vega-current` | Full VAE (tiled) | Lightning · `euler/sgm_uniform` · CFG 1 | 85.44 с | 4.00 с | 2.25 с | 41.89 с | 38.92 с | 1.82× | 72.1 °C | мягко на 4 ш. (обучена на 8 ш.) |
| `wai_vega_lightning_tae` | `vega-current` | TAESDXL (финал) | Lightning · `euler/sgm_uniform` · CFG 1 | 48.70 с | 4.40 с | 2.25 с | 42.36 с | 1.97 с | 3.19× | 69.3 °C | мягко на 4 ш. |
| `wai_vega_dmd2_euler_vae` | `vega-current` | Full VAE (tiled) | DMD2 · `euler/sgm_uniform` · CFG 1 | 86.64 с | 4.20 с | 2.25 с | 42.47 с | 39.62 с | 1.79× | 71.0 °C | перенасыщено / cel-эффект |
| `wai_vega_dmd2_lcm_vae` | `vega-current` | Full VAE (tiled) | DMD2 · **`lcm/discrete`** · CFG 1 | **86.72 с** | 4.40 с | 2.25 с | **42.30 с** | 39.82 с | **1.79×** | 69.4 °C | **чётко, естественно, без артефактов** |
| `wai_vega_dmd2_lcm_tae` | `vega-current` | TAESDXL (финал) | DMD2 · **`lcm/discrete`** · CFG 1 | **48.65 с** | 4.40 с | 2.27 с | **42.16 с** | **1.97 с** | **3.19×** | 70.1 °C | чётко; SSIM 0.7142 / 17.59 dB vs DMD2+VAE (лёгкий сдвиг тона) |

#### Janku v5 (раздельные Diffusers-веса SDXL, 1024×1024, 4 шага)

| Конфигурация | Сборка | Декодер | LoRA / сэмплер / CFG | Итого | Загр. | Текст | Шаги | VAE | Ускор. | T пик | Качество / SSIM vs база |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `janku_vanilla_vae` | `vanilla` | Full VAE (tiled) | нет · `euler_a/discrete` · CFG 5 | 149.37 с | 3.02 с | 3.57 с | 83.76 с | 61.02 с | 1.00× | 69.0 °C | база |
| `janku_vanilla_tae` | `vanilla` | TAESDXL (финал) | нет · `euler_a/discrete` · CFG 5 | 94.53 с | 2.81 с | 3.42 с | 83.91 с | 6.16 с | 1.58× | 70.0 °C | SSIM 0.7145 / 20.53 dB |
| `janku_vega_vae` | `vega-current` | Full VAE (tiled) | нет · `euler_a/discrete` · CFG 5 | **108.30 с** | 1.85 с | 3.45 с | **63.65 с** | **39.21 с** | **1.38×** | 71.0 °C | **SSIM 0.9707 / 31.82 dB** |
| `janku_vega_tae` | `vega-current` | TAESDXL (финал) | нет · `euler_a/discrete` · CFG 5 | **71.44 с** | 2.61 с | 3.32 с | 64.35 с | **1.97 с** | **2.09×** | 71.0 °C | SSIM 0.9651 vs `vanilla+tae` |
| `janku_vega_lightning_vae` | `vega-current` | Full VAE (tiled) | Lightning · `euler/sgm_uniform` · CFG 1 | 86.67 с | 4.03 с | 2.26 с | 41.94 с | 39.99 с | 1.72× | 70.9 °C | дымка/мягко на 4 ш. |
| `janku_vega_dmd2_euler_vae` | `vega-current` | Full VAE (tiled) | DMD2 · `euler/sgm_uniform` · CFG 1 | 86.06 с | 4.40 с | 2.28 с | 42.25 с | 39.36 с | 1.74× | 69.0 °C | переконтраст |
| `janku_vega_dmd2_lcm_vae` | `vega-current` | Full VAE (tiled) | DMD2 · **`lcm/discrete`** · CFG 1 | **86.20 с** | 4.40 с | 2.26 с | **42.36 с** | 39.20 с | **1.73×** | 69.1 °C | **резко, чисто, детально** |
| `janku_vega_dmd2_lcm_tae` | `vega-current` | TAESDXL (финал) | DMD2 · **`lcm/discrete`** · CFG 1 | **49.08 с** | 4.20 с | 2.26 с | **42.55 с** | **1.97 с** | **3.04×** | 69.0 °C | **SSIM 0.8815 / 25.80 dB** vs DMD2+VAE (почти неотличимо) |

#### Qwen-Image 2.1 GGUF (1024×1024, 4 шага, CFG 1, `euler/discrete`, 4-step LoRA)

| Конфигурация | Сборка | Декодер | Итого | Загр. | Текст | Шаги | VAE | Ускор. | T пик | Качество / SSIM vs база |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen_vanilla_vae` | `vanilla` | Full VAE (tiled) | 443.54 с | 6.65 с | 5.17 с | 315.55 с | 121.20 с | 1.00× | 73.0 °C | база |
| `qwen_vanilla_tae` | `vanilla` | TAEQI2.1 (финал) | **317.60 с** | 6.20 с | 4.93 с | 310.36 с | **1.07 с** | **1.40×** | 73.0 °C | **SSIM 0.9250 / 26.43 dB** (визуально почти неотличимо) |
| `qwen_vega_vae` | `vega-current` | Full VAE (tiled) | **429.52 с** | 5.27 с | 4.12 с | 309.75 с | 113.39 с | 1.03× | 74.0 °C | **SSIM 1.0000 (побитово идентично)** |
| `qwen_vega_tae` | `vega-current` | TAEQI2.1 (финал) | **317.49 с** | 5.41 с | 4.16 с | 310.75 с | **0.51 с** | **1.40×** | 74.0 °C | **SSIM 0.9250 / 26.43 dB** (побитово идентично `vanilla+tae`, TAE в 237× быстрее Full VAE) |

### 5.2. Диагностика памяти, PSI, page faults, swap и дискового I/O

| Профиль / замер | Мин. MemAvailable | Процесс PSS / RSS | GTT пик (общая с RAM) | Swap (in / out стр.) | Major faults (proc / sys) | Memory PSI some / full | Диск I/O чтение |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wai_vanilla_vae` | 4.06 GiB | 4.03 / 4.03 GiB | 5.81 GiB | 0 / 43 757 | 47 / 62 | 127.8 / 127.6 ms | 5.42 GiB |
| `wai_vega_vae` | 4.03 GiB | 3.93 / 3.93 GiB | 5.82 GiB | 107 / 50 524 | 123 / 213 | 168.2 / 167.7 ms | 5.70 GiB |
| `wai_vega_dmd2_lcm_vae` | 2.69 GiB | 4.36 / 4.36 GiB | 6.82 GiB | 2 / 0 | 10 / 17 | 117.9 / 117.9 ms | 5.14 GiB |
| `wai_vega_dmd2_lcm_tae` | 2.70 GiB | 4.32 / 4.32 GiB | 6.82 GiB | 4 / 0 | 2 / 3 | 180.4 / 180.4 ms | 4.96 GiB |
| `janku_vanilla_vae` | 4.08 GiB | 4.03 / 4.03 GiB | 5.81 GiB | 2 196 / 3 426 | 407 / 438 | 119.6 / 119.5 ms | 6.42 GiB |
| `janku_vega_dmd2_lcm_vae` | 2.59 GiB | 4.36 / 4.36 GiB | 6.82 GiB | 0 / 0 | 0 / 1 | 95.2 / 95.2 ms | 5.13 GiB |
| `janku_vega_dmd2_lcm_tae` | 2.68 GiB | 4.28 / 4.28 GiB | 6.82 GiB | 0 / 0 | 0 / 1 | 85.2 / 85.2 ms | 4.81 GiB |
| `qwen_vanilla_vae` | 6.57 GiB | 0.91 / 0.91 GiB | 5.58 GiB | 47 / 1 | 21 / 310 | 85.6 / 85.6 ms | 9.49 GiB |
| `qwen_vega_vae` | 6.52 GiB | 0.90 / 0.90 GiB | 5.59 GiB | 4 / 0 | 29 / 178 | 55.6 / 55.6 ms | 6.56 GiB |
| `qwen_vega_tae` | 7.06 GiB | 0.79 / 0.80 GiB | 5.59 GiB | 0 / 0 | 2 / 24 | 43.9 / 43.9 ms | 6.60 GiB |

**Выводы диагностики памяти:**
- Ни один прогон не испытал swap-шторма или OOM: `proc_swap_peak = 0` у всех процессов `sd-cli`, Memory PSI за всю 1–7-минутную генерацию составил лишь `44–180 мс` (`avg10 ≤ 1.09%`), минимальная `MemAvailable` держалась в безопасных пределах `2.59–7.06 GiB`.
- Высокий `io_read_bytes` (`2.9–9.5 GiB`) отражает потоковое чтение весов модели с диска/page-cache в режиме `--params-backend disk`; на прогретом кэше при повторных запусках major page faults и swap-активность падают почти до нуля (`0/0` стр., `0–2` major faults).
- Температура CPU/GPU стабильно держалась в диапазоне `65–74 °C` (значительно ниже порога троттлинга и аварийного стопа `90 °C`).

### 5.3. Повторные A/B-замеры (3× чередование, WAI DMD2 `lcm/discrete`, 1024×1024, 4 шага, CFG 1)

| Конфигурация | Итого медиана (мин–макс / разброс) | Шаги медиана | VAE медиана | T пик макс | Ускор. vs `vanilla + Full VAE` | Детерминизм / качество |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `vanilla` + Full VAE | 125.35 с (118.52–135.03 с / **16.51 с**) | 52.73 с | 68.10 с | 69.4 °C | 1.00× | нестабильная автопроба `conv_direct` (разброс 16.5 с) |
| **`vega-current` + Full VAE** | **86.59 с** (86.04–86.71 с / **0.66 с**) | **42.56 с** | **39.41 с** | **67.0 °C** | **1.448×** | **побитово идентично во всех 3 повторах (`SSIM = 1.0`)** |
| `vanilla` + TAESDXL | 61.55 с (60.94–62.36 с / 1.42 с) | 55.46 с | 1.62 с | 68.0 °C | 2.037× | стабильный TAE, но дрейф шагов UNet |
| **`vega-current` + TAESDXL** | **48.51 с** (48.38–48.62 с / **0.25 с**) | **41.99 с** | **1.97 с** | 69.0 °C | **2.584×** (**1.269×** vs `vanilla+TAE`) | **идентично во всех 3 повторах, разброс 0.25 с** |

> **Ключевое наблюдение по разбросу:** у `vanilla 400a530` из-за слишком малых форм `{32, 64}` / `{16, 128}` в автопробе `conv_direct.cpp` движок случайно переключается между `direct` и `im2col` от запуска к запуску (`118.5 → 125.4 → 135.0 с`), тогда как патч `sd-conv-probe.patch` в `vega-current` делает выбор `im2col` полностью детерминированным (разброс `0.25–0.66 с`, побитово воспроизводимый PNG и ускорение **1.45×** на Full VAE / **1.27×** на TAESDXL).

### 5.4. Рекомендации и три профиля для каждой модели

По умолчанию в сервисе сохранены проверенные рабочие настройки (`DIFFUSIONHUB_ENGINE=vanilla`, полноценный VAE с `--vae-tiling`, нативный `fp16: 1`). Экспериментальные сборка `vega-current`, TAE и профили DMD2 подключаются пользователем явно и не назначаются основными автоматически.

| Модель | Максимальное качество | Сбалансированный | Максимальная скорость |
| --- | --- | --- | --- |
| **WAI Illustrious v8 (SDXL)** | Full VAE (`vae_tiling=on`), 20–24 шага, CFG 5, `euler_a / discrete`, без ускоряющей LoRA | Full VAE (`vae_tiling=on`), **DMD2 4-step LoRA**, 4 шага, CFG 1, `lcm / discrete` (~86.7 с на `vega-current`) | **TAESDXL** (финальный декодер), **DMD2 4-step LoRA**, 4 шага, CFG 1, `lcm / discrete` (~48.7 с на `vega-current`, **3.2×**; учесть лёгкий сдвиг палитры у anime-VAE) |
| **Janku v5 (SDXL)** | Full VAE (`vae_tiling=on`), 20–24 шага, CFG 5, `euler_a / discrete`, без ускоряющей LoRA | Full VAE (`vae_tiling=on`), **DMD2 4-step LoRA**, 4 шага, CFG 1, `lcm / discrete` (~86.2 с на `vega-current`) | **TAESDXL** (финальный декодер), **DMD2 4-step LoRA**, 4 шага, CFG 1, `lcm / discrete` (~49.1 с на `vega-current`, **3.0×**, SSIM 0.88 vs Full VAE) |
| **Qwen-Image 2.1 (GGUF)** | Full VAE (`vae_tiling=on`), 8-step LoRA (8 шагов, CFG 1, `euler / discrete`) | Full VAE (`vae_tiling=on`), 4-step LoRA (4 шага, CFG 1, `euler / discrete`, ~430–444 с) | **TAEQI2.1** (финальный декодер, **0.51–1.07 с** вместо 121 с!), 4-step LoRA (4 шага, CFG 1, `euler / discrete`, **~317.5 с**, SSIM 0.925 — наилучший баланс экономии времени и визуальной точности) |

## 6. План отката

- Приложение DiffusionHub: `sudo bash deploy/install.sh --rollback` откатывает релиз и совместимый pre-migration бэкап SQLite из `/var/lib/diffusionhub/backups/`.
- Возврат к исходному сервису владельца:
  ```bash
  sudo systemctl stop diffusionhub.service
  sudo systemctl start stable-diffusion.service
  ```
- Удаление DiffusionHub (`sudo bash deploy/install.sh --uninstall`) сохраняет `/var/lib/diffusionhub`, `/etc/diffusionhub` и `/var/lib/stable-diffusion/models`.
