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

## 5. План отката

- Приложение DiffusionHub: `sudo bash deploy/install.sh --rollback` откатывает релиз и совместимый pre-migration бэкап SQLite из `/var/lib/diffusionhub/backups/`.
- Возврат к исходному сервису владельца:
  ```bash
  sudo systemctl stop diffusionhub.service
  sudo systemctl start stable-diffusion.service
  ```
- Удаление DiffusionHub (`sudo bash deploy/install.sh --uninstall`) сохраняет `/var/lib/diffusionhub`, `/etc/diffusionhub` и `/var/lib/stable-diffusion/models`.
