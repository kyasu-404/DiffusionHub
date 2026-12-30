# Дополнительные веса и рецепты DiffusionHub (этап 11)

Исходный каталог весов `/var/lib/stable-diffusion/models` и установка `/opt/stable-diffusion` не изменяются. Все дополнительные облегчённые декодеры (TAE), экспериментальные LoRA и гибкие рецепты размещены в отдельном каталоге `/var/lib/diffusionhub/models` и подключаются к управляемому `sd-server` дополнительным аргументом `--model-dir` через переменную `DIFFUSIONHUB_EXTRA_MODELS_DIRS=/var/lib/diffusionhub/models`.

## Загруженные веса

| Компонент | Назначение | Источник (репозиторий и коммит) | Лицензия | Локальный путь на `hs` | Размер | SHA-256 |
| --- | --- | --- | --- | --- | ---: | --- |
| TAESDXL (`taesdxl.safetensors`) | Облегчённый финальный декодер для SDXL (WAI Illustrious v8, Janku v5) | [madebyollin/taesdxl](https://huggingface.co/madebyollin/taesdxl) @ `b20258aaef75ef61e659c1e0f14f251cf0ad153e` (`diffusion_pytorch_model.safetensors`) | MIT | `/var/lib/diffusionhub/models/vae_approx/taesdxl.safetensors` | 9.4 MiB | `ff4824aca94dd6111e0340fa749347fb74101060d9712cb5ef1ca8f1cf17502f` |
| TAEQI2.1 (`taeqi2_1.safetensors`) | Облегчённый финальный декодер для Qwen-Image 2.1 | [madebyollin/taeqi2_1](https://huggingface.co/madebyollin/taeqi2_1) @ `5d62f11fee0068b4df7bd699ddab685e32174010` (`taeqi2_1.safetensors`) | MIT | `/var/lib/diffusionhub/models/vae_approx/taeqi2_1.safetensors` | 30 MiB | `6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e` |
| DMD2 SDXL 4-step LoRA | Экспериментальная 4-шаговая ускоряющая LoRA для SDXL при CFG 1 | [tianweiy/DMD2](https://huggingface.co/tianweiy/DMD2) @ `be22767697a1f3ca656b73c776e15fa335c86c6c` (`dmd2_sdxl_4step_lora_fp16.safetensors`) | CC-BY-NC-4.0 | `/var/lib/diffusionhub/models/loras/dmd2_sdxl_4step_lora_fp16.safetensors` | 376 MiB | `b3d9173815a4b595991c3a7a0e0e63ad821080f314a0b2a3cc31ecd7fcf2cbb8` |

> **Примечание о лицензии DMD2:** веса `tianweiy/DMD2` распространяются под лицензией **CC-BY-NC-4.0** (только некоммерческое использование). Существующая LoRA владельца (`sdxl_lightning_8step_lora.safetensors`) не заменялась и остаётся доступной без изменений.

## Совместимость со `stable-diffusion.cpp 400a530`

- **TAESDXL и TAEQI2.1:** оба декодера полностью поддерживаются ревизией `400a530` как **финальный декодер** (флаг CLI `--taesd` / слот `tae` в `sd-server`, без флага `--tae-preview-only`). В логах `sd-cli`/`sd-server` это подтверждается загрузкой весов декодера (`VAE weights: 4.7 MiB` для TAESDXL против `160 MiB` у полного SDXL VAE; `15.0 MiB` для TAEQI2.1 против `242 MiB` у полного Qwen VAE) и ускорением этапа декодирования в 10–237×.
- **Гибкие рецепты для раздельных весов SDXL:**
  - `/var/lib/diffusionhub/models/recipes/wai-sdxl-flex.json`
  - `/var/lib/diffusionhub/models/recipes/janku-sdxl-flex.json`
  - Определяют `slots`: `diffusion_model`, `clip_l`, `clip_g`, `vae` (опц.), `tae` (опц.) с условием `required_any: [["vae", "tae"]]`, не привязывая жёстко `vae` в `recipe.models`, чтобы выбор слота `tae` в UI действительно заменял полный VAE при финальном декодировании.
  - По умолчанию в интерфейсе сохранён полноценный VAE (`decoder = auto -> vae`) и `vae_tiling = on`; пользователь выбирает `Полноценный VAE`, `Облегчённый TAE` или `Авто` индивидуально для каждой модели.
- **DMD2 LoRA на WAI Illustrious v8 и Janku v5:** подтверждена работоспособность на раздельных весах SDXL при `CFG 1`, `4 steps` со связкой **`lcm` + `discrete`** (чистое, резкое изображение 1024×1024 без артефактов, тогда как `euler + sgm_uniform` даёт перенасыщение, а установленная 8-шаговая `sdxl_lightning_8step_lora` на 4 шагах остаётся недоденойженной). В интерфейсе добавлены отдельные экспериментальные профили `WAI Illustrious v8 · DMD2` и `Janku v5 · DMD2` без замены основных профилей.
