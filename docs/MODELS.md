# Дополнительные веса и рецепты DiffusionHub (этап 11)

Исходный каталог весов `/var/lib/stable-diffusion/models` и установка `/opt/stable-diffusion` не изменяются. Все дополнительные облегчённые декодеры (TAE), экспериментальные LoRA и гибкие рецепты размещены в отдельном каталоге `/var/lib/diffusionhub/models` и подключаются к управляемому `sd-server` дополнительным аргументом `--model-dir` через переменную `DIFFUSIONHUB_EXTRA_MODELS_DIRS=/var/lib/diffusionhub/models`.

## Загруженные веса

| Компонент | Назначение | Источник (репозиторий и коммит) | Лицензия | Локальный путь на `hs` | Размер | SHA-256 |
| --- | --- | --- | --- | --- | ---: | --- |
| TAESDXL (`taesdxl.safetensors`) | Облегчённый финальный декодер для SDXL (WAI Illustrious v8, Janku v5) | [madebyollin/taesdxl](https://huggingface.co/madebyollin/taesdxl) @ `b20258aaef75ef61e659c1e0f14f251cf0ad153e` (`diffusion_pytorch_model.safetensors`) | MIT | `/var/lib/diffusionhub/models/vae_approx/taesdxl.safetensors` | 9.4 MiB | `ff4824aca94dd6111e0340fa749347fb74101060d9712cb5ef1ca8f1cf17502f` |
| TAEQI2.1 (`taeqi2_1.safetensors`) | Облегчённый финальный декодер для Qwen-Image 2.1 | [madebyollin/taeqi2_1](https://huggingface.co/madebyollin/taeqi2_1) @ `5d62f11fee0068b4df7bd699ddab685e32174010` (`taeqi2_1.safetensors`) | MIT | `/var/lib/diffusionhub/models/vae_approx/taeqi2_1.safetensors` | 30 MiB | `6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e` |
| DMD2 SDXL 4-step LoRA | Экспериментальная 4-шаговая ускоряющая LoRA для SDXL при CFG 1 | [tianweiy/DMD2](https://huggingface.co/tianweiy/DMD2) @ `be22767697a1f3ca656b73c776e15fa335c86c6c` (`dmd2_sdxl_4step_lora_fp16.safetensors`) | CC-BY-NC-4.0 | `/var/lib/diffusionhub/models/loras/dmd2_sdxl_4step_lora_fp16.safetensors` | 376 MiB | `b3d9173815a4b595991c3a7a0e0e63ad821080f314a0b2a3cc31ecd7fcf2cbb8` |
| WAI Illustrious v17.0 (FP16 Checkpoint) | Актуальная официальная версия WAI-illustrious-SDXL рядом с v8 (встроенные CLIP-L/G и VAE) | [Civitai model 827184 / v17.0 (`modelVersionId 2883731`)](https://civitai.red/models/827184?modelVersionId=2883731) (`WAI-Nsfw-Illustrious-17.safetensors`) | Fair AI Public License 1.0-SD (Civitai) | `/var/lib/diffusionhub/models/checkpoints/WAI-Nsfw-Illustrious-17.safetensors` | 6.46 GiB (`6 938 040 682` Б) | `f116b0c78ff441467b0cdc8f1936e1ed18ea31e9997c7b132b1b8db533f0bd04` |

> **Примечание о лицензии DMD2:** веса `tianweiy/DMD2` распространяются под лицензией **CC-BY-NC-4.0** (только некоммерческое использование). Существующая LoRA владельца (`sdxl_lightning_8step_lora.safetensors`) и исходные веса **WAI Illustrious v8** в `/var/lib/stable-diffusion/models` не изменялись и сохранены рядом с v17.0.

## Совместимость со `stable-diffusion.cpp 400a530`

- **TAESDXL и TAEQI2.1:** оба декодера полностью поддерживаются ревизией `400a530` как **финальный декодер** (флаг CLI `--taesd` / слот `tae` в `sd-server`, без флага `--tae-preview-only`). В логах `sd-cli`/`sd-server` это подтверждается загрузкой весов декодера (`VAE weights: 4.7 MiB` для TAESDXL против `160 MiB` у полного SDXL VAE; `15.0 MiB` для TAEQI2.1 против `242 MiB` у полного Qwen VAE) и ускорением этапа декодирования в 10–237×. `TAEF1` для Z-Image на `hs` не установлен (FLUX AE уже занимает ~20 с).
- **Гибкие рецепты для раздельных весов SDXL (v8 / Janku):**
  - `/var/lib/diffusionhub/models/recipes/wai-sdxl-flex.json`
  - `/var/lib/diffusionhub/models/recipes/janku-sdxl-flex.json`
  - Определяют `slots`: `diffusion_model`, `clip_l`, `clip_g`, `vae` (опц.), `tae` (опц.) с условием `required_any: [["vae", "tae"]]`, не привязывая жёстко `vae` в `recipe.models`, чтобы выбор слота `tae` в UI действительно заменял полный VAE при финальном декодировании.
  - По умолчанию в интерфейсе сохранён полноценный VAE (`decoder = auto -> vae`) и `vae_tiling = on`; пользователь выбирает `Полноценный VAE`, `Облегчённый TAE` или `Авто` индивидуально для каждой модели.
- **Рецепт для однофайлового чекпойнта WAI Illustrious v17.0:**
  - `/var/lib/diffusionhub/models/recipes/wai-illustrious-v17.json` (на базе `sdxl-checkpoint`, профиль в UI `recipe_wai-illustrious-v17`, `size_multiple: 64`).
  - Слот `model` привязан к `@5d5a3604216002f1/checkpoints/WAI-Nsfw-Illustrious-17.safetensors` без `clip_l`/`clip_g` и без внешнего `vae` override (`decoder.builtinVae = true`, `autoSlot = "builtin"`); опционально доступен слот `tae` (`TAESDXL`) и ускорители `DMD2 4-step` / `Lightning 8-step`.
  - Внутренние веса v17.0: 100% FP16 (`model: 1680`, `conditioner: 587`, `first_stage_model: 248`); в v8 — раздельные FP16-компоненты Diffusers (`unet: 1680`, `clip_l: 196`, `clip_g: 517`, `vae: 248`).
- **DMD2 LoRA на WAI (v8 и v17.0) и Janku v5:** подтверждена работоспособность при `CFG 1`, `4 steps` со связкой **`lcm` + `discrete`**. На обеих версиях WAI проверено фактическое применение LoRA (`LoRA apply mode: forward` в режиме `--params-backend disk`). Обе версии WAI сохранены рядом, выбор оставлен владельцу.
