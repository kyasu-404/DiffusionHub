# Изолированные сборки Vega

Базы зафиксированы в [upstream.lock](../engine/upstream.lock). Значение `ls_tree_rz_sha256` — SHA-256 байтов `git ls-tree -rz HEAD`, включая режимы, пути, идентификаторы объектов и gitlinks. Сборщик сверяет commit, дерево, все gitlinks, LICENSE и выбранные патчи. Из подмодулей извлекается только GGML. Для актуального Vulkan дополнительно проверяется манифест архивов Shaderc, glslang, SPIRV-Tools и SPIRV-Headers. Их SHA-256 проверяет CMake GGML.

| Вариант | stable-diffusion.cpp | leejet/ggml | Назначение |
|---|---|---|---|
| current (`vanilla`) | [400a530](https://github.com/leejet/stable-diffusion.cpp/tree/400a53052b71177602590abfb33f8a39829d7d0a) | 1b15aef | чистый снимок master, CLI и сервер (основной по умолчанию) |
| vega-current | [400a530](https://github.com/leejet/stable-diffusion.cpp/tree/400a53052b71177602590abfb33f8a39829d7d0a) + `sd-conv-probe.patch`, `sd-progress-timing.patch` | 1b15aef + 6 патчей в `engine/patches-current/` | перенесённые оптимизации Vega + точный учёт прогресса/таймингов, CLI и сервер |
| historical | [4c870cc](https://github.com/leejet/stable-diffusion.cpp/tree/4c870cc60cd466427e4802d35a15b681ba9e4e90) | a5915eb | чистый контроль A, CLI |
| vega | тот же 4c870cc | a5915eb + четыре локальных патча | эксперимент B, CLI |

Исследованы [оба патча ayanoby](https://github.com/ayanoby/vega-igpu-diffusion/tree/19d8d0f7bc4564591d0fa9df042e3054740c1ed8/patches) и константы в `scripts/build.sh`. Указанные SHA совпали с gitlink исторического дерева. Автор коммитов патчей — ayanoby. README явно распространяет MIT на патчи. Сохранены [уведомления MIT](../engine/licenses) © 2026 ayanoby, © 2023 leejet и © 2023–2026 The ggml authors. Лицензии движка и GGML одинаковы в соответствующих парах. Включать эти уведомления при копировании. Перед поставкой бинарников отдельно собрать лицензии всех связанных библиотек, включая Apache-2.0 для стека Shaderc. Веса сюда не входят.

## Матрица применимости

Полные `ggml-vega.patch` и `sd-cpp.patch` проходят `git apply --check` только на исторической паре. Сборка B использует извлечённые вручную фрагменты первого патча. Каждый файл из [patches](../engine/patches) применим отдельно и вместе на a5915eb. Только conv и im2col также проходят текстовую проверку на 1b15aef. Перенос в current не выполнен. Для него нужен отдельный набор изменений, компиляция и сравнение с чистым current. Никакого `--3way`, применения с отказами или изменения установленного сервера.

Последний столбец задаёт проверки для допуска на оборудовании. Фактически выполненные проверки перечислены в [STATUS](STATUS.md).

| Изменение | Уже в upstream (400a530 + 1b15aef) | Затронутые модели | Зависит от | Риск | Тест |
|---|---|---|---|---|---|
| B · tiles, GCN matmul M 64×64 и L 128×128 | частично, отдельная настройка MMQ и large tile | SDXL, любые подходящие F16/F32 matmul | GCN без AMD proprietary, разрешение L, передача K в выбор и выравнивание, без SD_VK_TILE | неполные тайлы, выбор пайплайна | M/N 32, 64, 128, 320, 321, K по обе стороны 4096, сверить с CPU |
| B · conv, убрать cont/permute при N=1 | нет в ggml_conv_2d | SDXL UNet, VAE с im2col | единичная размерность batch, штатный reshape | порядок каналов | CPU N=1/2, затем Vulkan с padding и stride |
| B · im2col 64×64 | нет, прежний dispatch 512×1 | свёртки через GGML, кроме direct и 3D | два pipeline F32/F16, dispatch и GLSL вместе, 256 потоков, shared 64×65 float | хвосты, границы BDA, лимиты shared | чётные/нечётные CHW, stride/dilation, batch, BDA on/off |
| B · fa64, скалярная Flash Attention | код GQA изменён, точного варианта нет | SDXL WAI/Janku при head K=V=64, Q≥64 | 16×32, 128 потоков, split 4×4, ограничение shuffle внутри строки, проверка фактического блока GQA | смешение строк на wave64, маски | Q=63/64/4096, KV=77/512, GQA и сравнение с FA off |
| Отложено · group norm / norm + mul + add | есть RMS_NORM_MUL_ADD, другая операция | SDXL UNet/VAE, transformer | шаблоны графа, strides, push constants, регистрация и генератор обоих шейдеров | broadcast, eps, повторное использование выхода | группа отдельно от bias, сверка с unfused для разных групп и eps |
| Отложено · matmul + bias, gate/residual | есть отдельное слияние conv и bias | linear, im2col SDXL, часть DiT | matcher через views, alias, 5 bindings, split-K, GLSL epilogue и mul_mm_funcs | in-place перезапись, неверный bias после split-K | F16, quant, split-K, общий потребитель, LoRA on/off |
| Отложено · F16 FFN/активации и упаковка | штатные режимы точности, без этого упаковщика | FFN SDXL, отдельные пути Anima, Qwen/Kromoss | согласованные ABI и загрузчик sd.cpp + GGML | переполнение, несовместимость LoRA | NaN/Inf, ошибка против F32, смена LoRA |
| Вне B · KV-кэш, adaLN, RoPE, head 128/40, video, Q3_K, TAE, кэш промтов | отдельно не подтверждены | Anima, SD1, LTX/Wan и др. | модельные графы, время жизни буферов и файлов | устаревшие данные, память, приватность | отдельные регрессии по модели до переноса |

В fa64 оставлен штатный цикл проверки границ KV. В tiles исключена ветка для упакованных весов. Низкоуровневые изменения GGML выбираются по операциям и формам тензоров, поэтому могут затронуть и другие модели. В `src/core/ggml_extend.cpp` путь `ggml_ext_conv_2d` может уйти в direct и миновать im2col. Для Qwen-Image 2.1 GGUF с отдельной LoRA совпадение графа с Anima не установлено. Специализации Anima не переносились.

### Точность и LoRA

В полном sd-cpp.patch для Vulkan безусловно заменяется force_prec_f32 в FFN на масштаб 1/128. Флаг SD_VK_F16_ACT проверяется по наличию, даже строка 0 его включает. Оба изменения исключены. Для запуска через `engine/run.sh` дополнительно отключаются нативный Vulkan F16 и coopmat2. Это широкое ограничение, способное изменить доступные ядра. При прямом запуске бинарников действуют настройки самого upstream.

Упаковка из исходных патчей требует SD_VK_TILE=1, непрерывных двумерных F16 без view, K кратно 128, M кратно 64 и более восьми столбцов при умножении. Список кандидатов в model_manager.cpp построен по именам блоков. Проверка пустого loras_ при загрузке не гарантирует безопасность поздней смены LoRA. В apply_loras_to_params обновление тензора с GGML_TENSOR_FLAG_TILED_F16 возвращает ошибку, а путь mat-vec содержит assert. Для динамических LoRA нужны исходные неупакованные веса с начала загрузки. В B нет кода упаковки и соответствующего расширения ABI.

## Сборка и откат

Из корня репозитория в Linux с Git, Python ≥3.11, C++17, CMake ≥3.22.1, Ninja, OpenMP, Vulkan headers/loader, glslc и SPIRV-Headers. Требуется сеть для исходников. Каждый выходной каталог должен быть новым и вне репозитория. Добавить `--cpu` для сборки без Vulkan или `--smoke` для -O0 с NDEBUG. Не сравнивать скорость smoke-сборок.

```bash
set -e
lab=$(mktemp -d)
python3 engine/build.py audit "$lab/audit"
python3 engine/build.py current "$lab/current"
engine/run.sh "$lab/current/build/bin/sd-server" --help
engine/run.sh uv run --locked python -m tests.sd_read "$lab/current/build/bin/sd-server"
for v in historical vega; do
  python3 engine/build.py "$v" "$lab/$v"
  (cd "$lab/$v" && sha256sum -c SHA256SUMS)
  engine/check-conv.sh "$lab/$v/src" "$lab/$v/build"
  engine/run.sh "$lab/$v/build/bin/sd-cli" --help
done
# Откат эксперимента на чистый A
(cd "$lab/historical" && sha256sum -c SHA256SUMS)
engine/run.sh "$lab/historical/build/bin/sd-cli" --help
```

Нет установки и переключения сервисов. Для возврата к актуальной базе использовать путь из current. Контрольные суммы результатов относятся к конкретной сборке. Компилятор, системные пакеты и пути могут меняться. Для A/B нужен один toolchain и одинаковые параметры. Ручной workflow [engine.yml](../.github/workflows/engine.yml) проверяет сборки Vulkan без GPU и публикации.

### Контракт

В [историческом API](https://github.com/leejet/stable-diffusion.cpp/blob/4c870cc60cd466427e4802d35a15b681ba9e4e90/examples/server/api.md) есть capabilities, recipes, model-files, status, refresh, img_gen и jobs/cancel, но модель загружается отдельным POST models/load. Нет признака generation_model_selection и флагов --api-key-file, --no-media-view. В [актуальном контракте](ENGINE.md) выбор входит в запрос генерации, есть проверка ключа. Одинаковый префикс /sdcpp/v1 не гарантирует совместимость. A и B проверяются только через CLI. Защита external не ослабляется.

## Перенос патчей Vega на актуальную ревизию `400a530 + 1b15aef` (`vega-current`, этап 11)

На этапе 11 проведёны аудит upstream-изменений между `4c870cc + a5915eb` и `400a530 + 1b15aef` и модульный перенос оптимизаций в отдельный набор [engine/patches-current](../engine/patches-current), зафиксированный в `reviewed_current` файла [upstream.lock](../engine/upstream.lock). Рабочая сборка `/opt/diffusionhub/engines/vanilla` не изменялась; `vega-current` собрана и установлена рядом в `/opt/diffusionhub/engines/vega-current` (`sd-cli` и `sd-server`).

### Анализ всех 7 областей оптимизаций и исключение дублирования upstream

| Область оптимизации | Патч в `engine/patches-current/` | Статус в upstream `400a530 + 1b15aef` | Что перенесено / исключено |
| --- | --- | --- | --- |
| 1. GCN Matmul Tiles | `tiles.patch` (`3377ef28...`) | Частично (есть MMQ и базовый large tile, нет GCN dense F16/F32 тайлов 64×64 / 128×128 и K-aware селектора) | Перенесены GCN dense F16/F32 `m_warptile` 64×64 и `l_warptile` 128×128, `ggml_vk_amd_large_tile_supported` для F16/F32, K-aware `AMD_GCN` `matmul_tile_selector` и проброс `k=ne10`. Упаковка весов `SD_VK_TILE` исключена ради совместимости с динамическими LoRA. |
| 2. Fused Normalization | `norm-fusion.patch` (`49b5cc02...`) | Есть `RMS_NORM_MUL_ADD`, но нет `GROUP_NORM+MUL+ADD[+SILU]` и `NORM+MUL+ADD[+CAST_F16]` | Перенесены шейдеры `group_norm_mul_add.comp` и `norm_mul_add.comp`, генератор `vulkan-shaders-gen.cpp`, регистрация пайплайнов и безопасные графовые матчи (без перекрытия consumer-ов). |
| 3. Fused Matmul + Bias | `mm-bias-fusion.patch` (`1fa68b00...`) | Нет слияния bias в dense `mul_mm.comp` (есть отдельное слияние для direct conv) | Перенесён broadcast bias epilogue в `mul_mm.comp` с переиспользованием существующего Stream-K `binding = 3` и слотов push constants 28–30 при `!stream_k` (строго в пределах 128 байт Vulkan push constants; полностью совместимо с MMQ, Stream-K и динамическими LoRA). |
| 4. Устранение лишних копирований | `conv.patch` (`19a45bb7...`) | Нет оптимизации `ggml_conv_2d` при `N=1` | Убраны лишние `cont`/`permute` при `N=1` в `ggml_conv_2d` (проверено `engine/check-conv.sh` для `N=1` и `N=2`). |
| 5. Tiled `im2col` | `im2col.patch` (`c86c8cc5...`) | Прежний dispatch 512×1 без shared-memory тайлинга | Перенесены `im2col.comp` 64×64 (256 потоков, shared memory 64×65) и обновлённый Vulkan dispatch для F32/F16. |
| 6. Оптимизации свёрток (`conv_direct` автопроба) | `sd-conv-probe.patch` (`67bfa8f3...`) | В `400a530` добавлена автопроба `src/core/probe/conv_direct.cpp` на крошечных формах `{32, 64}` и `{16, 128}` (~0.6 мс) | **Ключевое аппаратное открытие:** игрушечные формы в автопробе `400a530` приводили к выбору `conv2d direct -> on` на `vega-current`, что запускало direct-свёртки на 496 GFLOPS/s вместо `im2col + mul_mat` на 1100–1170 GFLOPS/s и обходило патчи `conv`/`im2col`/`tiles`/`mm-bias-fusion`. Патч переводит пробу на реальные диффузионные формы `{64, 128}` и `{64, 256}` — на Vega 7 измерено `im2col 7.029 ms` против `direct 14.121 ms` (**2.01× быстрее**), после чего автопроба корректно выбирает `off`. |
| 7. Flash Attention для SDXL `D=64` | `fa64.patch` (`b5cf0986...`) | В `1b15aef` GQA-часть уже перенесена в upstream; скалярного GCN-тайла `D=64` нет | Перенесены скалярный `D=64` тайл 16×32 (128 потоков, `row_split=4`, `d_split=4`) и wave64-безопасный `row_reduce_size` в `flash_attn.comp`; дублирующий GQA-блок исключён. |
| 8. Точный прогресс и тайминги (`sd-server`) | `sd-progress-timing.patch` (`08eea053...`) | В `400a530` вложенные `preparing`/`loading` (`model_base.cpp:54`, `model_loader.cpp:1571`) перезаписывают `stage="sampling"` и скрывают шаги; нет агрегированных таймингов в `/sdcpp/v1/jobs/{id}` | Добавлен callback `prompt_encoding` в `src/dgl/ops/prompt.cpp`; в `examples/server/async_jobs.{h,cpp}` сохраняются `stage="sampling"`, `completed/total/pass` поверх вложенных `preparing`/`loading` (с отдельным полем `substage`), записываются `step_ms` и непересекающиеся `progress.timings` (`waiting_ms`, `preparing_ms`, `loading_ms`, `prompt_ms`, `sampling_ms`, `decoding_ms`, `encoding_ms`, `nested_loading_ms`, `nested_preparing_ms`). Внешний немодифицированный `sd-server` продолжает поддерживаться через `ProgressTracker` в `backend/external.py`. |

### Верификация и артефакты `vega-current` на `hs`

- Сборка: `python3 engine/build.py vega-current <out_dir>` (GCC 15.2.0, CMake 4.2.3, Ninja 1.13.2, Vulkan 1.4.341, `glslc` 2026.1).
- Установленные бинарники в `/opt/diffusionhub/engines/vega-current/` (с `sd-progress-timing.patch`):
  - `bin/sd-cli`: SHA-256 `3178d1de7c0a2a513e9c5cf9726551d0a2e147d8083259a2a965461d3c87b4d6`
  - `bin/sd-server`: SHA-256 `fb6627d0d7803392c180de4b325d23adae82b42299706d892bf021a039957ecb`
- Корректность ядер и прогресса: пройдены `engine/check-conv.sh` (`N=1`, `N=2`), `sha256sum -c SHA256SUMS` и живой прогон WAI v8 DMD2 на `sd-server` (сумма непересекающихся этапов `progress.timings` составила `103.55 с` при `engine_ms = 103.62 с`, шаги `1/4..4/4` и тайлы `0/49..49/49` без ложного отката в `preparing`).
- Контрольная сборка `/opt/diffusionhub/engines/vanilla` не изменялась (`sha256sum -c SHA256SUMS` OK); в `/etc/diffusionhub/config.env` по решению владельца активна `DIFFUSIONHUB_ENGINE=vega-current` (откат на `vanilla` — одна строка в `config.env` + `systemctl restart`).

### Фактическая проверка на Vega 7 (`hs`, этап 10)

- На целевом мини-ПК (Ryzen 5 5500U, Vega 7 `RADV RENOIR`, Mesa 26.2.4, GCC 15.2.0) собраны полные Release Vulkan-бинарники `experimental` (чистый A, `4c870cc + a5915eb`) и `vega` (патченный B, +4 патча) и проверены через `engine/check-conv.sh`.
- Разделённые Diffusers-веса SDXL (`wai/unet.safetensors` + `clip_l` + `clip_g` + `vae`) историческая база `4c870cc` не загружает (`get sd version from file failed: ''`); их поддержка появилась позже к `400a530`.
- На установленном GGUF `z_image_nsfw_v2-Q8_0.gguf` (768×768, 4 шага, seed `424242`, нативный `fp16: 1`, `--vae-tiling`, `--diffusion-fa`) парный A/B-замер дал: чистый A — **212.53 с** (`sample 175.78 с`, `vae 32.07 с`), патченный B — **183.77 с** (`sample 154.76 с`, `vae 25.00 с`) — ускорение **1.16×** (−13.5% общего времени, −22% на VAE) при **побитово идентичном PNG** (`SSIM = 1.0`, SHA-256 `082b1be5...`).
- Отдельно на `400a530` подтверждено, что принудительный `GGML_VK_DISABLE_F16=1` (`fp16: 0`) замедляет Vega 7 в **1.57–1.76×** (WAI 250 с vs 150 с, Janku 263 с vs 149 с, Qwen 702 с vs 446 с), поэтому в `managed`-режиме нативный RADV FP16 оставлен включённым по умолчанию (`DIFFUSIONHUB_DISABLE_F16=0`).
