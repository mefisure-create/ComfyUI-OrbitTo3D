# Orbit3D — Load Sparse LoRA v1

Универсальная нода для всех **Orbit3D FT / FTG Sparse Flow** LoRA, сохранённых тренерами как `adapter_*.safetensors` (пары `blocks.*.A/B`, метаданные `rank`, `alpha`, `flow_checkpoint`). Подключается между `Orbit3D - Load Model` и `Orbit3D - Sparse Generator`. Другие типы LoRA (SD/SDXL/PEFT) намеренно не поддерживаются: несовместимость вызывает явную ошибку.

## Установка

1. Сделать резервную копию своего рабочего OrbitTo3D или убедиться, что git не содержит посторонних незакоммиченных изменений.
2. Скопировать `orbit3d_ext/sparse_lora_nodes.py`, `tools/install_orbit3d_sparse_lora.py` из архива в `/home/ai/ComfyUI/custom_nodes/ComfyUI-OrbitTo3D/` **с сохранением структуры папок**. Это новые файлы.
3. Выполнить:

```bash
cd /home/ai/ComfyUI/custom_nodes/ComfyUI-OrbitTo3D
PY=/home/ai/ComfyUI/venv/bin/python
"$PY" tools/install_orbit3d_sparse_lora.py --dry-run
"$PY" tools/install_orbit3d_sparse_lora.py
"$PY" tools/test_sparse_lora_nodes.py
```

4. Перезапустить ComfyUI. Инсталлятор делает только три записи в реестре `__init__.py` и создаёт `__init__.py.before_sparse_lora`. `nodes.py`, `orbit_nodes.py` и файлы `trellis2/` не изменяются.

Для локального git-репозитория:

```bash
git diff -- __init__.py
git status --short
```

## Подключение

```text
Orbit3D - Load Model
        │ TRELLIS2PIPELINE
        ▼
Orbit3D - Load Sparse LoRA
        │ TRELLIS2PIPELINE
        ▼
Orbit3D - Sparse Generator
        │ TRELLIS2PIPELINE (standard output to Shape512)
        ▼
Orbit3D - Shape 512 Generator
```

Входы ноды:
- `pipeline` — из `Load Model`;
- `enabled` — включает/выключает LoRA без изменения исходного pipeline;
- `lora_name` — список `.safetensors` из `ComfyUI/models/loras/` (включая вложенные папки);
- `strength` — множитель `alpha / rank` обученной LoRA, **1.0** означает нативный адаптер; 0 означает BASE;
- `lora_path` — **абсолютный путь** (или `~/...`) к адаптеру, имеет приоритет над списком. Можно оставить LoRA в датасете, копирование в каталог ComfyUI не требуется.

Пример 3 адаптеров:

```text
/mnt/orbit-data/orbit3d-gt-dataset/results/FTGEO_SCALE_6_W005_S1000_01/adapter_000750.safetensors
/mnt/orbit-data/orbit3d-gt-dataset/results/FTGEO_SCALE_30_W005_S1000_01/adapter_001000.safetensors
/mnt/orbit-data/orbit3d-gt-dataset/results/FTGEO_SCALE_100_W005_S1000_01/adapter_001000.safetensors
```

Для BASE установи `enabled=false` (или strength 0). **Для GT64 не запускай Sparse Generator:** используй существующую `Orbit3D - Load Sparse Stage [Experimental]` с эталонным GT64, подай coords и разрешение в Shape512.

## Совместимость и RAM

Нода **не объединяет LoRA с матрицами** и не меняет исходные веса; во время forward добавляется ровно та же поправка `linear(linear(x, A), B) * (strength * alpha / rank)`, что и при FT/FTG-обучении. Матрицы A/B сохраняются FP32, приводятся к dtype активации при вызове. Совместимость имён/размеров слоёв, ранга, FP32 и checkpoint ID проверяется строго до установки. На любой ошибке — отказ без частичной модификации весов.

Критическая особенность исходной архитектуры: `Load Model` создаёт pipeline, а SS64 Flow загружается **только во время Sparse Generator**. Нода передаёт отдельную shallow-копию pipeline (с отдельным `models`-словарём), и перехватывает **только вызов `load_sparse_structure_model` этой копии**, после которого накладывает LoRA. Это совместимо с `keep_models_loaded=false`: при повторном lazy load адаптер применяется снова, без накапливания. Другие модели и параметры Shape не затрагиваются. На этапе перед LoRA-моделью SS64 Flow принудительно устанавливается в `None` в **копии** pipeline, чтобы не патчить ранее загруженные общие веса.

Оговорка: если upstream `Load Model` уже держит SS64 Flow в памяти, подключение LoRA создаст для этой ветви **отдельную** копию Sparse Flow. Это необходимо для изоляции базовых весов, но может увеличить RAM/VRAM. Для отдельных ветвей с разными адаптерами лучше запускать последовательные очереди, не создавать пять параллельных Sparse генераций.

Реальные checkpoint Pixal3D на этом этапе недоступны в тестовом окружении, поэтому проверена синтетическая CPU-цепочка на точную арифметику, lazy/reload, отсутствие изменений базовой модели, bypass и строгую проверку формата. Первый запуск на RTX 4090 — end-to-end проверка.

## Item_00192: первый опыт

Сделай последовательные SS64 запуски (одинаковый seed 1234, 120 видов, параметры Pixal3D): BASE, FTG6@750, FTG30@1000, FTG100@1000. После каждого — штатная T5+SurfaceAll и сохранение stage; затем одинаковый Shape512, без Fill/Prune/WTiVo. GT64 — пятый независимый источник coords. Нода не меняет настройки Sparse/Shape и не подменяет conditioning.
