# OrbitTo3D 0.1.2

[Рабочий граф](example_workflows/OrbitTo3D_0.1.2.json) · [Установка](docs/INSTALLATION.md) · [Проверки](docs/REGRESSION.md) · [Trellis2](UPSTREAM.md)

Перед запуском выберите видео и проверьте пути к кешу, VGGT и WTiVo. Граф использует 120 ракурсов с шагом 3°, MoGe 30 и два прохода с общим Unified Cache.

1. SS32 → Shape512 → Cascade 1024 → Decode → Repair → Simplify → Export Mesh.
2. Mesh to PGT64 получает исходную геометрию первого прохода. После экспорта нода строит FDG1024 и выделяет родительские ячейки 64³. Второй проход использует Shape512 → Cascade 1536 и повторяет обработку меша.
3. В Cascade подаются `resolution` (512) и `sparse_structure_resolution` (32 или 64). В Export Raw Shape подаётся `decode_resolution` (512 или 1024). Для SS64 по умолчанию действует ограничение 16 001 токен без обрезки.

В меню **Orbit to 3D** доступны категории **Repair**, **Export** и **Pixal3D**. Для этого графа отдельные пакеты StageDebug и MeshToPGT64 больше не нужны. Для старых графов оставьте их до замены нод. Декодер и упрощение меша требуют ComfyUI-Trellis2, а ремонт требует внешних инструментов WTiVo.

Шесть экспортов PLY сохраняются в `output/debug/pixal3d`. Архив `support.npz` создаётся в отдельном каталоге под `output/orbit3d/pseudo_gt64`. Очистка привязана к последнему экспорту меша, удаление кеша выключено.

## Dataset Manager

Launcher v2.3.4 закрепляет отдельную копию OrbitTo3D на `6938cf0` только внутри своего mount namespace. Общие ComfyUI, Python и CUDA остаются зависимостями обеих копий. Прямой запуск скриптов может обратиться к рабочей ветке. Перед обновлением на сервере дождитесь завершения задач и проверьте изоляцию от пользователя ai.

```bash
cd /home/ai/orbit_manager_runtime_v234
./orbit-manager verify
```

Ожидаются ORBIT_PRODUCTION_ISOLATED, TRELLIS2_PRODUCTION_ORIGIN и RUNTIME_ISOLATION_OK. Повторите проверку после обновления. Не меняйте замороженную копию и runtime.json.

## Проверки из корня пакета

```bash
python tools/check_release.py
python -m pytest -q --confcutdir=tests tests
python tools/test_sparse_lora_nodes.py
```

Для CPU-тестов нужны pytest, torch, torchvision, transformers с DINOv3, safetensors, numpy, scipy, trimesh, requests и Pillow. Перед публикацией релиза проверьте реальную генерацию и сравните меш по инструкции регрессии.

## Эксперименты

- [Sparse LoRA](docs/SPARSE_LORA_RU.md)
- [SS64 и Shape512](docs/EXPERIMENT_SS64_SHAPE512.md)
- [T5 и SurfaceAll](docs/SS64_COMPLETION.md)

Старые автономные утилиты GS64 доступны в [истории tools](https://github.com/mefisure-create/ComfyUI-OrbitTo3D/tree/6938cf0f6991c2846c6451ba83d5f93b4fbb131c/tools). Установщик LoRA и патч per-view FOV уже применены.
