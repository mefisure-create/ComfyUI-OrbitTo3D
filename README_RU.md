# OrbitTo3D · resolution_test

[Установка](docs/INSTALLATION.md) · [Регрессия](docs/REGRESSION.md) · [Trellis2](UPSTREAM.md)

Рабочая ветка сохраняет прежние идентификаторы нод, включая экспериментальные, и добавляет пять нод Hybrid Refiner. Веса в пакет не входят.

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

Для CPU-тестов нужны pytest, torch, torchvision, transformers с DINOv3, safetensors, numpy, scipy и Pillow. Перед переносом в main проверьте реальную генерацию и сравните меш по инструкции регрессии.

## Эксперименты

- [Sparse LoRA](docs/SPARSE_LORA_RU.md)
- [SS32 MV Carve](docs/SS32_MV_CARVE_README_RU.md)
- [Latent refinement](docs/SS_LATENT_REFINEMENT_EXPERIMENT.md)
- [SS64 и Shape512](docs/EXPERIMENT_SS64_SHAPE512.md)
- [T5 и SurfaceAll](docs/SS64_COMPLETION.md)

Старые автономные утилиты GS64 доступны в [истории tools](https://github.com/mefisure-create/ComfyUI-OrbitTo3D/tree/6938cf0f6991c2846c6451ba83d5f93b4fbb131c/tools). Установщик LoRA и патч per-view FOV уже применены.
