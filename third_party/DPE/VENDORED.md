# Vendored DPE code

Copied from https://github.com/zhangce01/DPE-CLIP at commit
fecae5a50d7dc39fb944221be390201a56948416 (MIT license, see LICENSE).
Left out: `__pycache__/`, `.DS_Store`, `docs/` images, and the CuPL prompt files of
datasets this project does not use (Aircraft, Food101, ImageNet, Cars, SUN397, UCF101).
No source file was changed. `scripts/run_dpe.py` imports these modules to replay
saved inserted images into DPE's test stream.
