# Vendored TDA code

Copied unmodified from https://github.com/kdiAAA/TDA at commit
e697fb0c8078cdeff93daa56bcf8860702542069 (MIT license, see LICENSE).
Only `docs/` and `.DS_Store` files were left out.

`clip/` is OpenAI's CLIP code as shipped inside the TDA repository
(MIT license, see clip/LICENSE).

`tda_runner.py` is run as is by `scripts/parity_check.py --official`, and
`tdap/tda.py` calls its `update_cache` and `compute_cache_logits` directly.
