# Source

Unmodified files from https://github.com/zyushun/hessian-spectrum at commit
`2f20a39207892c14fc437e459c9e9103878fd4f5`, the code of Zhang et al., *Why
Transformers Need Adam: A Hessian Perspective* (arXiv:2402.16788).

Copied files:

- `language_models/model.py`, `language_models/hessian_spectrum.py` and
  `language_models/LICENSE`
- `vision_models/hessian_spectrum.py`, `vision_models/LICENSE` and every file
  in `vision_models/models/`

Both upstream directories carry an MIT license, which is kept next to the
files. No pretrained weights or datasets are included.

The benchmark loads these files without editing them. `../models.py` stubs the
imports they need that are not vendored and replaces module forwards on model
instances.
