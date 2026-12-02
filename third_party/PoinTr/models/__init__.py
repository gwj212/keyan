# Minimal inference registry for the uCO3D adapter.  Upstream copy is preserved
# as models/__init__.py.upstream; unrelated baselines require extra CUDA ops.
from .build import build_model_from_cfg
import models.AdaPoinTr
