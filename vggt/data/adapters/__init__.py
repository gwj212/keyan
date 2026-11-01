"""Raw-dataset adapters used by the manifest builder."""

from __future__ import annotations

from .arkitscenes import ADAPTER as ARKITSCENES
from .blendedmvs import ADAPTER as BLENDEDMVS
from .co3dv2 import ADAPTER as CO3DV2
from .dl3dv import ADAPTER as DL3DV
from .hypersim import ADAPTER as HYPERSIM
from .objaverse import ADAPTER as OBJAVERSE
from .scannetpp import ADAPTER as SCANNETPP
from .unreal4k import ADAPTER as UNREAL4K
from .wildrgbd import ADAPTER as WILDRGBD


ADAPTERS = {
    adapter.name: adapter
    for adapter in (
        ARKITSCENES, BLENDEDMVS, CO3DV2, DL3DV, HYPERSIM,
        OBJAVERSE, SCANNETPP, UNREAL4K, WILDRGBD,
    )
}


def get_adapter(name: str):
    key = name.strip().lower()
    aliases = {
        "co3d": "co3dv2",
        "blendedmvg": "blendedmvs",
        "unrealstereo4k": "unreal4k",
        "wildrgb-d": "wildrgbd",
        "scannet++": "scannetpp",
    }
    key = aliases.get(key, key)
    if key not in ADAPTERS:
        raise KeyError(f"Unknown dataset adapter {name!r}; choices: {', '.join(sorted(ADAPTERS))}")
    return ADAPTERS[key]
