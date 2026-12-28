"""(Ported from an earlier branch, unchanged in behaviour.)

A (dp, tp) mesh of ranks: ``dp`` data-parallel replicas of a model that is tensor-parallel over ``tp`` ranks.

    rank r  ->  replica d = r // tp,  shard t = r % tp          (world = dp * tp)

Three kinds of collectives run on it, each inside one family of groups that partitions all the ranks:

    tp group of a rank    the tp ranks of its replica           the Megatron all-reduces of ``parallel/tp.py``
    dp group of a rank    the dp ranks holding the same shard   parameter gather / gradient reduce of ``parallel/fsdp.py``
    world                 every rank                            the global gradient norm

``build_groups`` returns the three groups of THIS rank as objects ``parallel/collectives.py`` understands:
``None`` for a group of one, a ``torch.distributed`` group on the CPU (gloo), or the marker
``("replicas", [[ranks], ...])`` on Neuron: torch_xla emits one all-reduce with explicit XLA replica groups, so no
sub-process-group has to exist (the xla backend only knows the world).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Mesh:
    rank: int
    dp: int
    tp: int

    def __post_init__(self):
        if self.dp < 1 or self.tp < 1 or not 0 <= self.rank < self.dp * self.tp:
            raise ValueError(f"bad mesh: rank {self.rank}, dp {self.dp}, tp {self.tp}")

    @property
    def world(self) -> int:
        return self.dp * self.tp

    @property
    def d(self) -> int:
        return self.rank // self.tp

    @property
    def t(self) -> int:
        return self.rank % self.tp

    def tp_groups(self) -> List[List[int]]:
        return [[d * self.tp + t for t in range(self.tp)] for d in range(self.dp)]

    def dp_groups(self) -> List[List[int]]:
        return [[d * self.tp + t for d in range(self.dp)] for t in range(self.tp)]


def build_groups(mesh: Mesh, backend: str) -> Tuple[object, object, object]:
    """(tp group, dp group, world group) of ``mesh.rank``. ``backend``: "xla" (markers) or "gloo" (every rank must
    call this once, after ``init_process_group``: ``new_group`` is collective)."""
    if backend == "xla":
        tp_g = ("replicas", mesh.tp_groups()) if mesh.tp > 1 else None
        dp_g = ("replicas", mesh.dp_groups()) if mesh.dp > 1 else None
        world = ("replicas", mesh.world) if mesh.world > 1 else None
        return tp_g, dp_g, world
    import torch.distributed as dist

    tp_g = dp_g = None
    if mesh.tp > 1 and mesh.dp > 1:
        made = [dist.new_group(ranks) for ranks in mesh.tp_groups()]
        tp_g = made[mesh.d]
        made = [dist.new_group(ranks) for ranks in mesh.dp_groups()]
        dp_g = made[mesh.t]
    elif mesh.tp > 1:
        tp_g = dist.group.WORLD
    elif mesh.dp > 1:
        dp_g = dist.group.WORLD
    return tp_g, dp_g, (dist.group.WORLD if mesh.world > 1 else None)


__all__ = ["Mesh", "build_groups"]
