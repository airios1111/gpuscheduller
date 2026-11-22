"""Real GPU backend: run jobs as processes on NVIDIA GPUs (local or via node daemons)."""
from .backend import RealBackend
from .node import LocalNode, RemoteNode
from .nvsmi import FakeSMI, NvidiaSMI

__all__ = ["RealBackend", "LocalNode", "RemoteNode", "NvidiaSMI", "FakeSMI"]
