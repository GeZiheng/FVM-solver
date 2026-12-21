"""Optional PyTorch layer of the ROM toolkit: non-intrusive POD-NN.

PyTorch is imported lazily inside :mod:`rom.nn.pod_nn`, never at
module import time: the rest of the ``rom`` package, the test suite
and the CI path must work without torch installed, so importing this
subpackage is always safe.  When torch is missing, constructing
:class:`~rom.nn.pod_nn.PodNn` or :class:`~rom.nn.pod_nn.PodNnRom`
raises ``RuntimeError`` with an installation hint.

See :mod:`rom.nn.pod_nn` for the model, the training protocol and the
shape conventions.
"""

from .pod_nn import PodNn, PodNnConfig, PodNnRom

__all__ = ["PodNn", "PodNnConfig", "PodNnRom"]
