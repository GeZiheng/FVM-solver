"""Neural layer (Phase 7): neural ROMs and neural operators.

A top-level package next to ``rom``, not part of it.  PyTorch is an
optional dependency: it is imported lazily inside
:mod:`neural.pod_nn`, never at module import time, so importing
this package is always safe without torch installed.  When torch is
missing, constructing :class:`~neural.pod_nn.PodNn` or
:class:`~neural.pod_nn.PodNnRom` raises ``RuntimeError`` with an
installation hint.

The dependency direction is one-way: this package may use ``rom``,
but ``rom`` never imports it and stays numpy-only (a contract test
in ``python/tests/test_pod_nn.py`` guards this).
:mod:`neural.pod_nn` currently imports nothing from ``rom`` -- POD
bases are passed in as objects exposing ``modes``, ``mean``,
``project`` and ``reconstruct``.

See :mod:`neural.pod_nn` for the model, the training protocol and the
shape conventions.
"""

from .pod_nn import PodNn, PodNnConfig, PodNnRom

__all__ = ["PodNn", "PodNnConfig", "PodNnRom"]
