"""Canvas feature package — the ONLY place that imports OdenGraphQt.

Public surface: CanvasArea, CanvasController, node_type_for,
NODE_TYPE_TO_BLOCK (kept source-compatible for tests/scripts).
"""
# OdenGraphQt imports distutils.version. Python 3.12+ relies on setuptools
# for it, but the startup hook is skipped when its .pth file is hidden.
try:
    import distutils.version  # noqa: F401
except ModuleNotFoundError:
    import setuptools  # noqa: F401

from ai_made_easy.ui.canvas.adapter import CanvasController, block_mime_data
from ai_made_easy.ui.canvas.area import CanvasArea
from ai_made_easy.ui.canvas.node_factory import (
    BLOCK_TO_NODE_TYPE,
    NODE_TYPE_TO_BLOCK,
    node_type_for,
)

__all__ = [
    "block_mime_data",
    "CanvasArea",
    "CanvasController",
    "NODE_TYPE_TO_BLOCK",
    "BLOCK_TO_NODE_TYPE",
    "node_type_for",
]
