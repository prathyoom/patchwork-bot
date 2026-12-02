"""HTTP interface for the local Patchwork UI.

FastAPI is an optional UI dependency, so importing the web package does not
require it unless an application is actually created.
"""

__all__ = ["create_app"]


def create_app():
    from .api import create_app as _create_app

    return _create_app()
