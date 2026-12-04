"""Backend adapters.

None of these import a third-party package. They exist so that
``pocketmoe plan --backend mlx`` can tell you what a format needs, and so that a real
implementation has an interface to satisfy rather than a paragraph of prose.
"""
from .base import BackendAdapter, Capability
from .registry import REGISTRY, available, compatibility, get, listing, register

__all__ = ["BackendAdapter", "Capability", "REGISTRY", "available",
           "compatibility", "get", "listing", "register"]
