"""Lightweight plugin registry for solvers, observables, and figure recipes.

The registry lets core orchestration code look up domain implementations by
string name (for example, ``"statphys.ising_2d_mc"``) without hard-coding
imports for every domain module.
"""

from __future__ import annotations

from typing import Generic, TypeVar

from phasebench.core.contracts import FigureRecipe, Observable, Solver

PluginType = TypeVar("PluginType")


class _NamedRegistry(Generic[PluginType]):
    """Internal name-to-object lookup table for one category of PhaseBench plugin."""

    def __init__(self, kind: str) -> None:
        """Initialize an empty registry for a single plugin category.

        Args:
            kind: Human-readable category label used in error messages
                (for example, ``"solver"`` or ``"observable"``).
        """
        self._kind = kind
        self._items: dict[str, PluginType] = {}

    def register(self, name: str, item: PluginType) -> None:
        """Register a plugin instance under a unique string identifier.

        Args:
            name: Unique lookup key (such as ``"quantum.tdse_1d_split_step"``).
            item: Plugin instance implementing the expected protocol.

        Raises:
            ValueError: If ``name`` has already been registered in this category.
        """
        if name in self._items:
            raise ValueError(f"{self._kind} '{name}' is already registered.")
        self._items[name] = item

    def get(self, name: str) -> PluginType:
        """Retrieve a previously registered plugin by name.

        Args:
            name: Registered plugin identifier.

        Returns:
            The registered plugin instance.

        Raises:
            KeyError: If ``name`` is not found; the error lists all valid names.
        """
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._items)) or "(none)"
            raise KeyError(
                f"Unknown {self._kind} '{name}'. Available: {available}"
            ) from exc

    def names(self) -> tuple[str, ...]:
        """Return all registered plugin names in deterministic alphabetical order."""
        return tuple(sorted(self._items))


class PluginRegistry:
    """Central registry decoupling core orchestration from domain plugins."""

    def __init__(self) -> None:
        """Create separate registries for solvers, observables, and figure recipes."""
        self.solvers: _NamedRegistry[Solver] = _NamedRegistry("solver")
        self.observables: _NamedRegistry[Observable] = _NamedRegistry("observable")
        self.figures: _NamedRegistry[FigureRecipe] = _NamedRegistry("figure recipe")
