"""Lightweight plugin registry for solvers, observables, and figure recipes."""

from __future__ import annotations

from typing import Generic, TypeVar

from phasebench.core.contracts import FigureRecipe, Observable, Solver

T = TypeVar("T")


class _NamedRegistry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T) -> None:
        if name in self._items:
            raise ValueError(f"{self._kind} '{name}' is already registered.")
        self._items[name] = item

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._items)) or "(none)"
            raise KeyError(
                f"Unknown {self._kind} '{name}'. Available: {available}"
            ) from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))


class PluginRegistry:
    """Central registry decoupling core orchestration from domain plugins."""

    def __init__(self) -> None:
        self.solvers: _NamedRegistry[Solver] = _NamedRegistry("solver")
        self.observables: _NamedRegistry[Observable] = _NamedRegistry("observable")
        self.figures: _NamedRegistry[FigureRecipe] = _NamedRegistry("figure recipe")
