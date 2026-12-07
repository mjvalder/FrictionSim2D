"""Which atoms of a trajectory frame are shown: component, layer and element filters.

Pure numpy, no Qt and no ovito, so the rules are testable on their own.

An atom is shown only if all three filters allow it:

* its **component** (``tip``, ``sub``, ``2D``, ``flake``, ``sheet_1`` ...) is not hidden;
* its **element** is not hidden;
* its sheet **layer** -- a ``(component, layer)`` pair -- is not hidden.

Layers come from the run's type map where the builder gave each layer its own
types. For components listed in :attr:`TypeMap.layers_by_position` the layers are
found once, by clustering heights in the first frame, and remembered per atom
id: dumps are not sorted by id, and atoms move between frames.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ...run.trajectories import (DEFAULT_LAYER_GAP, TypeMap, assign_layers_by_position,
                                 is_sheet_like)

__all__ = ['LayerKey', 'TrajectoryFilter', 'layer_label']

#: ``(component, layer)``, layer counted from 1 at the bottom of its component.
LayerKey = Tuple[str, int]


class TrajectoryFilter:
    """Visibility rules for one trajectory, plus the presets.

    Args:
        tmap: The run level's type map.
        types0, ids0, positions0: The first frame, used to find position-based
            layers and to rank layers by height.
        min_gap: Vertical gap (Å) that separates two layers when clustering.
    """

    def __init__(self, tmap: TypeMap, types0, ids0, positions0,
                 min_gap: float = DEFAULT_LAYER_GAP) -> None:
        self.tmap = tmap
        self.hidden_components: Set[str] = set()
        self.hidden_elements: Set[str] = set()
        self.hidden_layers: Set[LayerKey] = set()

        types0 = np.asarray(types0, dtype=int)
        ids0 = np.asarray(ids0, dtype=int)
        positions0 = np.asarray(positions0, dtype=float).reshape(-1, 3)

        self.components: List[str] = tmap.components()
        self.elements: List[str] = list(tmap.elements())
        for type_id in np.unique(types0):
            element = self._element_of(int(type_id))
            if element not in self.elements:
                self.elements.append(element)

        self._max_type = 0
        self._comp_by_type = np.zeros(0, dtype=int)
        self._layer_by_type = np.zeros(0, dtype=int)
        self._elem_by_type = np.zeros(0, dtype=int)
        self._ensure_types(int(types0.max()) if types0.size else 0)

        # Position-based layers, remembered per atom id (0 = none).
        self._pos_layer = np.zeros(int(ids0.max()) + 1 if ids0.size else 1, dtype=int)
        for component in tmap.layers_by_position:
            selected = self._comp_by_type[types0] == self.components.index(component)
            if selected.any():
                self._pos_layer[ids0[selected]] = assign_layers_by_position(
                    positions0[selected, 2], min_gap=min_gap)

        self.layers: Dict[str, List[int]] = {}
        for component in self.components:
            if component in tmap.layers_by_position:
                ids = ids0[self._comp_by_type[types0] == self.components.index(component)]
                found = np.unique(self._pos_layer[ids]) if ids.size else []
                self.layers[component] = [int(n) for n in found if n > 0]
            else:
                self.layers[component] = tmap.layers(component)

        # Mean height of each layer in the first frame, for the interface preset.
        self.layer_heights: Dict[LayerKey, float] = {}
        comp_idx, layer = self.atom_components_and_layers(types0, ids0)
        for component in self.components:
            ci = self.components.index(component)
            for number in self.layers[component]:
                chosen = (comp_idx == ci) & (layer == number)
                if chosen.any():
                    self.layer_heights[(component, number)] = float(positions0[chosen, 2].mean())

    # ------------------------------------------------------------- lookups

    def _element_of(self, type_id: int) -> str:
        info = self.tmap.types.get(type_id)
        return info.element if info is not None else str(type_id)

    def _ensure_types(self, max_type: int) -> None:
        """Size the per-type lookup arrays to cover ``max_type``."""
        max_type = max(max_type, max(self.tmap.types, default=0))
        if max_type <= self._max_type and self._comp_by_type.size:
            return
        self._max_type = max_type
        size = max_type + 1
        self._comp_by_type = np.full(size, -1, dtype=int)
        self._layer_by_type = np.zeros(size, dtype=int)
        self._elem_by_type = np.zeros(size, dtype=int)
        for type_id in range(size):
            info = self.tmap.types.get(type_id)
            element = self._element_of(type_id)
            if element not in self.elements:
                self.elements.append(element)
            self._elem_by_type[type_id] = self.elements.index(element)
            if info is None:
                continue
            if info.component in self.components:
                self._comp_by_type[type_id] = self.components.index(info.component)
            if info.layer is not None:
                self._layer_by_type[type_id] = info.layer

    def atom_components_and_layers(self, types, ids) -> Tuple[np.ndarray, np.ndarray]:
        """Per atom: component index (-1 none) and layer number (0 none)."""
        types = np.asarray(types, dtype=int)
        ids = np.asarray(ids, dtype=int)
        if types.size:
            self._ensure_types(int(types.max()))
        comp = self._comp_by_type[types] if types.size else np.zeros(0, dtype=int)
        layer = self._layer_by_type[types].copy() if types.size else np.zeros(0, dtype=int)
        if self.tmap.layers_by_position and ids.size:
            in_range = ids < self._pos_layer.size
            by_position = np.isin(comp, [self.components.index(c)
                                         for c in self.tmap.layers_by_position])
            take = by_position & in_range
            layer[take] = self._pos_layer[ids[take]]
        return comp, layer

    # ---------------------------------------------------------- visibility

    def visible_mask(self, types, ids) -> np.ndarray:
        """Boolean mask of the atoms to show."""
        types = np.asarray(types, dtype=int)
        if types.size == 0:
            return np.zeros(0, dtype=bool)
        comp, layer = self.atom_components_and_layers(types, ids)

        type_ok = np.ones(self._max_type + 1, dtype=bool)
        for type_id in range(self._max_type + 1):
            ci = self._comp_by_type[type_id]
            if ci >= 0 and self.components[ci] in self.hidden_components:
                type_ok[type_id] = False
            if self.elements[self._elem_by_type[type_id]] in self.hidden_elements:
                type_ok[type_id] = False
        mask = type_ok[types]

        for component, number in self.hidden_layers:
            if component in self.components:
                ci = self.components.index(component)
                mask &= ~((comp == ci) & (layer == number))
        return mask

    def set_component(self, component: str, visible: bool) -> None:
        _toggle(self.hidden_components, component, visible)

    def set_element(self, element: str, visible: bool) -> None:
        _toggle(self.hidden_elements, element, visible)

    def set_layer(self, key: LayerKey, visible: bool) -> None:
        _toggle(self.hidden_layers, key, visible)

    # -------------------------------------------------------------- presets

    def show_all(self) -> None:
        self.hidden_components.clear()
        self.hidden_elements.clear()
        self.hidden_layers.clear()

    def sheet_only(self) -> None:
        """Only the sheets and flakes: tip and substrate hidden."""
        self.show_all()
        self.hidden_components.update(c for c in self.components if not is_sheet_like(c))

    def hide_tip(self) -> None:
        self.hidden_components.update(c for c in self.components if c == 'tip')

    def interface_layers(self) -> Tuple[Optional[str], List[LayerKey]]:
        """The bodies either side of the sliding interface.

        With a tip (AFM family): the tip and the highest sheet layer. Without
        one: the two highest sheet layers, i.e. the driven layer or flake and
        the layer it slides on.
        """
        ranked = sorted((key for key in self.layer_heights if is_sheet_like(key[0])),
                        key=lambda key: self.layer_heights[key], reverse=True)
        if 'tip' in self.components:
            return 'tip', ranked[:1]
        return None, ranked[:2]

    def interface_only(self) -> None:
        """Show only what :meth:`interface_layers` names."""
        bulk, keys = self.interface_layers()
        self.show_all()
        keep = {component for component, _ in keys}
        if bulk:
            keep.add(bulk)
        self.hidden_components.update(c for c in self.components if c not in keep)
        for component in keep:
            for number in self.layers.get(component, []):
                if (component, number) not in keys:
                    self.hidden_layers.add((component, number))


def _toggle(hidden: Set, item, visible: bool) -> None:
    if visible:
        hidden.discard(item)
    else:
        hidden.add(item)


def layer_label(key: LayerKey) -> str:
    """``2D layer 1``."""
    return f"{key[0]} layer {key[1]}"
