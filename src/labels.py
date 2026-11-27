"""Rótulo de estrada: a linha central das vias do OpenStreetMap, rasterizada.

Como no artigo de base (Oehmcke et al., 2019), usamos só a linha central da via, sem largura.
A regra é a mesma em qualquer resolução: o pixel é estrada (1) se a linha passa por ele; senão, 0.
"""
from __future__ import annotations

import numpy as np
import shapely
from rasterio.features import rasterize

from .config import Grid


def road_label(roads, grid: Grid) -> np.ndarray:
    """Matriz uint8 [H, W] da grade: 1 onde alguma linha central de via passa pelo pixel."""
    geoms = [g for g in roads.geometry if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(grid.shape, np.uint8)
    return rasterize(((g, 1) for g in geoms), out_shape=grid.shape, transform=grid.transform,
                     fill=0, dtype="uint8", all_touched=True)


def road_length_km(roads, grid: Grid) -> float:
    """Comprimento total (km) das vias dentro da área."""
    if len(roads) == 0:
        return 0.0
    return float(roads.geometry.intersection(shapely.box(*grid.bounds)).length.sum() / 1000)
