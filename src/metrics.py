"""Métricas do artigo de base (precisão, revocação, F1, IoU da classe estrada), pixel a pixel.

Toda previsão é comparada na grade de 10 m, contra o mesmo rótulo de 10 m: a previsão de 64 m é ampliada
(cada pixel de 64 m vira os pixels de 10 m que ele cobre). O artigo faz o mesmo ao comparar modelos com
rótulos em grades de 10 m e de 5 m. Assim a régua é a mesma para todas as resoluções.
"""
from __future__ import annotations

import numpy as np

KEYS = ("precisao", "revocacao", "f1", "iou")


def to_grid10(pred: np.ndarray, res: int, n10: int) -> np.ndarray:
    """Amplia um mapa de `res` m para a grade de 10 m (vizinho mais próximo, pelo centro do pixel de 10 m)."""
    if res == 10:
        return pred
    idx = ((np.arange(n10) + 0.5) * 10 / res).astype(int)
    return pred[np.ix_(idx, idx)]


def scores(tp: float, fp: float, fn: float) -> dict:
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * p * r / (p + r) if (tp + fp) and (tp + fn) and (p + r) else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    return {"precisao": p, "revocacao": r, "f1": f1, "iou": iou}


def evaluate(label10: np.ndarray, pred10: np.ndarray, block_px: int, n_boot: int, seed: int) -> dict:
    """Métricas de estrada + intervalo de confiança de 95 % por reamostragem de blocos de `block_px` px.

    Reamostramos blocos, e não pixels, porque pixels vizinhos são quase iguais (não são independentes).
    """
    y, p = label10.astype(bool), pred10.astype(bool)
    H, W = y.shape
    nb = -(-W // block_px)
    block = (np.arange(H)[:, None] // block_px) * nb + np.arange(W)[None, :] // block_px
    n = block.max() + 1
    tp = np.bincount(block[y & p], minlength=n).astype(float)
    fp = np.bincount(block[~y & p], minlength=n).astype(float)
    fn = np.bincount(block[y & ~p], minlength=n).astype(float)
    out = {**scores(tp.sum(), fp.sum(), fn.sum()), "pixels_estrada_ref": int(y.sum()), "pixels_estrada_prev": int(p.sum())}
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in KEYS}
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        for k, v in scores(tp[s].sum(), fp[s].sum(), fn[s].sum()).items():
            boot[k].append(v)
    for k, v in boot.items():
        v = np.array(v, float)
        v = v[np.isfinite(v)]
        out[f"{k}_ic_inf"] = float(np.quantile(v, 0.025)) if len(v) else np.nan
        out[f"{k}_ic_sup"] = float(np.quantile(v, 0.975)) if len(v) else np.nan
    return out


def skeleton_to_lines(skel: np.ndarray, transform) -> list:
    """Vetoriza um esqueleto: cada par de pixels vizinhos (8-conectados) vira um segmento, depois unidos em linhas."""
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import linemerge

    r, c = np.nonzero(skel)
    on = set(zip(r.tolist(), c.tolist()))
    segs = []
    for (i, j) in on:
        for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if (i + di, j + dj) in on:
                x0, y0 = transform * (j + 0.5, i + 0.5)
                x1, y1 = transform * (j + dj + 0.5, i + di + 0.5)
                segs.append(LineString([(x0, y0), (x1, y1)]))
    if not segs:
        return []
    merged = linemerge(MultiLineString(segs))
    return list(merged.geoms) if hasattr(merged, "geoms") else [merged]
