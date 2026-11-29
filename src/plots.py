"""Figuras do notebook."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .models import MODELS

MODEL_COLORS = {"unet": "#4c78a8", "unet_tempo": "#e45756"}
# mapa de acertos: fundo, acerto, falso positivo (estrada inventada), falso negativo (estrada perdida)
HIT_COLORS = ["#f4f4f4", "#111111", "#e45756", "#4c78a8"]
HIT_LABELS = ["acerto (estrada encontrada)", "estrada inventada", "estrada perdida"]


def true_color(cube: dict) -> np.ndarray:
    """Cor verdadeira: mediana das datas sem nuvem, contraste esticado até o percentil 98."""
    bands = [str(b) for b in cube["bands"]]
    rgb = [bands.index(b) for b in ("red", "green", "blue")]
    d = cube["data"][:, rgb].astype(np.float32) / 1e4
    d = np.where(cube["valid"][:, None], d, np.nan)
    with np.errstate(all="ignore"):
        img = np.nanmedian(d, 0).transpose(1, 2, 0)
        img = img / np.nanpercentile(img, 98)
    return np.nan_to_num(np.clip(img, 0, 1))


def hit_map(label10: np.ndarray, pred10: np.ndarray) -> np.ndarray:
    """0 = sem estrada nos dois, 1 = acerto, 2 = estrada inventada, 3 = estrada perdida."""
    y, p = label10.astype(bool), pred10.astype(bool)
    out = np.zeros(y.shape, np.uint8)
    out[y & p], out[~y & p], out[y & ~p] = 1, 2, 3
    return out


def show_hits(ax, label10, pred10, title=""):
    ax.imshow(hit_map(label10, pred10), cmap=ListedColormap(HIT_COLORS), vmin=0, vmax=3, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def hit_legend(fig, **kw):
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(HIT_COLORS[1:], HIT_LABELS)],
               loc="lower center", ncol=3, frameon=False, fontsize=9, **kw)


def bars(ax, df, metric: str, title: str = "", ceiling: dict | None = None):
    """Barras por dados (eixo x) e modelo (cor), com o intervalo de confiança de 95 %.

    `ceiling` = {dados: valor} desenha o teto em cada resolução: o próprio rótulo, como se o modelo acertasse
    tudo. É um limite máximo, porque supõe que toda via do OSM aparece na imagem.
    """
    keys = list(dict.fromkeys(df["dados"]))
    models = [m for m in MODELS if m in set(df["modelo"])]
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        g = df[df["modelo"] == m].set_index("dados").reindex(keys)
        x = np.arange(len(keys)) + (j - (len(models) - 1) / 2) * w
        err = np.clip(np.vstack([g[metric] - g[f"{metric}_ic_inf"], g[f"{metric}_ic_sup"] - g[metric]]), 0, None)
        ax.bar(x, g[metric], w, yerr=err, capsize=3, color=MODEL_COLORS[m], label=MODELS[m])
    if ceiling:
        for i, k in enumerate(keys):
            if k in ceiling:
                ax.hlines(ceiling[k], i - 0.45, i + 0.45, colors="black", linestyles="--", lw=1)
        ax.plot([], [], "k--", lw=1, label="teto da grade (rótulo perfeito)")
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=False, fontsize=8)
