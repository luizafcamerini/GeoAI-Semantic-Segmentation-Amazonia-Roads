"""Modelos de Oehmcke et al. (2019), "Detecting Hardly Visible Roads in Low-Resolution Satellite Time Series Data".

* U-Net: recebe uma única data (no artigo, uma cena de junho com pouca nuvem; aqui, a data com menos nuvem).
* U-Net+Tempo: a "U-Net+Time(3d)" do artigo. Duas convoluções 3D (3×3×3) percorrem tempo, linha e coluna;
  as datas são então achatadas e uma convolução 1×1 as resume numa única "imagem", que entra na mesma U-Net.
  A única diferença entre os dois modelos é a entrada.

Treino como no artigo: perda de Tversky (β = 0,7), AdamW (lr = 3e-4, L2 = 5e-4), cosine annealing com
reinícios (T0 = 1, Tmult = 2), espelhamentos horizontais e verticais; limiar de 0,5 na saída.
Após cada convolução, BatchNorm e ReLU (exceto na camada de saída), também como no artigo.
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS = {"unet": "U-Net (1 data)", "unet_tempo": "U-Net+Tempo (12 datas)"}


def _block(n_in: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(n_in, n_out, 3, padding=1), nn.BatchNorm2d(n_out), nn.ReLU(),
                         nn.Conv2d(n_out, n_out, 3, padding=1), nn.BatchNorm2d(n_out), nn.ReLU())


class UNet(nn.Module):
    """U-Net (Ronneberger et al., 2015): a cada nível, a imagem cai à metade e os filtros dobram.

    Entrada [B, canais, H, W] (H e W múltiplos de 2**niveis); saída [B, 1, H, W] (logit de "estrada").
    """

    def __init__(self, n_in: int, filtros: int = 16, niveis: int = 3):
        super().__init__()
        ch = [filtros * 2 ** k for k in range(niveis + 1)]
        self.down = nn.ModuleList([_block(n_in if k == 0 else ch[k - 1], ch[k]) for k in range(niveis)])
        self.bottom = _block(ch[niveis - 1], ch[niveis])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in reversed(range(niveis))])
        self.dec = nn.ModuleList([_block(2 * ch[k], ch[k]) for k in reversed(range(niveis))])
        self.out = nn.Conv2d(filtros, 1, 1)

    def forward(self, x):
        skips = []
        for down in self.down:
            x = down(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottom(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)


class UNetTempo3D(nn.Module):
    """U-Net+Time(3d): convoluções 3D na série temporal, depois a mesma U-Net.

    Entrada [B, canais, T, H, W]; saída [B, 1, H, W].
    """

    def __init__(self, n_in: int, n_datas: int, filtros: int = 16, niveis: int = 3, divisor_3d: int = 4):
        super().__init__()
        f3 = max(1, filtros // divisor_3d)
        self.tempo = nn.Sequential(nn.Conv3d(n_in, f3, 3, padding=1), nn.BatchNorm3d(f3), nn.ReLU(),
                                   nn.Conv3d(f3, f3, 3, padding=1), nn.BatchNorm3d(f3), nn.ReLU())
        self.resumo = nn.Sequential(nn.Conv2d(f3 * n_datas, n_in, 1), nn.BatchNorm2d(n_in), nn.ReLU())
        self.unet = UNet(n_in, filtros, niveis)

    def forward(self, x):
        h = self.tempo(x)
        b, f, t, hh, ww = h.shape
        return self.unet(self.resumo(h.reshape(b, f * t, hh, ww)))


def make_model(name: str, n_in: int, cfg: dict) -> nn.Module:
    m = cfg["modelo"]
    if name == "unet":
        return UNet(n_in, m["filtros"], m["niveis"])
    if name == "unet_tempo":
        return UNetTempo3D(n_in, cfg["dados"]["datas"], m["filtros"], m["niveis"], m["divisor_filtros_3d"])
    raise ValueError(name)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def tversky_loss(logits: torch.Tensor, y: torch.Tensor, beta: float) -> torch.Tensor:
    """1 − índice de Tversky. Como no artigo, β pesa os falsos positivos e (1 − β) os falsos negativos.

    O artigo imprime o termo dos falsos positivos como β(1 − p), sem a previsão p̂ (erro de digitação);
    aqui ele é β·(1 − p)·p̂, o termo de falso positivo do índice de Tversky.
    """
    p = torch.sigmoid(logits)
    tp = (p * y).sum()
    fp = (p * (1 - y)).sum()
    fn = ((1 - p) * y).sum()
    return 1 - tp / (tp + beta * fp + (1 - beta) * fn + 1e-6)


def train(model: nn.Module, n_batches: int, epoch: Callable[[], Iterator[tuple[torch.Tensor, torch.Tensor]]],
          cfg: dict, log: Callable[[str], None] | None = None) -> list[float]:
    """Treina `model`; `epoch()` gera os lotes (x, y) de uma época. Devolve a perda média de cada época."""
    m = cfg["modelo"]
    opt = torch.optim.AdamW(model.parameters(), lr=m["taxa_aprendizado"], weight_decay=m["decaimento"])
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=1, T_mult=2)
    history = []
    for ep in range(m["epocas"]):
        model.train()
        total, n = 0.0, 0
        for b, (x, y) in enumerate(epoch()):
            loss = tversky_loss(model(x), y, m["beta_tversky"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step(ep + (b + 1) / n_batches)
            total, n = total + loss.item(), n + 1
        history.append(total / max(n, 1))
        if log:
            log(f"  época {ep + 1}/{m['epocas']}: perda {history[-1]:.3f}")
    model.eval()
    return history


@torch.no_grad()
def predict(model: nn.Module, window: Callable[[int, int, int, int], np.ndarray], shape: tuple[int, int],
            multiple: int, tile: int = 256, margin: int = 48) -> np.ndarray:
    """Probabilidade de estrada [H, W] para uma área inteira, em janelas de `tile` px (para caber na memória).

    Cada janela ganha `margin` px de contexto em volta. O campo de visão da rede (os pixels de entrada que
    influenciam um pixel de saída) mede 92 px na U-Net e 96 px na U-Net+Tempo; com 48 px de margem, metade
    disso, o resultado é igual ao de prever a imagem inteira de uma vez. As bordas da área são completadas
    com zeros ("sem observação") até um múltiplo de `multiple`.
    """
    model.eval()
    H, W = shape
    out = np.zeros(shape, np.float32)
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            r1, c1 = min(H, r0 + tile), min(W, c0 + tile)
            a0, a1, b0, b1 = max(0, r0 - margin), min(H, r1 + margin), max(0, c0 - margin), min(W, c1 + margin)
            x = torch.from_numpy(window(a0, a1, b0, b1))[None]
            h, w = a1 - a0, b1 - b0
            x = F.pad(x, (0, (-w) % multiple, 0, (-h) % multiple))
            p = torch.sigmoid(model(x))[0, 0, :h, :w].numpy()
            out[r0:r1, c0:c1] = p[r0 - a0:r1 - a0, c0 - b0:c1 - b0]
    return out
