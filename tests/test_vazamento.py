"""Testes do desenho experimental e das peças que garantem uma comparação justa.

* nenhuma área de prova entra no treino, e as áreas não se sobrepõem no terreno;
* as grades de 10 m e 64 m se encaixam, e ampliar 64 m -> 10 m mantém cada pixel no lugar;
* a entrada da rede marca nuvens e datas que faltam como "sem observação";
* o rótulo segue a regra "o pixel é estrada se a linha central passa por ele";
* a perda de Tversky pesa os falsos positivos com β, como no artigo de base;
* a margem das janelas de previsão cobre o campo de visão das redes (prever em janelas = prever a área inteira).
As verificações sobre resultados/metricas.csv só rodam depois que o notebook foi executado.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import experiments as X  # noqa: E402
from src import labels as L  # noqa: E402
from src import metrics as MT  # noqa: E402
from src import models as MD  # noqa: E402
from src.config import aoi_grid, aois, load_config  # noqa: E402

CFG = load_config(modo_rapido=True)
METRICAS = ROOT / "resultados" / "metricas.csv"


def test_desenho_sem_vazamento():
    holdout = set(aois(CFG, papel="holdout"))
    assert holdout, "nenhuma área de prova configurada"
    for g in X.design(CFG):
        assert not holdout & set(g["treino"]), g["origem"]
        assert not set(g["treino"]) & set(g["teste"]), g["origem"]
        assert set(aois(CFG, "BR", "holdout")) <= set(g["teste"]), "Rondônia é a prova dos dois treinos"


def test_check_design_rejeita_vazamento():
    ruim = [{"origem": "x", "treino": ["amz_ro_holdout"], "teste": ["amz_br163"], "dados": []}]
    with pytest.raises(AssertionError):
        X.check_design(ruim, CFG)


@pytest.mark.parametrize("rapido", [True, False])
def test_areas_nao_se_sobrepoem(rapido):
    import shapely

    cfg = load_config(modo_rapido=rapido)
    caixas = {a: shapely.box(*aoi_grid(cfg, a).bounds_lonlat()) for a in cfg["aois"]}
    nomes = list(caixas)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            assert not caixas[a].intersects(caixas[b]), (a, b)


@pytest.mark.parametrize("rapido", [True, False])
def test_grades_e_recortes_encaixados(rapido):
    cfg = load_config(modo_rapido=rapido)
    mult = 2 ** cfg["modelo"]["niveis"]
    assert cfg["run"]["tamanho_aoi_m"] % 10 == 0 and cfg["run"]["tamanho_aoi_m"] % 64 == 0
    for res in (10, 64):
        p = cfg["dados"]["recorte_m"]
        assert p % res == 0 and (p // res) % mult == 0, f"recorte de {p} m a {res} m"
        assert cfg["run"]["tamanho_aoi_m"] >= p


def test_ampliar_64_para_10_mantem_a_posicao():
    pred = np.zeros((150, 150), np.uint8)
    pred[10, 20] = 1                       # pixel de 64 m: linhas 640-704 m, colunas 1280-1344 m
    up = MT.to_grid10(pred, 64, 960)
    r, c = np.nonzero(up)
    centro_r, centro_c = (r + 0.5) * 10, (c + 0.5) * 10
    assert (centro_r >= 640).all() and (centro_r < 704).all()
    assert (centro_c >= 1280).all() and (centro_c < 1344).all()
    assert len(r) in (36, 42, 49)          # 6 ou 7 pixels de 10 m por lado


def test_entrada_da_rede():
    cube = {"data": np.full((2, 3, 4, 4), 1000, np.int16), "valid": np.ones((2, 4, 4), bool)}
    cube["valid"][1, 0, 0] = False
    x = X.window(cube, 0, 4, 0, 4, None, 12)
    assert x.shape == (4, 12, 4, 4)        # 3 bandas + canal de validade, 12 datas
    assert np.allclose(x[:3, 0], 0.1) and (x[3, 0] == 1).all()
    assert (x[:, 1, 0, 0] == 0).all()      # nuvem: bandas e validade zeradas
    assert (x[:, 2:] == 0).all()           # datas que faltam: zeros
    assert X.window(cube, 0, 4, 0, 4, 0, 12).shape == (4, 4, 4)


def test_rotulo_linha_central():
    import geopandas as gpd
    from shapely.geometry import LineString

    g = aoi_grid(CFG, "amz_ro_holdout", 64)
    x0, y0, x1, y1 = g.bounds
    linha = LineString([(x0 + 1, y1 - 1), (x1 - 1, y0 + 1)])     # diagonal da área
    lab = L.road_label(gpd.GeoDataFrame(geometry=[linha], crs=g.crs), g)
    n = g.shape[0]
    assert lab[np.arange(n), np.arange(n)].all()
    assert lab.sum() < 4 * n                                     # uma linha fina, não uma faixa
    assert L.road_length_km(gpd.GeoDataFrame(geometry=[linha], crs=g.crs), g) == pytest.approx(
        linha.length / 1000, rel=1e-6)


def test_tversky_pesa_falsos_positivos_com_beta():
    beta = CFG["modelo"]["beta_tversky"]
    y = torch.tensor([1.0, 1.0, 0.0])
    certo, errado = 30.0, -30.0
    assert MD.tversky_loss(torch.tensor([certo, certo, errado]), y, beta) < 1e-4
    um_fp = MD.tversky_loss(torch.tensor([certo, certo, certo]), y, beta)      # 2 acertos, 1 falso positivo
    um_fn = MD.tversky_loss(torch.tensor([certo, errado, errado]), y, beta)    # 1 acerto, 1 falso negativo
    assert um_fp.item() == pytest.approx(1 - 2 / (2 + beta), abs=1e-4)
    assert um_fn.item() == pytest.approx(1 - 1 / (1 + (1 - beta)), abs=1e-4)


def _campo_de_visao(model, x) -> int:
    """Largura (px) do quadrado de entrada que influencia o pixel central da saída."""
    model.eval()
    x = x.clone().requires_grad_()
    out = model(x)
    c = out.shape[-1] // 2
    out[0, 0, c, c].backward()
    g = x.grad.abs()
    while g.dim() > 2:
        g = g.sum(0)
    linhas = torch.nonzero(g.sum(1) > 0).flatten()
    return int(linhas.max() - linhas.min() + 1)


def test_margem_da_previsao_cobre_o_campo_de_visao():
    """Com margem >= metade do campo de visão, prever em janelas dá o mesmo que prever a área inteira."""
    import inspect

    margem = inspect.signature(MD.predict).parameters["margin"].default
    assert margem % 2 ** CFG["modelo"]["niveis"] == 0, "a janela precisa começar alinhada às reduções da U-Net"
    torch.manual_seed(0)
    for nome in MD.MODELS:
        model = MD.make_model(nome, 8, CFG)
        x = torch.rand((1, 8, CFG["dados"]["datas"], 192, 192) if nome == "unet_tempo" else (1, 8, 192, 192))
        assert _campo_de_visao(model, x) <= 2 * margem, nome


@pytest.mark.skipif(not METRICAS.exists(), reason="notebook ainda não executado (sem resultados/metricas.csv)")
def test_metricas_salvas():
    m = pd.read_csv(METRICAS)
    assert len(m) > 0
    for c in ("precisao", "revocacao", "f1", "iou"):
        v = m[c].dropna()
        assert ((v >= 0) & (v <= 1)).all(), c
    treino = {g["origem"]: set(g["treino"]) for g in X.design(CFG)}
    for origem, teste in zip(m["treino"], m["teste"]):
        assert teste not in treino[origem], f"{origem} avaliado numa área de treino ({teste})"
