"""Orquestração: acesso aos dados (com cache), desenho dos testes, entradas das redes, treino e avaliação."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from . import data as D
from . import labels as L
from . import metrics as MT
from . import models as MD
from .config import DATA, aoi_grid, aois

# chave dos dados -> (sensor, resolução em m, origem)
DATA_KEYS = {
    "s2_10": ("s2", 10, "Sentinel-2 10 m"),
    "s2_64": ("s2", 64, "Sentinel-2 reduzido para 64 m"),
    "cbers_64": ("cbers", 64, "CBERS-4/4A WFI 64 m"),
}


class Store:
    """Acesso preguiçoso e com cache aos cubos, às estradas e aos rótulos de cada área."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.collections: dict[str, str | None] = {}
        self._cubes, self._roads, self._labels, self._dates = {}, {}, {}, {}

    def grid(self, aoi: str, res: int):
        return aoi_grid(self.cfg, aoi, res)

    def is_br(self, aoi: str) -> bool:
        return self.cfg["aois"][aoi]["pais"] == "BR"

    def cube(self, aoi: str, key: str) -> dict:
        if (aoi, key) in self._cubes:
            return self._cubes[(aoi, key)]
        sensor, res, _ = DATA_KEYS[key]
        n = self.cfg["dados"]["datas"]
        size = self.cfg["run"]["tamanho_aoi_m"]
        if key == "s2_64":  # mesmas datas e sensor do cubo de 10 m; só o tamanho do pixel muda
            path = D.cube_path(aoi, key, size)
            if path.exists():
                c = dict(np.load(path, allow_pickle=True))
            else:
                c = D.degrade_cube(self.cube(aoi, "s2_10"), self.grid(aoi, 10), res)
                np.savez_compressed(path, **c)
        elif sensor == "cbers":
            if not self.is_br(aoi):
                raise RuntimeError(f"o CBERS (cubo do BDC) só cobre o Brasil, não {aoi}")
            c = D.load_bdc_cube(self.cfg, aoi, self.grid(aoi, res), "cbers", self.collections.get("cbers"), n)
        elif not self.is_br(aoi):  # fora do Brasil, Sentinel-2 do Planetary Computer
            c = D.load_pc_s2_cube(self.cfg, aoi, self.grid(aoi, res), n)
        else:
            try:
                c = D.load_bdc_cube(self.cfg, aoi, self.grid(aoi, res), "s2", self.collections.get("s2"), n)
            except Exception:  # noqa: BLE001  (BDC fora do ar: mesmo sensor pelo Planetary Computer)
                c = D.load_pc_s2_cube(self.cfg, aoi, self.grid(aoi, res), n)
        self._cubes[(aoi, key)] = c
        return c

    def available(self, aoi: str, key: str) -> bool:
        if DATA_KEYS[key][0] == "cbers" and not self.is_br(aoi):
            return False
        self.cube(aoi, key)
        return True

    def clearest_date(self, aoi: str, key: str) -> int:
        """Índice da data mais limpa, a entrada da U-Net de uma data.

        Entre as datas com mais pixels sem nuvem (até 1 ponto percentual abaixo da melhor), escolhe a de
        azul mais escuro: névoa e fumaça clareiam o azul e escapam da máscara de nuvem.
        """
        if key == "s2_64":  # mesmas datas do cubo de 10 m: a mesma escolha nas duas resoluções
            key = "s2_10"
        if (aoi, key) not in self._dates:
            c = self.cube(aoi, key)
            v = c["valid"]
            frac = v.reshape(len(v), -1).mean(1)
            blue = np.array([np.median(c["data"][t, 0][v[t]]) if v[t].any() else np.inf for t in range(len(v))])
            cand = np.flatnonzero(frac >= frac.max() - 0.01)
            self._dates[(aoi, key)] = int(cand[np.argmin(blue[cand])])
        return self._dates[(aoi, key)]

    def roads(self, aoi: str):
        if aoi not in self._roads:
            self._roads[aoi] = D.load_osm_roads(self.cfg, aoi, self.grid(aoi, 10))
        return self._roads[aoi]

    def label(self, aoi: str, res: int) -> np.ndarray:
        if (aoi, res) not in self._labels:
            self._labels[(aoi, res)] = L.road_label(self.roads(aoi), self.grid(aoi, res))
        return self._labels[(aoi, res)]

    def clear_cubes(self) -> None:
        """Libera a memória dos cubos (no modo completo, eles ocupam vários GB)."""
        self._cubes.clear()


# --------------------------------------------------------------------------------------
# desenho dos testes
# --------------------------------------------------------------------------------------
def design(cfg: dict) -> list[dict]:
    """Dois treinos (Brasil e Dinamarca), cada um avaliado em áreas que nunca viu.

    * Dinamarca -> Dinamarca: reprodução do artigo, no tile de teste dele;
    * Brasil -> Brasil: prova final em Rondônia;
    * Dinamarca -> Brasil: o mesmo modelo dinamarquês, avaliado em Rondônia (transferência).
    """
    br_prova, dk_prova = aois(cfg, "BR", "holdout"), aois(cfg, "DK", "holdout")
    grupos = [
        {"origem": "Brasil", "treino": aois(cfg, "BR", "treino"), "teste": br_prova,
         "dados": ["s2_10", "s2_64", "cbers_64"]},
        {"origem": "Dinamarca", "treino": aois(cfg, "DK", "treino"), "teste": dk_prova + br_prova,
         "dados": ["s2_10", "s2_64"]},       # o CBERS não cobre a Europa
    ]
    check_design(grupos, cfg)
    return grupos


def check_design(grupos: list[dict], cfg: dict) -> None:
    holdout = set(aois(cfg, papel="holdout"))
    for g in grupos:
        assert g["treino"] and g["teste"], g
        assert not holdout & set(g["treino"]), f"área de prova usada no treino: {g['origem']}"
        assert not set(g["treino"]) & set(g["teste"]), f"área em treino e teste: {g['origem']}"


# --------------------------------------------------------------------------------------
# entradas das redes
# --------------------------------------------------------------------------------------
def window(cube: dict, r0: int, r1: int, c0: int, c1: int, date: int | None, n_dates: int) -> np.ndarray:
    """Entrada da rede numa janela do cubo: reflectância (0 a 1) de cada banda + um canal "observação válida".

    Pixels com nuvem viram 0 (e 0 no canal de validade). `date` = uma data só ([canais, h, w], para a U-Net);
    `date=None` = todas as datas, completadas com zeros até `n_dates` ([canais, T, h, w], para a U-Net+Tempo).
    """
    d = cube["data"][:, :, r0:r1, c0:c1].astype(np.float32) / 1e4
    v = cube["valid"][:, r0:r1, c0:c1]
    x = np.concatenate([np.where(v[:, None], np.clip(d, 0, 1), 0), v[:, None]], 1).astype(np.float32)
    if date is not None:
        return x[date]
    if len(x) < n_dates:
        x = np.concatenate([x, np.zeros((n_dates - len(x),) + x.shape[1:], np.float32)])
    return np.ascontiguousarray(x.transpose(1, 0, 2, 3))


def _input_fn(store: Store, aoi: str, key: str, model_name: str):
    cube = store.cube(aoi, key)
    date = store.clearest_date(aoi, key) if model_name == "unet" else None
    n = store.cfg["dados"]["datas"]
    return lambda r0, r1, c0, c1: window(cube, r0, r1, c0, c1, date, n)


def model_path(cfg: dict, grupo: dict, model_name: str, key: str):
    """Arquivo do modelo treinado. O nome leva um resumo (hash) das seções `modelo` e `dados` do config.yaml,
    do tamanho, do ano, da semente e das áreas de treino: mudar qualquer um deles leva a um arquivo novo,
    e o modelo é treinado de novo."""
    chave = {"modelo": cfg["modelo"], "dados": cfg["dados"], "tamanho": cfg["run"]["tamanho_aoi_m"],
             "projeto": {k: cfg["projeto"][k] for k in ("ano", "seed")},
             "treino": {a: cfg["aois"][a]["centro"] for a in grupo["treino"]}}
    h = hashlib.sha1(json.dumps(chave, sort_keys=True).encode()).hexdigest()[:10]
    return DATA / "modelos" / f"{grupo['origem']}__{model_name}__{key}__{h}.pt"


def train_one(store: Store, grupo: dict, model_name: str, key: str, log=None) -> dict:
    """Treina um modelo nas áreas de treino do grupo e prevê as áreas de teste inteiras.

    O modelo treinado fica em cache em data/modelos/ e é reaproveitado se os parâmetros não mudaram.
    """
    cfg = store.cfg
    sensor, res, _ = DATA_KEYS[key]
    torch.manual_seed(cfg["projeto"]["seed"])
    model = MD.make_model(model_name, len(D.SENSORS[sensor]["bands"]) + 1, cfg)  # bandas + canal de validade
    path = model_path(cfg, grupo, model_name, key)
    do_cache = path.exists()
    if do_cache:
        salvo = torch.load(path)
        model.load_state_dict(salvo["pesos"])
        model.eval()
        history, minutos = salvo["perdas"], salvo["minutos"]
    else:
        t0 = time.time()
        history = _fit(store, grupo, model, model_name, key, log)
        minutos = (time.time() - t0) / 60
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"pesos": model.state_dict(), "perdas": history, "minutos": minutos}, path)
    mult = 2 ** cfg["modelo"]["niveis"]
    prob = {a: MD.predict(model, _input_fn(store, a, key, model_name), store.grid(a, res).shape, mult)
            for a in grupo["teste"]}
    return {"modelo": model, "perdas": history, "minutos": minutos, "prob": prob, "do_cache": do_cache}


def _fit(store: Store, grupo: dict, model, model_name: str, key: str, log=None) -> list[float]:
    """Treino com recortes aleatórios das áreas de treino. Os dois modelos recebem os mesmos recortes (mesma semente)."""
    cfg = store.cfg
    res = DATA_KEYS[key][1]
    p = cfg["dados"]["recorte_m"] // res                       # 256 px a 10 m; 40 px a 64 m
    # recortes por área em cada época: o suficiente para cobrir a área uma vez, em média
    k = round((cfg["run"]["tamanho_aoi_m"] / cfg["dados"]["recorte_m"]) ** 2)
    bs = cfg["modelo"]["lote"]
    inputs = {a: _input_fn(store, a, key, model_name) for a in grupo["treino"]}
    labels = {a: store.label(a, res) for a in grupo["treino"]}
    rng = np.random.default_rng(cfg["projeto"]["seed"])
    n_batches = -(-len(grupo["treino"]) * k // bs)

    def epoch():
        jobs = [(a, *rng.integers(0, labels[a].shape[0] - p + 1, 2)) for a in grupo["treino"] for _ in range(k)]
        rng.shuffle(jobs)
        for i in range(0, len(jobs), bs):
            xs, ys = [], []
            for a, r, c in jobs[i:i + bs]:
                x, y = inputs[a](r, r + p, c, c + p), labels[a][r:r + p, c:c + p]
                if rng.random() < 0.5:                         # espelhamento horizontal
                    x, y = x[..., ::-1], y[:, ::-1]
                if rng.random() < 0.5:                         # espelhamento vertical
                    x, y = x[..., ::-1, :], y[::-1, :]
                xs.append(np.ascontiguousarray(x))
                ys.append(np.ascontiguousarray(y))
            yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)[:, None].astype(np.float32))

    return MD.train(model, n_batches, epoch, cfg, log)


# --------------------------------------------------------------------------------------
# avaliação (sempre na grade de 10 m)
# --------------------------------------------------------------------------------------
def evaluate(store: Store, aoi: str, pred: np.ndarray, res: int) -> dict:
    cfg = store.cfg
    lab10 = store.label(aoi, 10)
    pred10 = MT.to_grid10(pred, res, lab10.shape[0])
    return MT.evaluate(lab10, pred10, cfg["dados"]["recorte_m"] // 10, cfg["modelo"]["bootstrap"], cfg["projeto"]["seed"])


def ceiling(store: Store, aoi: str, res: int) -> dict:
    """Teto em `res`: o próprio rótulo de `res` m, ampliado e comparado com o de 10 m.

    É um limite máximo: supõe que toda via do OSM aparece na imagem, o que pode não valer para as vias
    mais estreitas que o pixel.
    """
    return evaluate(store, aoi, store.label(aoi, res), res)
