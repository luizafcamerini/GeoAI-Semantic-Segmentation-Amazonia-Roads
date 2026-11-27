"""Aquisição de dados: descoberta STAC, leitura de COGs na grade de cada área, cache local.

Fontes:
  * Brazil Data Cube (INPE): cubos Sentinel-2 (S2-16D) e CBERS-4/4A WFI (CBERS-WFI-8D), só no Brasil;
  * Microsoft Planetary Computer: Sentinel-2 L2A na Dinamarca (e no Brasil se o BDC falhar);
  * OpenStreetMap (Overpass, via osmnx): linhas centrais das vias.
Tudo fica em data/, com o tamanho da área no nome do arquivo (o modo rápido e o completo não se misturam).
"""
from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject

from .config import DATA, Grid, load_json, save_json

CHOICES_FILE = DATA / "escolhas_colecoes.json"

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="2",
    GDAL_HTTP_TIMEOUT="60",
    VSI_CACHE="TRUE",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
)

# Sentinel-2 L2A, classificação da cena (SCL) considerada limpa: vegetação, solo, água, não classificado, neve
S2_SCL_CLEAR = (4, 5, 6, 7, 11)
# CBERS/WFI do BDC, máscara CMASK: 127 = limpo, 255 = nuvem/sombra, 0 = sem dado
WFI_CMASK_CLEAR = (127,)

SENSORS = {
    # bandas renomeadas para um vocabulário comum
    "s2": {"bands": {"B02": "blue", "B03": "green", "B04": "red", "B05": "rededge", "B08": "nir",
                     "B11": "swir1", "B12": "swir2"},
           "mask": "SCL", "clear": S2_SCL_CLEAR, "scale": 1e-4},
    "cbers": {"bands": {"BAND13": "blue", "BAND14": "green", "BAND15": "red", "BAND16": "nir"},
              "mask": "CMASK", "clear": WFI_CMASK_CLEAR, "scale": 1e-4},
}


# --------------------------------------------------------------------------------------
# descoberta STAC
# --------------------------------------------------------------------------------------
def list_collections(stac_url: str) -> list[dict]:
    from pystac_client import Client

    client = Client.open(stac_url)
    return [{"id": c.id, "title": c.title or ""} for c in client.get_collections()]


def choose_collection(collections: list[dict], padrao: dict, key: str) -> str | None:
    """Coleção cujo id + título contém todos os termos de `incluir` (sem diferenciar maiúsculas).

    Entre as que casam, vence a versão mais alta (ex.: S2-16D-2 em vez de S2-16D-1).
    """
    def text(c):
        return f"{c['id']} {c['title']}".lower()

    hits = [c for c in collections
            if all(t in text(c) for t in padrao["incluir"]) and not any(t in text(c) for t in padrao.get("excluir", []))]
    if not hits:
        return None

    def version(c):
        tail = c["id"].rsplit("-", 1)[-1]
        return int(tail) if tail.isdigit() else 0

    best = max(hits, key=version)
    choices = load_json(CHOICES_FILE, {})
    choices[key] = {"escolhida": best["id"], "titulo": best["title"], "candidatas": [h["id"] for h in hits]}
    save_json(choices, CHOICES_FILE)
    return best["id"]


def search_items(stac_url: str, collection: str, bbox_ll, year: int, query: dict | None = None) -> list:
    from pystac_client import Client

    client = Client.open(stac_url)
    search = client.search(collections=[collection], bbox=list(bbox_ll),
                           datetime=f"{year}-01-01/{year}-12-31", query=query, max_items=5000)
    items = list(search.items())
    items.sort(key=lambda it: it.datetime or it.properties.get("start_datetime"))
    return items


def item_date(item) -> dt.date:
    d = item.datetime or dt.datetime.fromisoformat(item.properties["start_datetime"].replace("Z", "+00:00"))
    return d.date()


def group_by_date(items) -> dict[dt.date, list]:
    out: dict[dt.date, list] = {}
    for it in items:
        out.setdefault(item_date(it), []).append(it)
    return dict(sorted(out.items()))


def pick_regular(dates: list, n: int) -> list:
    """`n` elementos igualmente espaçados ao longo da lista (todos, se houver `n` ou menos)."""
    if len(dates) <= n:
        return list(dates)
    idx = np.unique(np.round(np.linspace(0, len(dates) - 1, n)).astype(int))
    return [dates[i] for i in idx]


# --------------------------------------------------------------------------------------
# leitura de rasters
# --------------------------------------------------------------------------------------
def read_to_grid(href: str, grid: Grid, resampling=Resampling.nearest, src_nodata=None) -> np.ndarray:
    """Lê a parte de um raster (remoto) que cobre `grid`, reprojetada para ela. Sem dado -> NaN."""
    path = "/vsicurl/" + href if href.startswith("http") else href
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(path) as src:
            nod = src.nodata if src_nodata is None else src_nodata
            with WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.shape[1], height=grid.shape[0],
                           resampling=resampling, src_nodata=nod, nodata=nod) as vrt:
                arr = vrt.read(1).astype("float32")
                if nod is not None:
                    arr[arr == nod] = np.nan
    return arr


def _retry(fn, tries=3, wait=3):
    for k in range(tries):
        try:
            return fn()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(wait * (k + 1))


def mosaic_first_valid(arrs: list[np.ndarray]) -> np.ndarray:
    out = arrs[0].copy()
    for a in arrs[1:]:
        fill = np.isnan(out)
        out[fill] = a[fill]
    return out


def cube_path(aoi: str, key: str, size_m: int) -> Path:
    return DATA / "cubos" / f"{aoi}__{key}__{size_m}m.npz"


def _load_cached(path: Path, grid: Grid) -> dict | None:
    if not path.exists():
        return None
    c = dict(np.load(path, allow_pickle=True))
    assert c["valid"].shape[1:] == grid.shape, f"cache {path.name} não corresponde à grade {grid.shape}"
    return c


# --------------------------------------------------------------------------------------
# cubos do BDC: composições regulares, um ou mais tiles por data
# --------------------------------------------------------------------------------------
def load_bdc_cube(cfg: dict, aoi: str, grid: Grid, sensor: str, collection: str, n_dates: int,
                  workers: int = 8) -> dict:
    """Cubo do BDC na grade da área: data int16 [T, C, H, W] (reflectância × 10 000, -9999 = sem dado),
    valid bool [T, H, W] (observação sem nuvem), dates, bands, fonte."""
    path = cube_path(aoi, f"{sensor}_{grid.res}", grid.size_m)
    cached = _load_cached(path, grid)
    if cached is not None:
        return cached
    spec = SENSORS[sensor]
    items = search_items(cfg["fontes"]["bdc_stac"], collection, grid.bounds_lonlat(0.01), cfg["projeto"]["ano"])
    if not items:
        raise RuntimeError(f"sem itens {collection} para {aoi}")
    by_date = group_by_date(items)
    dates = pick_regular(list(by_date), n_dates)
    asset_names = list(spec["bands"]) + [spec["mask"]]

    def read_one(args):
        d, a = args
        hrefs = [it.assets[a].href for it in by_date[d] if a in it.assets]
        rs = Resampling.nearest if a == spec["mask"] else Resampling.bilinear
        return (d, a), mosaic_first_valid([_retry(lambda h=h: read_to_grid(h, grid, rs)) for h in hrefs])

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(read_one, [(d, a) for d in dates for a in asset_names]))

    T, C = len(dates), len(spec["bands"])
    H, W = grid.shape
    data = np.full((T, C, H, W), -9999, np.int16)
    valid = np.zeros((T, H, W), bool)
    for t, d in enumerate(dates):
        ok = np.isin(np.nan_to_num(res[(d, spec["mask"])], nan=-1), spec["clear"])
        for c, b in enumerate(spec["bands"]):
            v = res[(d, b)] * spec["scale"]
            ok &= np.isfinite(v)
            data[t, c] = np.where(np.isfinite(v), np.clip(v * 1e4, -9998, 32767), -9999).astype(np.int16)
        valid[t] = ok
    out = dict(data=data, valid=valid, dates=np.array([str(d) for d in dates]),
               bands=np.array(list(spec["bands"].values())), res=grid.res, sensor=sensor, fonte=f"BDC:{collection}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


# --------------------------------------------------------------------------------------
# Sentinel-2 L2A do Planetary Computer, composto em períodos de 16 dias (mesmo calendário do cubo do BDC)
# --------------------------------------------------------------------------------------
def load_pc_s2_cube(cfg: dict, aoi: str, grid: Grid, n_dates: int, scenes_per_bin: int = 2,
                    max_cloud: float = 60, workers: int = 8) -> dict:
    """Mediana das observações limpas das 2 cenas menos nubladas de cada período de 16 dias."""
    path = cube_path(aoi, f"s2_{grid.res}", grid.size_m)
    cached = _load_cached(path, grid)
    if cached is not None:
        return cached
    spec = SENSORS["s2"]
    year = cfg["projeto"]["ano"]
    items = search_items(cfg["fontes"]["pc_stac"], "sentinel-2-l2a", grid.bounds_lonlat(0.01), year,
                         query={"eo:cloud_cover": {"lt": max_cloud}})
    if not items:
        raise RuntimeError(f"sem cenas S2 L2A no Planetary Computer para {aoi}")
    start = dt.date(year, 1, 1)
    bins: dict[int, list] = {}
    for it in items:
        k = (item_date(it) - start).days // 16
        bins.setdefault(min(k, 22), []).append(it)
    chosen = pick_regular(sorted(bins), n_dates)
    asset_names = list(spec["bands"]) + ["SCL"]

    import planetary_computer

    def read_scene(args):
        it, a = args
        rs = Resampling.nearest if a == "SCL" else Resampling.bilinear
        # assina na hora da leitura: o token SAS vale ~45 min e o download todo pode passar disso
        # (sign_url reaproveita o token em cache e pede outro quando falta menos de 1 min)
        return (it.id, a), _retry(lambda: read_to_grid(planetary_computer.sign_url(it.assets[a].href), grid, rs,
                                                       src_nodata=0))

    scenes = {k: sorted(bins[k], key=lambda it: it.properties.get("eo:cloud_cover", 100))[:scenes_per_bin] for k in chosen}
    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(read_scene, [(it, a) for k in chosen for it in scenes[k] for a in asset_names]))

    T, C = len(chosen), len(spec["bands"])
    H, W = grid.shape
    data = np.full((T, C, H, W), -9999, np.int16)
    valid = np.zeros((T, H, W), bool)
    for t, k in enumerate(chosen):
        stack = []
        for it in scenes[k]:
            ok = np.isin(np.nan_to_num(res[(it.id, "SCL")], nan=-1), S2_SCL_CLEAR)
            # a partir da linha de processamento 04.00, o L2A soma 1000 à reflectância (× 10 000)
            off = 1000 if float(it.properties.get("s2:processing_baseline", "0") or 0) >= 4.0 else 0
            bands = np.stack([(res[(it.id, b)] - off) for b in spec["bands"]])
            bands[:, ~ok] = np.nan
            stack.append(bands)
        med = np.nanmedian(np.stack(stack), axis=0) if len(stack) > 1 else stack[0]
        data[t] = np.where(np.isfinite(med), np.clip(med, -9998, 32767), -9999).astype(np.int16)
        valid[t] = np.all(np.isfinite(med), axis=0)
    out = dict(data=data, valid=valid, dates=np.array([str(start + dt.timedelta(days=16 * k)) for k in chosen]),
               bands=np.array(list(spec["bands"].values())), res=grid.res, sensor="s2",
               fonte="PlanetaryComputer:sentinel-2-l2a (mediana de 16 dias)")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


# --------------------------------------------------------------------------------------
# redução de resolução (mesmas datas, média dos pixels)
# --------------------------------------------------------------------------------------
def degrade_cube(cube: dict, src_grid: Grid, dst_res: int, min_valid_frac: float = 0.5) -> dict:
    """Agrega um cubo de 10 m para `dst_res` pela média dos subpixels válidos (ponderada pela área).

    O pixel grande só é válido se pelo menos metade da sua área tiver observação limpa.
    """
    dst = src_grid.at(dst_res)
    T, C, H, W = cube["data"].shape
    h, w = dst.shape
    data = np.full((T, C, h, w), -9999, np.int16)
    valid = np.zeros((T, h, w), bool)
    for t in range(T):
        vf = np.zeros((h, w), np.float32)
        reproject(cube["valid"][t].astype(np.float32), vf, src_transform=src_grid.transform, src_crs=src_grid.crs,
                  dst_transform=dst.transform, dst_crs=dst.crs, resampling=Resampling.average)
        ok = vf >= min_valid_frac
        for c in range(C):
            src = cube["data"][t, c].astype(np.float32)
            src[~cube["valid"][t]] = np.nan
            out = np.full((h, w), np.nan, np.float32)
            reproject(src, out, src_transform=src_grid.transform, src_crs=src_grid.crs, src_nodata=np.nan,
                      dst_transform=dst.transform, dst_crs=dst.crs, dst_nodata=np.nan, resampling=Resampling.average)
            data[t, c] = np.where(ok & np.isfinite(out), out, -9999).astype(np.int16)
        valid[t] = ok & np.all(data[t] != -9999, axis=0)
    return dict(data=data, valid=valid, dates=cube["dates"], bands=cube["bands"], res=dst_res,
                sensor=str(cube["sensor"]), fonte=f"{cube['fonte']} reduzido de {src_grid.res} para {dst_res} m (média)")


# --------------------------------------------------------------------------------------
# estradas do OpenStreetMap
# --------------------------------------------------------------------------------------
def load_osm_roads(cfg: dict, aoi: str, grid: Grid):
    """Vias (highway=*) do OSM dentro da área, via osmnx/Overpass, no CRS da grade. Cache em GeoPackage."""
    import geopandas as gpd

    path = DATA / "vetores" / f"{aoi}__osm_estradas__{grid.size_m}m.gpkg"
    if path.exists():
        return gpd.read_file(path)
    import osmnx as ox

    ox.settings.http_user_agent = cfg["projeto"]["user_agent"]
    ox.settings.requests_timeout = 180
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(DATA / "osmnx_cache")
    w, s, e, n = grid.bounds_lonlat(0.002)
    # instâncias públicas do Overpass vivem lotadas: tenta de novo, com espera e espelhos
    endpoints = [cfg["fontes"]["overpass"]] + cfg["fontes"].get("overpass_espelhos", [])
    erros, gdf = [], None
    for tentativa in range(3):
        for url in endpoints:
            ox.settings.overpass_url = url.rsplit("/interpreter", 1)[0]
            try:
                gdf = ox.features.features_from_bbox((w, s, e, n), tags={"highway": True})
                break
            except Exception as ex:  # noqa: BLE001
                erros.append(f"{url}: {str(ex)[:80]}")
        if gdf is not None:
            break
        time.sleep(20 * (tentativa + 1))
    if gdf is None:
        raise RuntimeError("Overpass indisponível: " + " | ".join(erros[-3:]))
    gdf = gdf[gdf.geom_type.isin(["LineString", "MultiLineString"])].reset_index()
    gdf = gdf[~gdf["highway"].astype(str).isin(cfg["estradas"]["tipos_excluidos"])]
    keep = [c for c in ["osmid", "highway", "surface", "name", "geometry"] if c in gdf.columns]
    gdf = gdf[keep].copy()
    for c in keep:
        if c != "geometry":
            gdf[c] = gdf[c].astype(str)
    gdf = gdf.to_crs(grid.crs)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GPKG")
    return gdf
