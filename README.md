# Detecção de estradas em séries temporais de satélite de baixa resolução (Brasil)

Reproduzimos o modelo de Oehmcke et al. (2019), *Detecting Hardly Visible Roads in Low-Resolution Satellite Time
Series Data* (arXiv:1912.05026): uma U-Net que recebe uma série temporal do Sentinel-2. Depois levamos o modelo ao
Brasil. Ele é treinado no Brasil e na Dinamarca (onde o artigo foi feito) e avaliado em áreas nunca vistas, a 10 m
(Sentinel-2) e a 64 m (CBERS-4/4A).

Notebook principal: `classificacao_terreno_br.ipynb`. Parâmetros, cada um com a sua origem (artigo, cálculo ou
escolha nossa): `config.yaml`. Funções: `src/`.

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv -r requirements.txt
.venv/Scripts/python -m ipykernel install --user --name classificacao-terreno-br   # opcional
# modo rápido (padrão), de ponta a ponta:
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 classificacao_terreno_br.ipynb
# testes (desenho sem vazamento, grades, entrada da rede, rótulo, perda):
.venv/Scripts/python -m pytest -q tests
```

- O modo completo (áreas de 28,8 km em vez de 9,6 km) roda com `MODO_RAPIDO=0` (variável de ambiente) ou com
  `projeto.modo_rapido: false` no `config.yaml`. Numa CPU, leva várias horas.
- Os downloads ficam em cache em `data/`, com o tamanho da área no nome do arquivo. Nada é baixado de novo.
- Os modelos treinados também ficam em cache, em `data/modelos/`. No modo rápido, o primeiro treino leva ~1h30 numa
  CPU; depois o notebook roda em minutos. Mudar um parâmetro de treino no `config.yaml` força um treino novo.
- As saídas vão para `resultados/`: `metricas.csv`, a figura dos resultados e as estradas previstas em Rondônia
  (`rede_estradas_predita_holdout.gpkg`, para abrir no QGIS).
- Nenhuma fonte pede credencial. As imagens vêm do Brazil Data Cube (INPE) e do Planetary Computer (Microsoft), e
  as estradas do OpenStreetMap.
