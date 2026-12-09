"""Locais usados nos testes (coordenadas aproximadas do centro urbano)."""

SITES = {
    "paranagua":    (-25.52, -48.51, "PR"),  # referência (trabalho original)
    "medianeira":   (-25.30, -54.09, "PR"),
    "cascavel":     (-24.96, -53.46, "PR"),
    "toledo":       (-24.72, -53.74, "PR"),
    "londrina":     (-23.31, -51.16, "PR"),
    "ponta_grossa": (-25.09, -50.16, "PR"),
    "guarapuava":   (-25.39, -51.46, "PR"),
    "pato_branco":  (-26.23, -52.67, "PR"),
    "passo_fundo":  (-28.26, -52.41, "RS"),
    "dourados":     (-22.22, -54.81, "MS"),
    "rio_verde":    (-17.80, -50.93, "GO"),
    "sorriso":      (-12.55, -55.71, "MT"),
}

TZ = "America/Sao_Paulo"

import os  # noqa: E402
if os.environ.get("HDS_SITES"):  # teste com subconjunto de locais
    SITES = {k: v for k, v in SITES.items() if k in os.environ["HDS_SITES"].split(",")}
