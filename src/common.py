"""Caminhos, configuração global e utilitários de checkpoint."""
import json
import time
from pathlib import Path

import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAIRS = DATA / "pairs"
_OUT = Path(os.environ["HDS_OUT"]) if os.environ.get("HDS_OUT") else ROOT  # teste: saída separada
RES = _OUT / "results"
PREDS = RES / "preds"
FIGS = RES / "figs"
STATE = _OUT / "state"
for p in (PAIRS, PREDS, FIGS, STATE):
    p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- desenho experimental
TRAIN_YEAR = 2024          # previsões reais para treino
TEST_YEAR = 2025           # teste final intocado
FC_START = "2024-01-22"    # início das previsões arquivadas com D1-D3
ISSUE_HOURS = (0, 6, 12, 18)
HORIZONS = range(1, 73)
BANDS = {"1-24": (1, 24), "25-48": (25, 48), "49-72": (49, 72), "1-72": (1, 72), "1-6": (1, 6)}
PURGE_DAYS = 4             # intervalo entre blocos de treino/validação (72 h alvo + 24 h defasagem)
BUFFER_KM = 100            # zona de exclusão na validação por região
SEED = 42
N_JOBS = 4

REGIONS = {
    "paranagua": "litoral", "medianeira": "oeste_pr", "cascavel": "oeste_pr", "toledo": "oeste_pr",
    "londrina": "norte_pr", "ponta_grossa": "centro_pr", "guarapuava": "centro_pr",
    "pato_branco": "sudoeste_pr", "passo_fundo": "rs", "dourados": "ms", "rio_verde": "go",
    "sorriso": "mt",
}
# grupos de locais para CV espaço-temporal interna (ajuste de limiar/hiperparâmetros)
SITE_FOLDS = [
    ["paranagua", "londrina", "passo_fundo", "sorriso"],
    ["medianeira", "ponta_grossa", "dourados", "pato_branco"],
    ["cascavel", "toledo", "guarapuava", "rio_verde"],
]


def done(key):
    return (STATE / f"{key}.done").exists()


def mark(key, info=None):
    (STATE / f"{key}.done").write_text(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                    "info": info or {}}))


def log(msg):
    print(time.strftime("[%H:%M:%S] "), msg, flush=True)
