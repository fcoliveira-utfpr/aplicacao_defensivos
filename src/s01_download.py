"""T1 - Baixa ERA5 horário (2015-2025) e previsões arquivadas (Previous Runs, D0-D3)
para todos os locais em sites.py, via Open-Meteo. Salva parquet em data/.

uso: .venv/bin/python src/s01_download.py [era5|fcst|all]
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from sites import SITES, TZ  # noqa: E402
from import_csv import restore_missing_parquets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
(DATA / "era5").mkdir(parents=True, exist_ok=True)
(DATA / "fcst").mkdir(parents=True, exist_ok=True)

ERA5_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "wind_speed_10m", "wind_gusts_10m", "wind_direction_10m",
    "precipitation", "cloud_cover", "shortwave_radiation", "surface_pressure",
]
FCST_VARS = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_gusts_10m", "precipitation", "cloud_cover",
]
FCST_VARS_MM = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
FCST_MODELS = ["best_match", "ecmwf_ifs025", "gfs_seamless"]
LEADS = [0, 1, 2, 3]  # previous_dayN


def get(url, params, tries=10):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=180)
            if r.status_code == 200:
                return r.json()
            print("  HTTP", r.status_code, r.text[:200])
        except requests.RequestException as e:
            print("  erro", e)
        time.sleep(30 * (i + 1))
    raise RuntimeError(f"falhou: {url} {params.get('latitude')}")


def era5(site, lat, lon):
    out = DATA / "era5" / f"{site}.parquet"
    if out.exists():
        return
    frames = []
    for y0, y1 in [(2015, 2019), (2020, 2025)]:
        j = get("https://archive-api.open-meteo.com/v1/archive", dict(
            latitude=lat, longitude=lon, start_date=f"{y0}-01-01", end_date=f"{y1}-12-31",
            hourly=",".join(ERA5_VARS), models="era5", timezone=TZ))
        frames.append(pd.DataFrame(j["hourly"]))
        time.sleep(3)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    df.attrs.update(grid_lat=j["latitude"], grid_lon=j["longitude"], elev=j["elevation"])
    df.to_parquet(out)
    print(f"  era5 {site}: {len(df)} h, grade {j['latitude']},{j['longitude']} elev {j['elevation']}")


def fcst(site, lat, lon, model):
    out = DATA / "fcst" / f"{site}__{model}.parquet"
    if out.exists():
        return
    vars_ = FCST_VARS if model == "best_match" else FCST_VARS_MM
    hourly = [f"{v}_previous_day{d}" for v in vars_ for d in LEADS if d > 0]
    frames = []
    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    for m0 in months:
        y0, y1 = m0.strftime("%Y-%m-%d"), (m0 + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
        params = dict(latitude=lat, longitude=lon, start_date=y0, end_date=y1,
                      hourly=",".join(hourly), timezone=TZ)
        if model != "best_match":
            params["models"] = model
        part = DATA / "fcst" / "_parts" / f"{site}__{model}__{m0:%Y%m}.parquet"
        if part.exists():
            frames.append(pd.read_parquet(part))
            continue
        part.parent.mkdir(exist_ok=True)
        j = get("https://previous-runs-api.open-meteo.com/v1/forecast", params)
        f = pd.DataFrame(j["hourly"])
        f.to_parquet(part)
        frames.append(f)
        time.sleep(1)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    df.to_parquet(out)
    nn = df[f"wind_speed_10m_previous_day1"].notna().mean()
    print(f"  fcst {site} {model}: {len(df)} h, D1 disponível {nn:.0%}")


def elevations():
    import json
    out = DATA / "elev.json"
    if out.exists():
        return
    lats = ",".join(str(v[0]) for v in SITES.values())
    lons = ",".join(str(v[1]) for v in SITES.values())
    j = get("https://api.open-meteo.com/v1/elevation", dict(latitude=lats, longitude=lons))
    out.write_text(json.dumps(dict(zip(SITES, j["elevation"]))))


if __name__ == "__main__":
    restore_missing_parquets()
    elevations()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for site, (lat, lon, uf) in SITES.items():
        if what in ("era5", "all"):
            jobs.append((era5, (site, lat, lon)))
        if what in ("fcst", "all"):
            for m in FCST_MODELS:
                jobs.append((fcst, (site, lat, lon, m)))

    def run(job):
        f, a = job
        try:
            f(*a)
        except Exception as e:  # segue com os demais; a checagem final acusa o que faltou
            print("  FALHOU", a, e, flush=True)

    with ThreadPoolExecutor(1) as ex:
        list(ex.map(run, jobs))
    miss = [s for s in SITES if not (DATA / "era5" / f"{s}.parquet").exists()]
    miss += [f"{s}__{m}" for s in SITES for m in FCST_MODELS
             if not (DATA / "fcst" / f"{s}__{m}.parquet").exists()]
    if miss:
        raise SystemExit(f"faltando: {miss}")
    print("download completo")
