"""Rebuild local Parquet caches from GitHub CSVs and the pairs Release snapshot."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CSV_ROOT = DATA / "csv"
MANIFEST = CSV_ROOT / "schema.json"
RELEASE_MANIFEST = Path(__file__).with_name("data_release.json")
REPOSITORY = "fcoliveira-utfpr/aplicacao_defensivos"
BRANCH = "main"
CHUNK_RE = re.compile(r"\.part-(\d+)$")


def _arrow_type(spec: str) -> pa.DataType | None:
    scalars = {
        "double": pa.float64,
        "float": pa.float32,
        "int8": pa.int8,
        "int16": pa.int16,
        "int32": pa.int32,
        "int64": pa.int64,
        "string": pa.string,
        "large_string": pa.large_string,
        "bool": pa.bool_,
    }
    if spec in scalars:
        return scalars[spec]()
    if spec == "null":
        return None
    match = re.fullmatch(r"timestamp\[(s|ms|us|ns)(?:, tz=(.+))?\]", spec)
    if match:
        return pa.timestamp(match.group(1), tz=match.group(2))
    raise ValueError(f"tipo Arrow não suportado no manifesto: {spec}")


def _download_snapshot() -> None:
    api = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{BRANCH}?recursive=1"
    response = requests.get(api, headers={"User-Agent": "aplicacao-defensivos-csv-loader"}, timeout=60)
    response.raise_for_status()
    tree = response.json()
    if tree.get("truncated"):
        raise RuntimeError("árvore do repositório truncada; não foi possível listar os CSVs")

    entries = [
        entry for entry in tree.get("tree", [])
        if entry.get("type") == "blob"
        and entry.get("path", "").startswith("data/csv/")
        and not entry.get("path", "").startswith("data/csv/pairs/")
        and (entry["path"].endswith(".csv.gz") or entry["path"].endswith("schema.json"))
    ]
    for index, entry in enumerate(entries, start=1):
        repo_path = entry["path"]
        target = ROOT / repo_path
        if target.exists() and target.stat().st_size == entry["size"]:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{BRANCH}/{quote(repo_path, safe='/')}"
        temp = target.with_name(target.name + ".part-download")
        for attempt in range(5):
            try:
                with requests.get(url, stream=True, timeout=(30, 180)) as download:
                    download.raise_for_status()
                    with temp.open("wb") as output:
                        for block in download.iter_content(chunk_size=1024 * 1024):
                            if block:
                                output.write(block)
                if temp.stat().st_size != entry["size"]:
                    raise IOError(f"tamanho inesperado para {repo_path}")
                temp.replace(target)
                break
            except (requests.RequestException, OSError):
                temp.unlink(missing_ok=True)
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if index % 50 == 0 or index == len(entries):
            print(f"CSV do GitHub: {index}/{len(entries)}", flush=True)
    _download_pairs_release()


def _download_pairs_release() -> None:
    """Restore the large CSV snapshot from its Release asset, verifying it before extraction."""
    release = json.loads(RELEASE_MANIFEST.read_text())
    pairs = CSV_ROOT / "pairs"
    if pairs.is_dir() and sum(1 for _ in pairs.rglob("*.csv.gz")) >= release["files"]:
        return

    url = (f"https://github.com/{release['repo']}/releases/download/"
           f"{release['tag']}/{release['asset']}")
    with tempfile.TemporaryDirectory() as tmpdir:
        archive = Path(tmpdir) / release["asset"]
        digest = hashlib.sha256()
        response = requests.get(url, stream=True, timeout=(30, 300))
        response.raise_for_status()
        with response, archive.open("wb") as output:
            for block in response.iter_content(chunk_size=1024 * 1024):
                if block:
                    output.write(block)
                    digest.update(block)
        if digest.hexdigest() != release["sha256"]:
            raise IOError("SHA-256 incorreto no asset de CSVs pairs da Release")

        with tarfile.open(archive) as bundle:
            bundle.extractall(tmpdir, filter="data")
        extracted = Path(tmpdir) / "pairs"
        count = sum(1 for _ in extracted.rglob("*.csv.gz"))
        if count != release["files"]:
            raise IOError(f"quantidade inesperada de CSVs pairs: {count} (esperado {release['files']})")
        if pairs.exists():
            shutil.rmtree(pairs)
        pairs.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(extracted), pairs)
        print(f"CSV pairs da Release: {count} arquivos", flush=True)


def _groups() -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for csv_path in CSV_ROOT.rglob("*.csv.gz"):
        rel = csv_path.relative_to(CSV_ROOT)
        stem = rel.name[:-len(".csv.gz")]
        stem = CHUNK_RE.sub("", stem)
        parquet_rel = (rel.parent / f"{stem}.parquet").as_posix()
        groups.setdefault(parquet_rel, []).append(csv_path)
    for paths in groups.values():
        paths.sort(key=lambda p: p.name)
    return groups


def _schema(fields: list[dict]) -> pa.Schema:
    return pa.schema([
        pa.field(field["name"], _arrow_type(field["type"]), nullable=field["nullable"])
        for field in fields
    ])


def restore_missing_parquets(force: bool = False) -> None:
    if not MANIFEST.exists():
        _download_snapshot()
    else:
        _download_pairs_release()
    manifest = json.loads(MANIFEST.read_text())
    groups = _groups()
    restored = 0
    missing_csv = []

    for relative, field_specs in manifest["files"].items():
        target = DATA / relative
        if target.exists() and not force:
            continue
        chunks = groups.get(relative, [])
        if not chunks:
            missing_csv.append(relative)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".importing")
        schema = _schema(field_specs)
        column_types = {
            field.name: field.type for field in schema
            if not pa.types.is_null(field.type)
        }
        timestamp_parsers = ["%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"]
        writer = None
        try:
            writer = pq.ParquetWriter(temp, schema, compression="snappy")
            for chunk in chunks:
                with gzip.open(chunk, "rb") as source:
                    table = pacsv.read_csv(
                        source,
                        convert_options=pacsv.ConvertOptions(
                            column_types=column_types,
                            timestamp_parsers=timestamp_parsers,
                        ),
                    )
                if table.schema != schema:
                    table = table.cast(schema, safe=False)
                writer.write_table(table)
            writer.close()
            writer = None
            temp.replace(target)
            restored += 1
        except Exception:
            if writer is not None:
                writer.close()
            temp.unlink(missing_ok=True)
            raise

    print(f"Parquet restaurados dos CSVs: {restored}", flush=True)
    if missing_csv:
        print(f"CSV ausente para {len(missing_csv)} conjuntos; exemplo: {missing_csv[0]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="buscar CSVs ausentes do GitHub e da Release")
    parser.add_argument("--force", action="store_true", help="recriar todos os Parquets locais")
    args = parser.parse_args()
    if args.download:
        _download_snapshot()
    restore_missing_parquets(force=args.force)


if __name__ == "__main__":
    main()
