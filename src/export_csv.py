"""Export local Parquet datasets as compressed, GitHub-friendly CSV chunks."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import pyarrow.csv as pacsv
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = DATA / "csv"
ROWS_PER_CHUNK = 100_000
SCHEMA_PATH = OUTPUT / "schema.json"


def write_schema_manifest(sources: list[Path]) -> None:
    files = {}
    for source in sources:
        rel = source.relative_to(DATA)
        schema = pq.read_schema(source)
        files[rel.as_posix()] = [
            {"name": field.name, "type": str(field.type), "nullable": field.nullable}
            for field in schema
        ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    SCHEMA_PATH.write_text(json.dumps({"version": 1, "files": files}, separators=(",", ":")))


def main() -> None:
    sources = sorted(p for p in DATA.rglob("*.parquet") if OUTPUT not in p.parents)
    write_schema_manifest(sources)
    total = len(sources)
    for index, source in enumerate(sources, start=1):
        parquet = pq.ParquetFile(source)
        chunk_count = sum(
            math.ceil(parquet.metadata.row_group(i).num_rows / ROWS_PER_CHUNK)
            for i in range(parquet.metadata.num_row_groups)
        )
        rel = source.relative_to(DATA)
        target_dir = OUTPUT / rel.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        stem = source.stem
        chunk_index = 0

        for row_group_index in range(parquet.metadata.num_row_groups):
            table = parquet.read_row_group(row_group_index)
            for offset in range(0, table.num_rows, ROWS_PER_CHUNK):
                chunk_index += 1
                part = f".part-{chunk_index:03d}" if chunk_count > 1 else ""
                target = target_dir / f"{stem}{part}.csv.gz"
                with gzip.open(target, "wb", compresslevel=6) as output:
                    pacsv.write_csv(table.slice(offset, ROWS_PER_CHUNK), output)

        if index % 50 == 0 or index == total:
            print(f"Exportados {index}/{total}: {rel}", flush=True)


if __name__ == "__main__":
    main()
