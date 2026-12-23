#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "average-minimum-distance>=1.6.1",
#   "numpy>=1.24",
#   "pandas>=2.0",
#   "pyarrow>=12.0",
#   "pymatgen==2025.5.28",
#   "pyyaml==6.0.2",
#   "tqdm==4.67.1",
# ]
# ///
"""Precompute geometry/PDD columns for a dataframe.

The cached geometry columns follow ``crys_former.utils.tokenizer.geometry_tokenizer``:
``pdd`` is aggregated per unique element token with shape ``n_elements x (k + 1)``,
and ``geo_tokens`` contains the aligned composition-vocabulary token ids.

The output path is determined by ``k`` by default:

    folder/train_data.csv -> folder/<k>/train_data.parquet
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import signal
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LATTICE_COLUMNS = ("a", "b", "c", "alpha", "beta", "gamma")
DEFAULT_DROP_COLUMNS = ("cif_path", "cif", "positions_fractional", "geometry")

LOGGER = logging.getLogger("scripts.precompute_geometry")
_GEOMETRY_TOKENIZER = None
_COMP_VOCAB: dict[str, int] | None = None
_K: int | None = None
_ACTIVE_EXECUTOR: ProcessPoolExecutor | None = None
_INTERRUPTED_SIGNUM: int | None = None


class PrecomputeInterrupted(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input .csv, .parquet, or .pkl file.")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="Output file. Defaults to <input_dir>/<k>/<input_stem>.parquet.",
    )
    parser.add_argument("--k", type=int, required=True, help="PDD nearest-neighbor k.")
    parser.add_argument(
        "--vocab",
        type=Path,
        default=ROOT / "config" / "vocab" / "mmct.yaml",
        help="Vocabulary YAML. Defaults to config/vocab/mmct.yaml.",
    )
    parser.add_argument("--model-name", default="mmct", help="Model vocab format.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="CPU workers. Defaults to the current CPU affinity/quota.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=16,
        help="Rows per multiprocessing worker task.",
    )
    parser.add_argument(
        "--input-chunksize",
        type=int,
        default=2000,
        help="Input rows to compute and write per parquet row group.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output if it already exists.",
    )
    parser.add_argument(
        "--keep-geometry-input-columns",
        action="store_true",
        help="Keep redundant geometry-tokenizer input columns in the saved dataframe.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def default_output_path(input_path: Path, k: int) -> Path:
    return input_path.parent / str(k) / f"{input_path.stem}.parquet"


def load_dataframe(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported input format: {path.suffix}")


def iter_dataframe_chunks(
    path: Path, *, input_chunksize: int, limit: int | None
) -> Iterable[pd.DataFrame]:
    input_chunksize = max(1, input_chunksize)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        read_kwargs: dict[str, Any] = {"chunksize": input_chunksize}
        if limit is not None:
            read_kwargs["nrows"] = limit
        yield from pd.read_csv(path, **read_kwargs)
        return

    frame = load_dataframe(path)
    if limit is not None:
        frame = frame.head(limit).copy()
    for start in range(0, len(frame), input_chunksize):
        yield frame.iloc[start : start + input_chunksize].copy()


def load_empty_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, nrows=0)
    return load_dataframe(path).head(0).copy()


def _csv_safe_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ("pdd", "geo_tokens"):
        if column in frame:
            frame[column] = frame[column].apply(json.dumps)
    return frame


class DataFrameChunkWriter:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=path.suffix, delete=False
        ) as temporary:
            self.temporary_path = Path(temporary.name)

        self.suffix = path.suffix.lower()
        self._parquet_writer = None
        self._parquet_schema = None
        self._pickle_chunks: list[pd.DataFrame] = []
        self._row_count = 0
        self._closed = False

    @property
    def row_count(self) -> int:
        return self._row_count

    def write(self, frame: pd.DataFrame, *, allow_empty: bool = False) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed DataFrameChunkWriter")
        if frame.empty and not allow_empty:
            return

        if self.suffix == ".csv":
            safe_frame = _csv_safe_frame(frame)
            safe_frame.to_csv(
                self.temporary_path,
                mode="a",
                header=self._row_count == 0,
                index=False,
            )
        elif self.suffix in {".parquet", ".pq"}:
            self._write_parquet(frame)
        elif self.suffix in {".pkl", ".pickle"}:
            self._pickle_chunks.append(frame.copy())
        else:
            raise ValueError(f"Unsupported output format: {self.path.suffix}")
        self._row_count += len(frame)

    def _write_parquet(self, frame: pd.DataFrame) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self._parquet_writer is None:
            self._parquet_schema = table.schema
            self._parquet_writer = pq.ParquetWriter(
                self.temporary_path,
                self._parquet_schema,
                compression="snappy",
            )
        else:
            table = table.cast(self._parquet_schema, safe=False)
        self._parquet_writer.write_table(table, row_group_size=len(frame))

    def close(self) -> None:
        if self._closed:
            return
        if self._parquet_writer is not None:
            self._parquet_writer.close()
            self._parquet_writer = None
        if self.suffix in {".pkl", ".pickle"}:
            pd.concat(self._pickle_chunks, ignore_index=True).to_pickle(
                self.temporary_path
            )
        os.replace(self.temporary_path, self.path)
        self._closed = True

    def abort(self) -> None:
        if self._parquet_writer is not None:
            self._parquet_writer.close()
            self._parquet_writer = None
        self._closed = True
        if self.temporary_path.exists():
            self.temporary_path.unlink()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    return False


def _literal_if_needed(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in "[({":
        return value
    try:
        return ast.literal_eval(stripped)
    except (SyntaxError, ValueError):
        return value


def _row_value(row: dict[str, Any], column: str, default: Any = None) -> Any:
    if column not in row:
        return default
    value = row[column]
    if _is_missing(value):
        return default
    return _literal_if_needed(value)


def lattice_parameters_from_row(row: dict[str, Any]) -> Any:
    geometry = _row_value(row, "geometry")
    if geometry is not None:
        return geometry
    if all(column in row for column in LATTICE_COLUMNS):
        return [_row_value(row, column) for column in LATTICE_COLUMNS]
    return None


def geometry_payload_from_row(row_number: int, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "row_number": row_number,
        "formulae": _row_value(row, "Formulae", _row_value(row, "formula", "")),
        "cif_path": _row_value(row, "cif_path", ""),
        "cif_string": _row_value(row, "cif", ""),
        "lattice_parameters": lattice_parameters_from_row(row),
        "coords": _row_value(row, "positions_fractional", []),
    }


def load_comp_vocab(vocab_path: Path, model_name: str) -> dict[str, int]:
    from mmct.utils.utils import load_vocab

    with vocab_path.open("r") as stream:
        vocab_cfg = yaml.safe_load(stream)
    vocab = load_vocab(vocab_cfg)
    tokens = vocab["tokens"]
    if isinstance(tokens, dict) and "comp" in tokens:
        return tokens["comp"]
    return tokens


def _init_worker(k: int, comp_vocab: dict[str, int]) -> None:
    global _COMP_VOCAB, _GEOMETRY_TOKENIZER, _K
    from mmct.utils.tokenizer import geometry_tokenizer

    _K = int(k)
    _COMP_VOCAB = comp_vocab
    _GEOMETRY_TOKENIZER = geometry_tokenizer


def _compute_geometry(payload: dict[str, Any]) -> tuple[list[list[float]], list[int]]:
    if _GEOMETRY_TOKENIZER is None or _COMP_VOCAB is None or _K is None:
        raise RuntimeError("Geometry worker was not initialized")
    try:
        pdd, geo_tokens = _GEOMETRY_TOKENIZER(
            k=_K,
            vocab=_COMP_VOCAB,
            cif_path=payload["cif_path"],
            cif_string=payload["cif_string"],
            formulae=payload["formulae"],
            lattice_parameters=payload["lattice_parameters"],
            coords=payload["coords"],
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to compute geometry for row "
            f"{payload.get('row_number')} Formulae={payload.get('formulae')!r}"
        ) from exc
    return normalize_geometry_result(payload, pdd, geo_tokens, k=_K)


def normalize_geometry_result(
    payload: dict[str, Any],
    pdd: Any,
    geo_tokens: Any,
    *,
    k: int,
) -> tuple[list[list[float]], list[int]]:
    """Normalize and validate geometry_tokenizer output before parquet writing."""
    row_context = (
        f"row {payload.get('row_number')} Formulae={payload.get('formulae')!r}"
    )
    pdd_array = np.asarray(pdd, dtype=np.float32)
    token_values = [int(token) for token in list(geo_tokens)]

    if pdd_array.ndim != 2:
        raise ValueError(
            f"Expected geometry tokenizer PDD for {row_context} to be 2D, "
            f"got shape {pdd_array.shape}"
        )
    expected_width = int(k) + 1
    if pdd_array.shape[1] != expected_width:
        raise ValueError(
            f"Expected geometry tokenizer PDD for {row_context} to have "
            f"{expected_width} columns for k={k}, got shape {pdd_array.shape}"
        )
    if pdd_array.shape[0] != len(token_values):
        raise ValueError(
            f"Expected geometry tokenizer PDD/token alignment for {row_context}, "
            f"got {pdd_array.shape[0]} PDD row(s) and {len(token_values)} token(s)"
        )

    return pdd_array.tolist(), token_values


def _payloads(frame: pd.DataFrame, *, start_row: int) -> Iterable[dict[str, Any]]:
    columns = list(frame.columns)
    for row_number, values in enumerate(
        frame.itertuples(index=False, name=None), start=start_row
    ):
        row = dict(zip(columns, values))
        yield geometry_payload_from_row(row_number, row)


def _batches(
    items: Iterable[tuple[int, dict[str, Any]]], batch_size: int
) -> Iterable[list[tuple[int, dict[str, Any]]]]:
    batch: list[tuple[int, dict[str, Any]]] = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _compute_geometry_batch(
    batch: Sequence[tuple[int, dict[str, Any]]],
) -> tuple[list[int], list[tuple[list[list[float]], list[int]]]]:
    indices: list[int] = []
    results: list[tuple[list[list[float]], list[int]]] = []
    for index, payload in batch:
        indices.append(index)
        results.append(_compute_geometry(payload))
    return indices, results


def available_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 1


def resolve_workers(workers: int | None, n_rows: int) -> int:
    if n_rows == 0:
        return 1
    if workers is None or workers <= 0:
        workers = available_cpu_count()
    return max(1, min(workers, n_rows))


def terminate_executor(executor: ProcessPoolExecutor) -> None:
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.join(timeout=5)
    for process in processes:
        if process.is_alive():
            process.kill()
    for process in processes:
        process.join(timeout=1)


def _handle_signal(signum: int, _frame: Any) -> None:
    global _INTERRUPTED_SIGNUM
    _INTERRUPTED_SIGNUM = signum
    LOGGER.warning("Received signal %s; terminating active workers", signum)
    if _ACTIVE_EXECUTOR is not None:
        terminate_executor(_ACTIVE_EXECUTOR)
    raise PrecomputeInterrupted(f"Received signal {signum}")


def install_signal_handlers() -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)


def compute_geometry_columns(
    frame: pd.DataFrame,
    *,
    k: int,
    comp_vocab: dict[str, int],
    workers: int,
    chunksize: int,
    start_row: int,
    chunk_index: int,
) -> tuple[list[list[list[float]]], list[list[int]]]:
    if frame.empty:
        return [], []

    chunksize = max(1, chunksize)
    pdd_values: list[list[list[float]] | None] = [None] * len(frame)
    geo_token_values: list[list[int] | None] = [None] * len(frame)
    payload_iter = enumerate(_payloads(frame, start_row=start_row))
    executor: ProcessPoolExecutor | None = None
    success = False

    if workers == 1:
        _init_worker(k, comp_vocab)
        iterator = enumerate(
            map(_compute_geometry, (payload for _, payload in payload_iter))
        )
        for row_index, (pdd, geo_tokens) in tqdm(
            iterator,
            total=len(frame),
            desc=f"Chunk {chunk_index} PDD k={k}",
            unit="row",
            dynamic_ncols=True,
        ):
            pdd_values[row_index] = pdd
            geo_token_values[row_index] = geo_tokens
        success = True
    else:
        global _ACTIVE_EXECUTOR
        executor = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(k, comp_vocab),
        )
        _ACTIVE_EXECUTOR = executor
        batches = list(_batches(payload_iter, chunksize))
        futures = [executor.submit(_compute_geometry_batch, batch) for batch in batches]
        try:
            with tqdm(
                total=len(frame),
                desc=f"Chunk {chunk_index} PDD k={k}",
                unit="row",
                dynamic_ncols=True,
            ) as progress:
                for future in as_completed(futures):
                    indices, results = future.result()
                    for row_index, (pdd, geo_tokens) in zip(indices, results):
                        pdd_values[row_index] = pdd
                        geo_token_values[row_index] = geo_tokens
                    progress.update(len(indices))
            success = True
        finally:
            _ACTIVE_EXECUTOR = None
            if executor is not None:
                if success:
                    executor.shutdown(wait=True, cancel_futures=True)
                else:
                    terminate_executor(executor)

    if not success:
        raise RuntimeError("Geometry computation did not complete")
    if any(value is None for value in pdd_values) or any(
        value is None for value in geo_token_values
    ):
        raise RuntimeError("Geometry computation completed with missing rows")
    return (
        [value for value in pdd_values if value is not None],
        [value for value in geo_token_values if value is not None],
    )


def drop_redundant_geometry_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    drop_columns = [
        column for column in DEFAULT_DROP_COLUMNS if column in frame.columns
    ]
    if not drop_columns:
        return frame
    LOGGER.info("Dropping redundant geometry input columns: %s", drop_columns)
    return frame.drop(columns=drop_columns)


def add_geometry_columns(
    frame: pd.DataFrame,
    *,
    k: int,
    comp_vocab: dict[str, int],
    workers: int,
    chunksize: int,
    start_row: int,
    chunk_index: int,
) -> pd.DataFrame:
    pdd_values, geo_token_values = compute_geometry_columns(
        frame,
        k=k,
        comp_vocab=comp_vocab,
        workers=workers,
        chunksize=chunksize,
        start_row=start_row,
        chunk_index=chunk_index,
    )
    frame = frame.copy()
    frame["pdd"] = pdd_values
    frame["geo_tokens"] = geo_token_values
    return frame


def process_dataframe(
    *,
    input_path: Path,
    output_path: Path,
    k: int,
    comp_vocab: dict[str, int],
    workers: int,
    chunksize: int,
    input_chunksize: int,
    limit: int | None,
    keep_geometry_input_columns: bool,
) -> tuple[int, int]:
    writer = DataFrameChunkWriter(output_path)
    rows_processed = 0
    chunks_processed = 0

    try:
        for chunk_index, chunk in enumerate(
            iter_dataframe_chunks(
                input_path, input_chunksize=input_chunksize, limit=limit
            ),
            start=1,
        ):
            if chunk.empty:
                continue

            chunk_workers = resolve_workers(workers, len(chunk))
            start_row = rows_processed + 1
            stop_row = rows_processed + len(chunk)
            LOGGER.info(
                "Processing chunk %s rows=%s input_rows=%s-%s workers=%s",
                chunk_index,
                len(chunk),
                start_row,
                stop_row,
                chunk_workers,
            )
            chunk = add_geometry_columns(
                chunk,
                k=k,
                comp_vocab=comp_vocab,
                workers=chunk_workers,
                chunksize=chunksize,
                start_row=start_row,
                chunk_index=chunk_index,
            )
            if not keep_geometry_input_columns:
                chunk = drop_redundant_geometry_inputs(chunk)

            writer.write(chunk)
            rows_processed += len(chunk)
            chunks_processed += 1
            LOGGER.info(
                "Wrote chunk %s rows=%s total_rows=%s to temporary output",
                chunk_index,
                len(chunk),
                rows_processed,
            )

        if rows_processed == 0:
            empty_frame = load_empty_dataframe(input_path)
            empty_frame = empty_frame.copy()
            empty_frame["pdd"] = []
            empty_frame["geo_tokens"] = []
            if not keep_geometry_input_columns:
                empty_frame = drop_redundant_geometry_inputs(empty_frame)
            writer.write(empty_frame, allow_empty=True)

        writer.close()
    except (KeyboardInterrupt, PrecomputeInterrupted):
        LOGGER.warning(
            "Interrupted after %s completed chunk(s), %s row(s); removing temporary output",
            chunks_processed,
            rows_processed,
        )
        writer.abort()
        raise
    except BaseException:
        LOGGER.exception(
            "Failed after %s completed chunk(s), %s row(s); removing temporary output",
            chunks_processed,
            rows_processed,
        )
        writer.abort()
        raise

    return rows_processed, chunks_processed


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    install_signal_handlers()

    try:
        input_path = args.input.expanduser().resolve()
        output_path = (
            args.output.expanduser().resolve()
            if args.output is not None
            else default_output_path(input_path, args.k)
        )
        if output_path.exists() and not args.overwrite:
            LOGGER.info("Output already exists; skipping: %s", output_path)
            return

        workers = resolve_workers(args.workers, max(1, args.input_chunksize))
        comp_vocab = load_comp_vocab(args.vocab, args.model_name)
        LOGGER.info(
            "Streaming geometry from %s to %s with k=%s workers=%s chunksize=%s "
            "input_chunksize=%s limit=%s",
            input_path,
            output_path,
            args.k,
            workers,
            args.chunksize,
            args.input_chunksize,
            args.limit,
        )

        rows_processed, chunks_processed = process_dataframe(
            input_path=input_path,
            output_path=output_path,
            k=args.k,
            comp_vocab=comp_vocab,
            workers=workers,
            chunksize=args.chunksize,
            input_chunksize=args.input_chunksize,
            limit=args.limit,
            keep_geometry_input_columns=args.keep_geometry_input_columns,
        )

        LOGGER.info(
            "Saved %s rows across %s chunk(s) to %s",
            rows_processed,
            chunks_processed,
            output_path,
        )
    except PrecomputeInterrupted:
        raise SystemExit(128 + (_INTERRUPTED_SIGNUM or signal.SIGTERM))
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
