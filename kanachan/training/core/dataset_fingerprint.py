"""Content-based SHA-256 dataset and preprocessing recipe fingerprints (§3)."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import inspect
import json
from pathlib import Path, PureWindowsPath
from typing import Any

import torch.distributed as dist

from kanachan.nn.structured_dual_decoder import structured_v2_schema
from kanachan.structured_v2 import (
    DEFAULT_REWARD_WEIGHTS,
    KANACHAN_ACTION_MANIFEST_SHA256,
    STRUCTURED_V2_SCHEMA_ID,
    validate_reward_weights,
)

SOURCE_V3_BC_FORMAT_VERSION = "source_v3_bc_v1"
SOURCE_V3_RL_FORMAT_VERSION = "source_v3_rl_v1"


def sha256_file_bytes(path: Path, *, chunk_size: int = 1024 * 1024) -> tuple[int, str]:
    """Stream-hash exact on-disk bytes (compressed bytes for .gz) without full file load."""
    c_size = int(chunk_size)
    if c_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    p = Path(path)
    hasher = hashlib.sha256()
    buf = bytearray(c_size)
    mv = memoryview(buf)
    total_bytes = 0
    with p.open("rb") as fp:
        while True:
            n = fp.readinto(mv)
            if not n:
                break
            hasher.update(mv[:n])
            total_bytes += n
    return total_bytes, hasher.hexdigest()


def _hash_state_obj(
    h: Any,
    obj: Any,
    active: set[int] | None = None,
    depth: int = 0,
) -> None:
    """Deterministically hash Python/NumPy/Torch objects without memory-address reprs."""
    import enum
    import functools
    import math
    import os
    import re
    import struct
    import types
    import numpy as np
    import torch

    if active is None:
        active = set()
    if depth > 64:
        h.update(b"<MAX_DEPTH>;")
        return

    if obj is None:
        h.update(b"N;")
        return
    if isinstance(obj, bool):
        h.update(b"B1;" if obj else b"B0;")
        return
    if isinstance(obj, enum.Enum):
        cls = type(obj)
        h.update(f"ENUM:{cls.__module__}.{cls.__qualname__}:{obj.name}:".encode("utf-8"))
        _hash_state_obj(h, obj.value, active, depth + 1)
        return
    if isinstance(obj, int):
        h.update(f"I:{obj};".encode("utf-8"))
        return
    if isinstance(obj, float):
        if math.isnan(obj):
            h.update(b"F:NAN;")
        else:
            h.update(b"F:" + struct.pack("!d", float(obj)))
        return
    if isinstance(obj, complex):
        h.update(b"C:")
        _hash_state_obj(h, obj.real, active, depth + 1)
        _hash_state_obj(h, obj.imag, active, depth + 1)
        return
    if isinstance(obj, str):
        encoded = obj.encode("utf-8")
        h.update(b"S:" + len(encoded).to_bytes(8, "little") + encoded)
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        h.update(b"Y:" + len(raw).to_bytes(8, "little") + raw)
        return
    if isinstance(obj, os.PathLike):
        h.update(b"PATH:")
        _hash_state_obj(h, os.fspath(obj), active, depth + 1)
        return
    if isinstance(obj, np.generic):
        h.update(f"NPY_SCALAR:{type(obj).__name__}:".encode("utf-8"))
        _hash_state_obj(h, obj.item(), active, depth + 1)
        return
    if isinstance(obj, (torch.dtype, torch.device)):
        h.update(f"TORCH_META:{obj};".encode("utf-8"))
        return
    if isinstance(obj, slice):
        h.update(b"SLICE:")
        _hash_state_obj(h, (obj.start, obj.stop, obj.step), active, depth + 1)
        return
    if isinstance(obj, range):
        h.update(b"RANGE:")
        _hash_state_obj(h, (obj.start, obj.stop, obj.step), active, depth + 1)
        return

    obj_id = id(obj)
    if obj_id in active:
        h.update(b"<CYCLE>;")
        return
    active.add(obj_id)
    try:
        if isinstance(obj, np.ndarray):
            h.update(
                f"NDARRAY:{obj.dtype.str}:{tuple(int(x) for x in obj.shape)}:".encode(
                    "utf-8"
                )
            )
            if obj.dtype == object:
                for el in obj.flat:
                    _hash_state_obj(h, el, active, depth + 1)
            else:
                h.update(np.ascontiguousarray(obj).tobytes(order="C"))
            return

        if isinstance(obj, torch.Tensor):
            h.update(
                f"TENSOR:{obj.dtype}:{tuple(int(x) for x in obj.shape)}:".encode("utf-8")
            )
            t = obj.detach()
            if t.device.type == "meta":
                h.update(b"<META>;")
                return
            if t.is_sparse:
                tc = t.cpu().coalesce()
                h.update(b"SPARSE:")
                _hash_state_obj(h, tc.indices(), active, depth + 1)
                _hash_state_obj(h, tc.values(), active, depth + 1)
                return
            if t.layout in (torch.sparse_csr, torch.sparse_bsr):
                tc = t.cpu()
                h.update(f"{t.layout}:".encode("utf-8"))
                _hash_state_obj(h, tc.crow_indices(), active, depth + 1)
                _hash_state_obj(h, tc.col_indices(), active, depth + 1)
                _hash_state_obj(h, tc.values(), active, depth + 1)
                return
            if t.layout in (torch.sparse_csc, torch.sparse_bsc):
                tc = t.cpu()
                h.update(f"{t.layout}:".encode("utf-8"))
                _hash_state_obj(h, tc.ccol_indices(), active, depth + 1)
                _hash_state_obj(h, tc.row_indices(), active, depth + 1)
                _hash_state_obj(h, tc.values(), active, depth + 1)
                return
            if t.layout != torch.strided:
                t = t.to_dense()
            tc = t.cpu().contiguous()
            if tc.dtype == torch.bfloat16:
                raw_t = tc.view(torch.uint16).numpy().tobytes(order="C")
            elif tc.dtype == torch.bool:
                raw_t = tc.to(torch.uint8).numpy().tobytes(order="C")
            else:
                raw_t = tc.numpy().tobytes(order="C")
            h.update(raw_t)
            return

        if isinstance(obj, (tuple, list)):
            tag = b"TUPLE:" if isinstance(obj, tuple) else b"LIST:"
            h.update(tag + len(obj).to_bytes(8, "little"))
            for item in obj:
                _hash_state_obj(h, item, active, depth + 1)
            return

        if isinstance(obj, (set, frozenset)):
            tag = b"SET:" if isinstance(obj, set) else b"FSET:"
            digests: list[bytes] = []
            for item in obj:
                sub = hashlib.sha256()
                _hash_state_obj(sub, item, active, depth + 1)
                digests.append(sub.digest())
            digests.sort()
            h.update(tag + len(digests).to_bytes(8, "little"))
            for d in digests:
                h.update(d)
            return

        if isinstance(obj, dict):
            # OrderedDict preserves order; regular dicts sort by canonical digests.
            from collections import OrderedDict

            if isinstance(obj, OrderedDict):
                h.update(b"ODICT:" + len(obj).to_bytes(8, "little"))
                for k, v in obj.items():
                    _hash_state_obj(h, k, active, depth + 1)
                    _hash_state_obj(h, v, active, depth + 1)
            else:
                entries: list[tuple[bytes, bytes]] = []
                for k, v in obj.items():
                    hk = hashlib.sha256()
                    _hash_state_obj(hk, k, active, depth + 1)
                    hv = hashlib.sha256()
                    _hash_state_obj(hv, v, active, depth + 1)
                    entries.append((hk.digest(), hv.digest()))
                entries.sort()
                h.update(b"DICT:" + len(entries).to_bytes(8, "little"))
                for kd, vd in entries:
                    h.update(kd)
                    h.update(vd)
            return

        if isinstance(obj, functools.partial):
            h.update(b"PARTIAL:")
            _hash_state_obj(h, obj.func, active, depth + 1)
            _hash_state_obj(h, obj.args, active, depth + 1)
            _hash_state_obj(h, obj.keywords, active, depth + 1)
            return

        if inspect.ismethod(obj):
            h.update(b"METHOD:")
            _hash_state_obj(h, obj.__func__, active, depth + 1)
            _hash_state_obj(h, obj.__self__, active, depth + 1)
            return

        if inspect.isfunction(obj):
            h.update(f"FUNC:{obj.__module__}.{obj.__qualname__}:".encode("utf-8"))
            try:
                src = inspect.getsource(obj)
                h.update(b"SRC:" + len(src).to_bytes(8, "little") + src.encode("utf-8"))
            except (OSError, TypeError):
                pass
            code = getattr(obj, "__code__", None)
            if code is not None:
                h.update(b"CODE:" + code.co_code)
                _hash_state_obj(h, code.co_consts, active, depth + 1)
                _hash_state_obj(h, code.co_names, active, depth + 1)
                _hash_state_obj(h, code.co_varnames, active, depth + 1)
                _hash_state_obj(h, code.co_freevars, active, depth + 1)
                _hash_state_obj(h, code.co_cellvars, active, depth + 1)
                _hash_state_obj(
                    h,
                    (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount),
                    active,
                    depth + 1,
                )
            _hash_state_obj(h, getattr(obj, "__defaults__", None), active, depth + 1)
            _hash_state_obj(h, getattr(obj, "__kwdefaults__", None), active, depth + 1)
            closure = getattr(obj, "__closure__", None)
            if closure:
                cell_vals: list[Any] = []
                for cell in closure:
                    try:
                        cell_vals.append(cell.cell_contents)
                    except ValueError:
                        cell_vals.append("<EMPTY_CELL>")
                _hash_state_obj(h, tuple(cell_vals), active, depth + 1)
            return

        if isinstance(obj, types.CodeType):
            h.update(b"CODETYPE:" + obj.co_code)
            _hash_state_obj(h, obj.co_consts, active, depth + 1)
            _hash_state_obj(h, obj.co_names, active, depth + 1)
            _hash_state_obj(h, obj.co_varnames, active, depth + 1)
            _hash_state_obj(h, obj.co_freevars, active, depth + 1)
            _hash_state_obj(h, obj.co_cellvars, active, depth + 1)
            _hash_state_obj(
                h,
                (obj.co_argcount, obj.co_posonlyargcount, obj.co_kwonlyargcount),
                active,
                depth + 1,
            )
            return

        if isinstance(obj, (staticmethod, classmethod)):
            tag = b"STATICMETHOD:" if isinstance(obj, staticmethod) else b"CLASSMETHOD:"
            h.update(tag)
            _hash_state_obj(h, obj.__func__, active, depth + 1)
            return

        if isinstance(obj, property):
            h.update(b"PROPERTY:")
            _hash_state_obj(h, obj.fget, active, depth + 1)
            _hash_state_obj(h, obj.fset, active, depth + 1)
            _hash_state_obj(h, obj.fdel, active, depth + 1)
            return

        if inspect.isbuiltin(obj):
            h.update(f"BUILTIN:{obj.__module__}.{obj.__qualname__}:".encode("utf-8"))
            if getattr(obj, "__self__", None) is not None and not isinstance(
                obj.__self__, types.ModuleType
            ):
                _hash_state_obj(h, obj.__self__, active, depth + 1)
            return

        if isinstance(obj, types.ModuleType):
            h.update(f"MODULE:{getattr(obj, '__name__', '')};".encode("utf-8"))
            return

        if isinstance(obj, type):
            h.update(f"TYPE:{obj.__module__}.{obj.__qualname__}:".encode("utf-8"))
            try:
                src = inspect.getsource(obj)
                h.update(b"TSRC:" + len(src).to_bytes(8, "little") + src.encode("utf-8"))
            except (OSError, TypeError):
                cls_items = [
                    (k, v)
                    for k, v in sorted(obj.__dict__.items())
                    if k not in ("__dict__", "__weakref__", "__doc__")
                ]
                _hash_state_obj(h, cls_items, active, depth + 1)
            return

        cls = type(obj)
        h.update(f"OBJ:{cls.__module__}.{cls.__qualname__}:".encode("utf-8"))
        for mro_cls in cls.__mro__:
            if mro_cls is object:
                continue
            h.update(
                f"MRO:{mro_cls.__module__}.{mro_cls.__qualname__}:".encode("utf-8")
            )
            try:
                src = inspect.getsource(mro_cls)
                h.update(b"CSRC:" + len(src).to_bytes(8, "little") + src.encode("utf-8"))
            except (OSError, TypeError):
                cls_members = [
                    (k, v)
                    for k, v in sorted(mro_cls.__dict__.items())
                    if k not in ("__dict__", "__weakref__", "__doc__", "__slots__")
                ]
                _hash_state_obj(h, cls_members, active, depth + 1)

        has_state = False
        try:
            obj_dict = vars(obj)
            has_state = True
        except TypeError:
            obj_dict = None
        if obj_dict is not None:
            _hash_state_obj(h, dict(obj_dict), active, depth + 1)

        slot_names: list[str] = []
        for mro_cls in cls.__mro__:
            slots = mro_cls.__dict__.get("__slots__")
            if not slots:
                continue
            slot_iter = (slots,) if isinstance(slots, str) else slots
            for s in slot_iter:
                s_str = str(s)
                if s_str in ("__dict__", "__weakref__"):
                    continue
                if s_str.startswith("__") and not s_str.endswith("__"):
                    prefix = mro_cls.__name__.lstrip("_")
                    if prefix:
                        s_str = f"_{prefix}{s_str}"
                slot_names.append(s_str)
        if slot_names:
            has_state = True
            slot_pairs: list[tuple[str, Any]] = []
            for s_name in sorted(set(slot_names)):
                try:
                    slot_pairs.append((s_name, object.__getattribute__(obj, s_name)))
                except AttributeError:
                    continue
            _hash_state_obj(h, tuple(slot_pairs), active, depth + 1)

        if not has_state:
            cleaned = re.sub(r" at 0x[0-9a-fA-F]+(?=[>,;\s)])", "", repr(obj))
            h.update(b"OPAQUE:" + cleaned.encode("utf-8", errors="replace"))
    finally:
        active.discard(obj_id)


def compute_reward_plugin_sha256(
    reward_fn: Any | None = None,
    reward_plugin_path: Path | None = None,
) -> str | None:
    """Compute content SHA-256 of a custom reward plugin file or Python callable."""
    if reward_plugin_path is not None and reward_fn is None:
        _, digest = sha256_file_bytes(Path(reward_plugin_path))
        return digest
    if reward_fn is None and reward_plugin_path is None:
        return None
    h = hashlib.sha256()
    if reward_plugin_path is not None:
        _, file_digest = sha256_file_bytes(Path(reward_plugin_path))
        h.update(b"FILE_SHA256:" + file_digest.encode("ascii"))
    if reward_fn is not None:
        _hash_state_obj(h, reward_fn)
    return h.hexdigest()


def _file_dataset_kind(path: Path) -> str | None:
    name = path.name.lower()
    if name in ("bc.tsv", "bc.tsv.gz") or name.endswith(".bc.tsv") or name.endswith(".bc.tsv.gz"):
        return "bc"
    if name in ("rl.tsv", "rl.tsv.gz") or name.endswith(".rl.tsv") or name.endswith(".rl.tsv.gz"):
        return "rl"
    if name in ("eor.tsv", "eor.tsv.gz") or name.endswith(".eor.tsv") or name.endswith(".eor.tsv.gz"):
        return "eor"
    return None


def _file_dataset_split(path: Path) -> str | None:
    name = path.name.lower()
    for split in ("train", "validation", "val", "test"):
        if (
            name.startswith(f"{split}.")
            or name.startswith(f"{split}_")
            or name.startswith(f"{split}-")
        ):
            return "validation" if split == "val" else split
    return None


def ddp_sync_local_call(
    fn: Any,
    *,
    is_ddp: bool,
    phase: str,
) -> Any:
    """Run ``fn()`` on every rank and synchronize exceptions across DDP ranks before continuing."""
    use_ddp = bool(is_ddp and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
    if not use_ddp:
        return fn()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_exc: BaseException | None = None
    result: Any = None
    try:
        result = fn()
    except BaseException as exc:  # noqa: BLE001
        local_exc = exc
    payload = {
        "rank": rank,
        "err": (f"{type(local_exc).__name__}: {local_exc}" if local_exc is not None else None),
    }
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, payload)
    errs = [
        f"rank {g['rank']}: {g['err']}"
        for g in gathered
        if isinstance(g, dict) and g.get("err")
    ]
    if errs:
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(f"DDP phase '{phase}' failed on peer rank(s): " + "; ".join(errs))
    return result


def resolve_dataset_source_with_manifest(
    source: Path | str | Sequence[Path | str],
    *,
    kind: str,
    split: str = "train",
) -> tuple[list[Path], list[dict[str, Any]] | None]:
    """Resolve BC/RL source file(s), honoring `dataset.json` (fail-closed) and returning manifest metadata."""
    kind_norm = str(kind).lower()
    if kind_norm not in ("bc", "rl"):
        raise ValueError(f"Unsupported dataset kind {kind!r}; expected 'bc' or 'rl'.")
    label = kind_norm.upper()

    def _validate_explicit_kind(fpath: Path) -> None:
        detected = _file_dataset_kind(fpath)
        if detected is not None and detected != kind_norm:
            raise ValueError(
                f"Expected {label} dataset file, but got {fpath.name!r} "
                f"(detected dataset kind={detected!r})."
            )

    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.is_file():
            _validate_explicit_kind(p)
            return [p], None
        if p.is_dir():
            manifest = p / "dataset.json"
            if manifest.is_file():
                try:
                    data = json.loads(manifest.read_text(encoding="utf-8"))
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"Failed to parse dataset manifest {manifest}: {exc}") from exc
                files_map = data.get("files") if isinstance(data, dict) else None
                split_map = files_map.get(split) if isinstance(files_map, dict) else None
                entry = split_map.get(kind_norm) if isinstance(split_map, dict) else None
                if not isinstance(entry, dict) or not entry.get("path"):
                    raise ValueError(
                        f"Manifest {manifest} is missing required entry files.{split}.{kind_norm}.path."
                    )
                raw_str = str(entry["path"])
                is_win_path = "\\" in raw_str or (len(raw_str) >= 2 and raw_str[1] == ":")
                win_p = PureWindowsPath(raw_str) if is_win_path else None
                raw_name = win_p.name if win_p is not None else Path(raw_str).name
                raw_path = Path(raw_str)
                cand: Path | None = None
                # Always prefer files inside the target dataset directory before falling back to stored absolute path.
                local_by_name = p / raw_name
                if win_p is not None:
                    if not win_p.is_absolute():
                        rel_win_in_dir = p.joinpath(*win_p.parts)
                        if rel_win_in_dir.is_file():
                            cand = rel_win_in_dir
                    if cand is None and local_by_name.is_file():
                        cand = local_by_name
                    elif cand is None and raw_path.is_file():
                        cand = raw_path
                elif not raw_path.is_absolute():
                    rel_in_dir = p / raw_path
                    if rel_in_dir.is_file():
                        cand = rel_in_dir
                    elif local_by_name.is_file():
                        cand = local_by_name
                else:
                    if local_by_name.is_file():
                        cand = local_by_name
                    elif raw_path.is_file():
                        cand = raw_path
                if cand is None or not cand.is_file():
                    raise FileNotFoundError(
                        f"Manifest {manifest} references missing {label} file {entry['path']!r} (checked in {p})."
                    )
                _validate_explicit_kind(cand)
                meta: dict[str, Any] = {}
                if "bytes" in entry and entry["bytes"] is not None:
                    meta["bytes"] = int(entry["bytes"])
                if "sha256" in entry and entry["sha256"] is not None:
                    meta["sha256"] = str(entry["sha256"])
                return [cand], [meta]
            files = sorted(
                item
                for item in p.iterdir()
                if item.is_file()
                and (item.name.endswith(".tsv") or item.name.endswith(".tsv.gz"))
            )
            if not files:
                raise FileNotFoundError(
                    f"No .tsv/.tsv.gz files found in {label} source directory {p}."
                )
            for f in files:
                _validate_explicit_kind(f)
            splits = {
                s for f in files if (s := _file_dataset_split(f)) is not None
            }
            if len(splits) > 1:
                raise ValueError(
                    f"{label} source directory {p} mixes multiple dataset splits "
                    f"({sorted(splits)}). Pass an explicit split file or a directory "
                    f"containing dataset.json."
                )
            req_split = "validation" if str(split).lower() == "val" else str(split).lower()
            if len(splits) == 1 and next(iter(splits)) != req_split:
                raise ValueError(
                    f"{label} source directory {p} contains split {next(iter(splits))!r}, "
                    f"which does not match requested split {req_split!r}."
                )
            return files, None
        raise FileNotFoundError(f"{label} source path does not exist: {p}")

    files = [Path(item) for item in source]
    if not files:
        raise ValueError(f"Empty {label} source file sequence.")
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f"{label} source file does not exist: {f}")
        _validate_explicit_kind(f)
    return files, None


def resolve_dataset_source_files(
    source: Path | str | Sequence[Path | str],
    *,
    kind: str,
    split: str = "train",
) -> tuple[list[Path], bool]:
    """Resolve BC or RL source file(s), honoring `dataset.json` and rejecting mixed kinds/splits."""
    files, manifest_meta = resolve_dataset_source_with_manifest(
        source, kind=kind, split=split
    )
    return files, (manifest_meta is not None)


def compute_source_data_fingerprint(
    files: Sequence[Path],
    *,
    source_format: str,
    schema_id: str = STRUCTURED_V2_SCHEMA_ID,
    manifest_sha256: str = KANACHAN_ACTION_MANIFEST_SHA256,
    max_items: int | None = None,
    shared_across_ranks: bool = False,
    verify_source_per_rank: bool = False,
    expected_manifest_entries: Sequence[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Compute ordered byte-content SHA-256 identity independent of filesystem path or mtime.

    When `shared_across_ranks=True` inside an initialized process group:
    - If `verify_source_per_rank=False` (default for shared storage), Rank 0 hashes once
      and broadcasts `(source_data_sha256, file_entries)` to peer ranks.
    - If `verify_source_per_rank=True` (multi-node local copies), every rank hashes its
      local copy and verifies identical digests via `all_gather_object` with unified error sync.
    """
    ordered_files = [Path(f) for f in files]
    use_ddp = bool(shared_across_ranks and dist.is_available() and dist.is_initialized())
    rank = dist.get_rank() if use_ddp else 0
    world_size = dist.get_world_size() if use_ddp else 1

    def _compute_local() -> tuple[str, list[dict[str, Any]]]:
        entries: list[dict[str, Any]] = []
        if expected_manifest_entries is not None and len(expected_manifest_entries) != len(ordered_files):
            raise ValueError(
                f"Manifest entry count ({len(expected_manifest_entries)}) != file count ({len(ordered_files)})."
            )
        for idx, fpath in enumerate(ordered_files):
            sz, hex_digest = sha256_file_bytes(fpath)
            if expected_manifest_entries is not None:
                exp = expected_manifest_entries[idx]
                if "bytes" in exp and int(exp["bytes"]) != sz:
                    raise RuntimeError(
                        f"Manifest byte-size mismatch for {fpath}: expected {exp['bytes']}, got {sz}."
                    )
                if "sha256" in exp and str(exp["sha256"]).lower() != hex_digest.lower():
                    raise RuntimeError(
                        f"Manifest SHA-256 mismatch for {fpath}: expected {exp['sha256']}, got {hex_digest}."
                    )
            entries.append({"index": idx, "size": sz, "sha256": hex_digest})
        payload = {
            "source_format": str(source_format),
            "schema_id": str(schema_id),
            "manifest_sha256": str(manifest_sha256),
            "max_items": int(max_items) if max_items is not None else None,
            "files": entries,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return digest, entries

    if not use_ddp:
        return _compute_local()

    if verify_source_per_rank:
        local_res: dict[str, Any]
        try:
            loc_sha, loc_entries = _compute_local()
            local_res = {"rank": rank, "sha": loc_sha, "entries": loc_entries, "err": None}
        except BaseException as exc:  # noqa: BLE001
            local_res = {"rank": rank, "sha": None, "entries": None, "err": f"{type(exc).__name__}: {exc}"}
        gathered: list[Any] = [None] * world_size
        dist.all_gather_object(gathered, local_res)
        errs = [f"rank {g['rank']}: {g['err']}" for g in gathered if isinstance(g, dict) and g.get("err")]
        if errs:
            raise RuntimeError(
                "Per-rank source content fingerprint computation failed: " + "; ".join(errs)
            )
        ref_sha = str(gathered[0]["sha"])
        ref_entries = list(gathered[0]["entries"])
        mismatches = [
            f"rank {g['rank']} ({g['sha']})"
            for g in gathered[1:]
            if str(g["sha"]) != ref_sha or list(g["entries"]) != ref_entries
        ]
        if mismatches:
            raise RuntimeError(
                f"Per-rank source content fingerprint mismatch against rank 0 ({ref_sha}): "
                + ", ".join(mismatches)
            )
        return ref_sha, ref_entries

    box: list[Any] = [None, None]
    if rank == 0:
        try:
            box[0] = _compute_local()
        except BaseException as exc:  # noqa: BLE001
            box[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(box, src=0)
    if box[1] is not None:
        raise RuntimeError(f"Rank-0 source content fingerprint computation failed: {box[1]}")
    res_sha, res_entries = box[0]
    return str(res_sha), list(res_entries)


def compute_bc_spool_recipe_fingerprint(
    *,
    allow_unlabeled: bool,
    allow_incomplete: bool,
    enable_early_shape_hint: bool,
    max_rounds: int | None,
    schema_version: str | None = None,
    reward_weights: Sequence[float] = DEFAULT_REWARD_WEIGHTS,
) -> str:
    """Hash BC parsing / disk-spool layout parameters."""
    rw = validate_reward_weights(reward_weights)
    payload = {
        "kind": "bc_spool_recipe_v3",
        "schema": structured_v2_schema(),
        "schema_version": str(schema_version or SOURCE_V3_BC_FORMAT_VERSION),
        "manifest_sha256": KANACHAN_ACTION_MANIFEST_SHA256,
        "allow_unlabeled": bool(allow_unlabeled),
        "allow_incomplete": bool(allow_incomplete),
        "enable_early_shape_hint": bool(enable_early_shape_hint),
        "max_rounds": int(max_rounds) if max_rounds is not None else None,
        "reward_weights": [float(x) for x in rw],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def compute_bc_preprocess_fingerprint(
    *,
    allow_unlabeled: bool,
    allow_incomplete: bool,
    enable_early_shape_hint: bool,
    max_rounds: int | None,
    suit_augmentation: bool = False,
    aug_seed: int = 1337,
    sampler_seed: int = 42,
    batch_size: int | None = None,
    bucket_mult: int = 8,
    drop_last: bool = False,
    schema_version: str | None = None,
    reward_weights: Sequence[float] = DEFAULT_REWARD_WEIGHTS,
) -> str:
    """Hash full BC preprocessing + deterministic replay/augmentation configuration."""
    rw = validate_reward_weights(reward_weights)
    payload = {
        "kind": "bc_preprocess_recipe_v3",
        "schema": structured_v2_schema(),
        "schema_version": str(schema_version or SOURCE_V3_BC_FORMAT_VERSION),
        "manifest_sha256": KANACHAN_ACTION_MANIFEST_SHA256,
        "allow_unlabeled": bool(allow_unlabeled),
        "allow_incomplete": bool(allow_incomplete),
        "enable_early_shape_hint": bool(enable_early_shape_hint),
        "max_rounds": int(max_rounds) if max_rounds is not None else None,
        "suit_augmentation": bool(suit_augmentation),
        "aug_seed": int(aug_seed) if suit_augmentation else None,
        "sampler_seed": int(sampler_seed),
        "batch_size": int(batch_size) if batch_size is not None else None,
        "bucket_mult": int(bucket_mult),
        "drop_last": bool(drop_last),
        "reward_weights": [float(x) for x in rw],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def bc_aug_seed_for_cursor(aug_seed: int, rank: int, epoch: int, cursor: int) -> int:
    """Compute collision-free per-cursor BC suit-augmentation seed across ranks/epochs."""
    return (
        int(aug_seed)
        + int(rank) * 1_000_003
        + int(epoch) * 100_000_007
        + int(cursor) * 10_007
    ) & 0x7FFF_FFFF_FFFF_FFFF


def compute_iql_preprocess_fingerprint(
    *,
    enable_early_shape_hint: bool,
    rewrite_rooms: int | None,
    rewrite_grades: int | None,
    reward_scheme: str,
    reward_plugin_sha256: str | None,
    score_unit: float,
    round_weight: float,
    discount_factor: float,
    grp: Any | None,
    reservoir_size: int,
    warmup_transitions: int,
    batch_size: int,
    drop_last: bool,
    seed: int,
    suit_augmentation: bool,
    aug_seed: int,
    schema_version: str | None = None,
    reward_weights: tuple[float, float, float, float] | None = None,
    prefill_full_pass: bool = False,
    sampling_mode: str = "shuffle",
    mask_overridden_skips: bool = True,
) -> str:
    """Hash full IQL preprocessing, reward/GRP identity, reservoir & replay configuration."""
    grp_meta = None
    if grp is not None:
        grp_meta = {
            "grp_sha256": getattr(grp, "grp_sha256", None),
            "ruleset_sha256": getattr(grp, "ruleset_sha256", None),
            "rank_payoffs": [float(x) for x in getattr(grp, "rank_payoffs", ())],
        }
    rw = reward_weights
    if rw is None and grp is not None:
        rp = getattr(grp, "rank_payoffs", None)
        if rp is not None:
            rw = tuple(float(x) for x in rp)
    if rw is None:
        rw = (1.5, 0.5, -0.5, -1.5)
    payload = {
        "kind": "iql_preprocess_recipe_v3",
        "mask_overridden_skips": bool(mask_overridden_skips),
        "schema": structured_v2_schema(),
        "schema_version": str(schema_version or SOURCE_V3_RL_FORMAT_VERSION),
        "manifest_sha256": KANACHAN_ACTION_MANIFEST_SHA256,
        "enable_early_shape_hint": bool(enable_early_shape_hint),
        "rewrite_rooms": int(rewrite_rooms) if rewrite_rooms is not None else None,
        "rewrite_grades": int(rewrite_grades) if rewrite_grades is not None else None,
        "reward_scheme": str(reward_scheme),
        "reward_plugin_sha256": reward_plugin_sha256,
        "score_unit": float(score_unit),
        "round_weight": float(round_weight),
        "discount_factor": float(discount_factor),
        "reward_weights": [float(x) for x in rw],
        "grp": grp_meta,
        "reservoir_size": int(reservoir_size),
        "reservoir_sampler_version": 3 if prefill_full_pass else 2,
        "prefill_full_pass": bool(prefill_full_pass),
        "warmup_transitions": int(warmup_transitions),
        "batch_size": int(batch_size),
        "drop_last": bool(drop_last),
        "seed": int(seed),
        "suit_augmentation": bool(suit_augmentation),
        "aug_seed": int(aug_seed) if suit_augmentation else None,
    }
    # Full prefill always uses Algorithm R.
    if sampling_mode != "reservoir" and not prefill_full_pass:
        payload["sampling_mode"] = sampling_mode
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def combine_dataset_identity(
    source_data_sha256: str,
    preprocess_recipe_sha256: str,
) -> str:
    """Combine content identity and recipe identity into a single canonical digest."""
    payload = {
        "source_data_sha256": str(source_data_sha256),
        "preprocess_recipe_sha256": str(preprocess_recipe_sha256),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


__all__ = [
    "SOURCE_V3_BC_FORMAT_VERSION",
    "SOURCE_V3_RL_FORMAT_VERSION",
    "bc_aug_seed_for_cursor",
    "combine_dataset_identity",
    "compute_bc_preprocess_fingerprint",
    "compute_bc_spool_recipe_fingerprint",
    "compute_iql_preprocess_fingerprint",
    "compute_reward_plugin_sha256",
    "compute_source_data_fingerprint",
    "ddp_sync_local_call",
    "resolve_dataset_source_files",
    "resolve_dataset_source_with_manifest",
    "sha256_file_bytes",
]
