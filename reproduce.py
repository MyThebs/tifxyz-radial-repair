"""Recompute aggregate results on the six public samples listed in samples.json."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

import radial_repair as rr

HERE = Path(__file__).resolve().parent
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
VOLUME = "PHerc0500P2/volumes/20250528085330-4.317um-1.2m-111keV-masked.zarr/0/"
EXPECTED = HERE / "expected.json"


def get(key, span=None):
    """Only fetch public data. Missing chunks use the verified Zarr fill value."""
    headers = {} if span is None else {"Range": "bytes=%d-%d" % span}
    for attempt in range(3):
        try:
            with urlopen(Request(BASE + key, headers=headers), timeout=40) as response:
                if span is not None:
                    left, right = span
                    header = f"bytes {left}-{right}/"
                    if (response.status != 206
                            or not response.headers.get("Content-Range", "").startswith(header)):
                        raise ValueError(f"Byte range not honored for {key}")
                return response.read()
        except HTTPError as error:
            if (span is not None and error.code == 404
                    and b"<Code>NoSuchKey</Code>" in error.read()):
                return bytes(span[1] - span[0] + 1)
            if error.code < 500 or attempt == 2:
                raise
        except (TimeoutError, URLError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)


def cached(path, key, fetch, span=None, checksum=None):
    if path.is_symlink():
        raise ValueError("Choose a cache without symlinks.")
    found = path.is_file()
    if not found and not fetch:
        raise FileNotFoundError(f"{path.name} missing. Use --fetch to populate the cache.")
    data = path.read_bytes() if found else get(key, span)
    if checksum and hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected file hash for {key}")
    if span and len(data) != span[1] - span[0] + 1:
        raise ValueError(f"Unexpected byte count for {key}")
    if not found:
        with path.open("xb") as out:
            out.write(data)
    return data


def ct_support(cache, points, fetch):
    """Read 3 x 3 x 3 neighborhoods in ZYX order, grouping 4-slice slabs."""
    folder = cache / "ct"
    folder.mkdir(exist_ok=True)
    cfg = json.loads(cached(folder / "volume.json", VOLUME + ".zarray", fetch))
    spec = {"dtype": "|u1", "order": "C", "filters": None, "compressor": None,
            "chunks": [128] * 3, "fill_value": 0, "dimension_separator": "/"}
    if any(cfg[k] != v for k, v in spec.items()):
        raise ValueError("Public Zarr layout has changed. Check the volume metadata.")
    tasks = defaultdict(list)
    cells = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    for i, point in enumerate(points):
        center = np.rint(point[::-1]).astype(int)
        for j, q in enumerate(center + cells):
            if np.any(q < 0) or np.any(q >= cfg["shape"]):
                raise ValueError("Point outside the CT volume.")
            z, y, x = q % 128
            first = z // 4 * 4
            tasks[(*tuple(q // 128), first)].append((i, j, z - first, y, x))

    def read_slab(task):
        z, y, x, first = task
        span = (first * 16384, (first + 4) * 16384 - 1)
        path = folder / f"{z}_{y}_{x}_{first}_4.bin"
        raw = cached(path, VOLUME + f"{z}/{y}/{x}", fetch, span)
        return np.frombuffer(raw, dtype=np.uint8).reshape(4, 128, 128)

    levels = np.empty((len(points), 27), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for task, slab in zip(tasks, pool.map(read_slab, tasks)):
            for i, j, z, y, x in tasks[task]:
                levels[i, j] = slab[z, y, x]
    return np.median(levels, axis=1).astype(np.uint8).reshape(-1, 2)


def holdout(grid):
    p = grid.astype(np.float64)
    mask, pitch = rr.detect(p)
    row, col = np.indices(mask.shape)
    near = cv2.dilate(mask.astype("uint8"), np.ones((11, 11), "uint8"))
    hide = rr.valid(p) & (row % 5 == 2) & (col % 5 == 3) & (near == 0)
    proposed, linear, ok = rr.reconstruct(p, hide, pitch)
    errors = [rr.length(a[ok] - p[ok]) for a in (linear, proposed)]
    return np.column_stack(errors)


def period_six(mask):
    # Post-hoc diagnostic. Neither detection nor interpolation uses grid phase.
    return int(((np.argwhere(mask) % 6 == 0).any(axis=1)).sum())


def stats(errors, intensities):
    h = np.concatenate(errors)
    record = {"holdout": len(h),
              "median_linear_proposed": np.median(h, axis=0).round(6).tolist(),
              "p90_linear_proposed": np.quantile(h, 0.9, axis=0).round(6).tolist()}
    if intensities:
        a = np.concatenate(intensities)
        before, after = a.T
        record.update(
            ct_count=len(a), ct_median=np.median(a, axis=0).tolist(),
            ct_zero=(a == 0).sum(axis=0).tolist(),
            ct_nonzero_pairs_median=np.median(a[(a > 0).all(axis=1)], axis=0).tolist(),
            higher=int((after > before).sum()), lower=int((after < before).sum()),
            equal=int((after == before).sum()))
    return record


def benchmark(cache, fetch=False, ct=False):
    cache.mkdir(parents=True, exist_ok=True)
    samples = json.loads((HERE / "samples.json").read_bytes())
    meshes, errors, signals = {}, [], []
    for sample in samples:
        identifier = sample["id"]
        folder = cache / identifier
        folder.mkdir(exist_ok=True)
        for name in rr.CORE:
            cached(folder / name, sample["prefix"] + "/" + name, fetch,
                   checksum=sample["files"][name])
        grid, meta = rr.read_mesh(folder)
        output, report = rr.repair(grid, meta)
        restored = rr.undo_repair(output, meta, report)
        if restored.tobytes() != grid.tobytes():
            raise RuntimeError(f"Undo failed for {identifier}")
        changes = np.zeros(grid.shape[:2], bool)
        changes.flat[report["undo"]["flat_indices"]] = True
        if output[~changes].tobytes() != grid[~changes].tobytes():
            raise RuntimeError(f"Unflagged point changed for {identifier}")
        row = {"valid": report["valid"], "changed": report["repaired"],
               "on_six": period_six(rr.valid(grid)), "changed_on_six": period_six(changes)}
        for key in ("above_2_5_pitch", "above_50_pitch"):
            row[key] = [report[side][key] for side in ("before", "after")]
        meshes[identifier] = row
        if sample["group"] == "control":
            continue
        errors.append(holdout(grid))
        if ct:
            pairs = np.stack([grid[changes], output[changes]], axis=1).reshape(-1, 3)
            matrix = ct_support(cache, pairs, fetch)
            if hashlib.sha256(matrix.tobytes()).hexdigest() != sample["ct_paired_digest"]:
                raise ValueError(f"CT support differs from the reference for {identifier}")
            signals.append(matrix)
    return {"meshes": meshes, "initial": stats(errors[:2], signals[:2]),
            "held_out": stats(errors[2:], signals[2:]), "all": stats(errors, signals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="separate directory for public data")
    parser.add_argument("--fetch", action="store_true", help="GET missing public samples")
    parser.add_argument("--ct", action="store_true", help="also check CT support")
    args = parser.parse_args()
    results = benchmark(args.cache, args.fetch, args.ct)
    print(json.dumps(results, indent=2))
    expected = json.loads(EXPECTED.read_bytes())
    if not args.ct:
        for label in ("initial", "held_out", "all"):
            expected[label] = {k: v for k, v in expected[label].items()
                               if k == "holdout" or k.endswith("_linear_proposed")}
    if results != expected:
        raise SystemExit("Reference mismatch. Inspect the metrics and cached inputs.")


if __name__ == "__main__":
    main()
