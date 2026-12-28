"""Conservative, offline repair of inward spikes in one TIFXYZ mesh."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

CORE = ("x.tif", "y.tif", "z.tif", "meta.json")
REPORT = "repair.json"
FORMAT = "tifxyz-radial-repair/v1"


def length(vectors):
    return np.linalg.norm(vectors, axis=-1)


def valid(points):
    return np.isfinite(points).all(axis=-1) & (points >= 0).all(axis=-1)


def shifted(a, dy, dx):
    """Read neighbors without wrapping the opposite side of the mesh."""
    result = np.roll(a, (-dy, -dx), axis=(0, 1))
    if dy > 0:
        result[-dy:] = np.nan
    elif dy < 0:
        result[:-dy] = np.nan
    if dx > 0:
        result[:, -dx:] = np.nan
    elif dx < 0:
        result[:, :-dx] = np.nan
    return result


def edge_lengths(points):
    live = valid(points)
    vertical = length(np.diff(points, axis=0))[live[:-1] & live[1:]]
    horizontal = length(np.diff(points, axis=1))[live[:, :-1] & live[:, 1:]]
    return np.concatenate((vertical, horizontal))


def detect(points):
    """Find displaced centers consistent with shrinkage toward the sentinel."""
    lengths = edge_lengths(points)
    pitch = float(np.median(lengths)) if lengths.size else 0.0
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("No positive median edge length among valid neighbors.")
    live = valid(points)
    surface = np.where(live[..., None], points, np.nan)
    flagged = np.zeros(live.shape, dtype=bool)
    for dy, dx in ((1, 0), (0, 1)):
        left = shifted(surface, dy, dx)
        right = shifted(surface, -dy, -dx)
        middle = (left + right) / 2
        # Coordinates relative to the conventional invalid TIFXYZ triplet.
        ray = middle + 1
        fraction = ((points + 1) * ray).sum(-1) / (ray ** 2).sum(-1)
        off_axis = length(points + 1 - fraction[..., None] * ray)
        flagged |= (
            live
            & (length(left - right) < 3 * pitch)
            & (length(points - middle) > 1.3 * pitch)
            & (fraction < 1)
            & (off_axis < 0.65 * pitch)
        )
    return flagged, pitch


def reconstruct(points, flagged, pitch):
    """Read only unflagged points. Return the proposal, linear baseline and mask."""
    anchors = np.where((valid(points) & ~flagged)[..., None], points, np.nan)
    estimate = np.zeros_like(points)
    baseline = np.zeros_like(points)
    votes = np.zeros(flagged.shape, dtype=np.int8)
    for dy, dx in ((1, 0), (0, 1)):
        left = shifted(anchors, dy, dx)
        right = shifted(anchors, -dy, -dx)
        middle = (left + right) / 2
        cubic = (9 * (left + right) - shifted(anchors, 2 * dy, 2 * dx)
                 - shifted(anchors, -2 * dy, -2 * dx)) / 16
        supported = flagged & (length(left - right) < 3 * pitch)
        use_cubic = supported & (length(cubic - middle) < 0.4 * pitch) & valid(cubic)
        proposal = np.where(use_cubic[..., None], cubic, middle)
        estimate[supported] += proposal[supported]
        baseline[supported] += middle[supported]
        votes[supported] += 1
    changed = flagged & (votes > 0)
    result, linear = points.copy(), points.copy()
    result[changed] = estimate[changed] / votes[changed, None]
    linear[changed] = baseline[changed] / votes[changed, None]
    return result, linear, changed


def check_files(folder, undo=False):
    expected = set(CORE) | ({REPORT} if undo else set())
    if not folder.is_dir():
        raise ValueError("Input must be one TIFXYZ directory.")
    present = {entry.name for entry in folder.iterdir()}
    if expected != present:
        raise ValueError("Expected exactly " + ", ".join(sorted(expected))
                         + ". Extra masks or channels need separate handling.")
    if any(not (folder / n).is_file() or (folder / n).is_symlink() for n in expected):
        raise ValueError("Only regular, non-symlink input files are supported.")


def single_page_tiff(data):
    """Check the IFD chain before a decoder can silently take only page one."""
    order = {b"II": "little", b"MM": "big"}.get(data[:2])
    if not order or len(data) < 8:
        return False

    def number(start, width):
        if start + width > len(data):
            return None
        return int.from_bytes(data[start:start + width], order)

    kind = number(2, 2)
    if kind == 42:
        width, count_size, stride = 4, 2, 12
    elif kind == 43 and number(4, 2) == 8:
        width, count_size, stride = 8, 8, 20
    else:
        return False
    position = number(width, width)
    if not position:
        return False
    count = number(position, count_size)
    if not count:
        return False
    return number(position + count_size + stride * count, width) == 0


def read_mesh(folder):
    metadata = (folder / "meta.json").read_bytes()
    info = json.loads(metadata)
    if not isinstance(info, dict) or str(info.get("format", "tifxyz")).lower() != "tifxyz":
        raise ValueError("Expected a TIFXYZ metadata object.")
    channels = []
    for name in CORE[:3]:
        # Decode bytes so that non-ASCII Windows paths work with older OpenCV builds.
        data = (folder / name).read_bytes()
        if not single_page_tiff(data):
            raise ValueError(f"{name} must be a single-page TIFF.")
        raw = np.frombuffer(data, dtype=np.uint8)
        plane = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if plane is None or plane.ndim != 2 or plane.dtype != np.float32:
            raise ValueError(f"{name} must be a single-channel float32 TIFF.")
        if channels and plane.shape != channels[0].shape:
            raise ValueError("The three TIFFs must have the same shape.")
        channels.append(plane)
    return np.stack(channels, axis=-1), metadata


def digest(grid, metadata):
    h = hashlib.sha256(metadata)
    h.update(np.asarray(grid.shape, dtype="<u8").tobytes())
    h.update(np.ascontiguousarray(grid, dtype="<f4").tobytes())
    return h.hexdigest()


def edge_summary(grid, pitch):
    lengths = edge_lengths(grid.astype(np.float64))
    return {"max_length": float(lengths.max()),
            "above_2_5_pitch": int((lengths > 2.5 * pitch).sum()),
            "above_50_pitch": int((lengths > 50 * pitch).sum())}


def repair(grid, metadata):
    points = grid.astype(np.float64)
    flagged, pitch = detect(points)
    revised, _, changed = reconstruct(points, flagged, pitch)
    output = grid.copy()
    output[changed] = revised[changed].astype(np.float32)
    if not valid(output[changed]).all():
        raise ValueError("Proposal exceeds the supported coordinate range.")
    # Local-only undo journal. Raw float bits preserve signed zero exactly.
    indices = np.flatnonzero(changed)
    originals = grid[changed].view(np.uint32).tolist()
    journal = {
        "format": FORMAT,
        "shape": list(grid.shape[:2]),
        "valid": int(valid(grid).sum()),
        "flagged": int(flagged.sum()),
        "repaired": int(changed.sum()),
        "pitch": pitch,
        "before": edge_summary(grid, pitch),
        "after": edge_summary(output, pitch),
        "original_digest": digest(grid, metadata),
        "repaired_digest": digest(output, metadata),
        "undo": {"flat_indices": indices.tolist(), "original_bits": originals},
    }
    return output, journal


def undo_repair(grid, metadata, journal):
    if journal["format"] != FORMAT or journal["repaired_digest"] != digest(grid, metadata):
        raise ValueError("Mesh or metadata differs from the repair record.")
    indices = np.asarray(journal["undo"]["flat_indices"], dtype=np.int64)
    words = np.asarray(journal["undo"]["original_bits"], dtype=np.uint32).reshape(-1, 3)
    if (indices.ndim != 1 or len(indices) != len(words)
            or len(indices) != journal["repaired"] or np.any(indices < 0)
            or np.any(indices >= grid.size // 3) or np.any(np.diff(indices) <= 0)):
        raise ValueError("Invalid repair record.")
    restored = grid.copy()
    restored.reshape(-1, 3)[indices] = words.view(np.float32)
    if digest(restored, metadata) != journal["original_digest"]:
        raise ValueError("Reconstructed values failed the original digest check.")
    return restored


def write_new(target, grid, metadata, journal=None):
    """Stage, verify and reserve the output directory exclusively."""
    if target.exists() or target.is_symlink():
        raise FileExistsError("Output path must not already exist.")
    if not target.parent.is_dir():
        raise FileNotFoundError("Create the output parent directory first.")
    with tempfile.TemporaryDirectory(prefix=".radial-", dir=target.parent) as tmp:
        stage = Path(tmp)
        for channel, name in enumerate(CORE[:3]):
            ok, buf = cv2.imencode(".tif", grid[..., channel])
            if not ok:
                raise ValueError(f"Cannot encode {name}.")
            (stage / name).write_bytes(buf.tobytes())
        (stage / "meta.json").write_bytes(metadata)
        if journal is not None:
            (stage / REPORT).write_text(json.dumps(journal, indent=2, allow_nan=False)
                                        + "\n", encoding="utf-8")
        if digest(*read_mesh(stage)) != digest(grid, metadata):
            raise ValueError("TIFF round trip changed the data.")
        target.mkdir(exist_ok=False)
        for path in stage.iterdir():
            with path.open("rb") as src, (target / path.name).open("xb") as dst:
                shutil.copyfileobj(src, dst)


def run(action, source, target):
    source = Path(source).resolve()
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Output path must not already exist.")
    target = target.resolve()
    if target == source or source in target.parents:
        raise ValueError("Write to a new directory outside the input.")
    check_files(source, undo=(action == "undo"))
    grid, metadata = read_mesh(source)
    if action == "repair":
        output, journal = repair(grid, metadata)
        write_new(target, output, metadata, journal)
        return {k: v for k, v in journal.items() if k != "undo"}
    if action == "undo":
        journal = json.loads((source / REPORT).read_bytes())
        output = undo_repair(grid, metadata, journal)
        write_new(target, output, metadata)
        return {"restored": journal["repaired"], "digest": digest(output, metadata)}
    raise ValueError("Unknown action.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["repair", "undo"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new sibling directory")
    args = parser.parse_args()
    try:
        summary = run(args.action, args.input, args.output)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
