# tifxyz-radial-repair

A CPU tool for correcting isolated inward spikes in the original TIFXYZ surface grids of PHerc. 500P2. A single misplaced vertex can create long triangular faces between a local patch of papyrus and a distant point in the scan. This tool proposes a replacement only where opposing neighbors support one. It leaves holes open and records each change for undo.

Five public grids contained 538,553 valid points. The tool changed 316 and eliminated all 131 edges longer than 50 times the typical grid spacing. At a lower threshold of 2.5 times that spacing, 616 long edges remain. The files here include code, sample identifiers, checksums and aggregate measurements. There are no scroll images, meshes or point lists in the repository.

![Schematic spike and local estimate beside measured counts. Two segments retain 430 and 186 long edges.](radial-repair.svg)

## Install and run

Use Python 3.10 or later in a fresh environment. The reference run used Python 3.13.14, NumPy 2.5.2 and OpenCV 5.0.0 on Windows. The CLI works offline.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python radial_repair.py repair input.tifxyz fixed.tifxyz
python radial_repair.py undo fixed.tifxyz restored.tifxyz
```

Give the tool a **single grid** in its original scan coordinates. The directory must contain exactly `x.tif`, `y.tif`, `z.tif` and `meta.json`. Each TIFF must contain a single 2D float32 plane with the same dimensions as the others. Each valid triplet holds a nonnegative XYZ position in scan voxels. A negative or nonfinite component disqualifies the point. The CLI refuses additional files such as masks because it cannot guarantee their consistency after a repair.

Both commands require a new output directory outside the input, under an existing parent. They never modify the input. Repair checks the decoded output values before writing and prints a JSON summary. The resulting directory holds the four mesh files and `repair.json`. The summary includes the median original edge length, counts of flagged and repaired points, maximum edge length and counts above two thresholds. The thresholds always use the original spacing.

**Keep the input and the local journal.** The journal contains changed indices and the original coordinate bits. Treat it as data from the source mesh. Undo checks the mesh and metadata digests, restores the original float32 values and writes a clean four-file grid. TIFF encoding and file tags may differ from the originals. The bytes of `meta.json` stay unchanged in both operations, including any original identifier, bounding box or cached area. Recompute derived metadata before relying on it. Keep candidate and original grids in separate projects if their IDs would collide. An interrupted write may leave an incomplete new directory.

## Reproduce the measurements

Use a separate directory for the public benchmark data. Only `reproduce.py --fetch` makes network requests. It reads fixed public S3 objects with HTTP GET and downloads no executable code. The CLI and unit tests need no network access.

```sh
# Download the six listed meshes and check geometry.
python reproduce.py ../scroll-cache --fetch

# Also download the necessary CT neighborhoods and verify all reference numbers.
python reproduce.py ../scroll-cache --fetch --ct

# Repeat without network access after caching.
python reproduce.py ../scroll-cache --ct
```

For a complete CLI example after fetching the data, run the following commands from the source directory with unused destination names.

```sh
python radial_repair.py repair ../scroll-cache/20250611171318 ../candidate.tifxyz
python radial_repair.py undo ../candidate.tifxyz ../restored.tifxyz
```

The mesh-only run checks 24 SHA-256 file digests from [samples.json](samples.json). It also checks that undo recovers every float bit and that all untouched points retain their values. Full validation reads level-zero CT in 64 KiB byte ranges, about 54 MiB of cached slabs. Missing chunks explicitly returned as `NoSuchKey` use the volume's declared zero fill. Other HTTP failures stop the run. The optional CT check verifies the digest of every ordered sequence of paired neighborhood medians. The script prints JSON, compares it with [expected.json](expected.json) and exits with a nonzero status on mismatch. If an upstream file changes, preserve the old cache for comparison.

## What the filter tests

Let *h* be the median length of all horizontal and vertical edges with two valid endpoints. For a valid center *p*, consider the two neighbors one step away on the same row, then on the same column. Their midpoint is *m*. Set *s* to the conventional invalid triplet with all three components equal to minus one.

1. The neighbors must be less than 3*h* apart and the center must be more than 1.3*h* from *m*.
2. Project *p* onto the ray from *s* to *m*. The projection must fall short of *m*, with perpendicular distance below 0.65*h*. A qualifying pair on either axis flags the center.
3. Exclude all flagged points before making any estimates. Each axis with an unflagged, close opposing pair proposes its midpoint. Where both second neighbors exist, try the four-point cubic stencil with weights `[-1, 9, 9, -1] / 16`. Accept the cubic result only if it stays within 0.4*h* of the midpoint and remains a valid coordinate.
4. Average the supported axes. A point with no supported axis stays untouched. Every estimate uses the original anchors in a single pass.

The radial model is a hypothesis about a failure pattern. The implementation does not establish which upstream operation caused it. It uses neither CT values nor periodic grid positions for selection.

## Geometry on public data

The first two segments informed development. The next three came from the same scroll and were checked using the same fixed thresholds. The final row is a separate control on PHerc. 814. Arrows indicate before and after counts.

| Segment | Valid points | Changed | Edges above 2.5h | Edges above 50h |
| --- | ---: | ---: | ---: | ---: |
| 20250611171318 | 106,004 | 48 | 145 -> 0 | 48 -> 0 |
| 20250611171745 | 73,658 | 37 | 126 -> 0 | 6 -> 0 |
| 20250611170257 | 138,218 | 99 | 745 -> 430 | 48 -> 0 |
| 20250611172135 | 115,858 | 33 | 295 -> 186 | 8 -> 0 |
| 20250611173014 | 104,815 | 99 | 316 -> 0 | 21 -> 0 |
| 20260225160055 (control) | 8,891 | 0 | 0 -> 0 | 0 -> 0 |

A post-hoc observation helps distinguish the pattern from ordinary surface roughness. All 316 changed vertices lie on a zero-based row or column divisible by six. Only 167,812 of the 538,553 valid points occupy those lines. This observation is specific to the five grids.

### Estimating positions where the original value is known

The benchmark hides valid points on a fixed five-cell lattice (row remainder 2, column remainder 3), excluding any location whose centered 11 x 11 window contains a detected spike. It compares the same supported positions against a midpoint-only estimate using the same anchors and fallback rules. The metric is Euclidean error in scan voxels, computed in double precision before saving the float32 grid. This checks interpolation on ordinary vertices. It cannot establish ground truth at corrupted vertices.

| Group | Supported hidden points | Median, midpoint | Median, proposed | P90, midpoint | P90, proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| First two | 6,969 | 0.350 | 0.278 | 1.111 | 0.900 |
| Later three | 13,643 | 0.291 | 0.244 | 1.057 | 0.881 |
| All five | 20,612 | 0.310 | 0.254 | 1.077 | 0.886 |

### Checking support in the CT scan

The separate CT check uses [PHerc. 500P2](https://scrollprize.org/data_browser/PHerc0500P2), volume `20250528085330`, 4.317 micrometres per voxel. It rounds XYZ to the nearest voxel, reads the masked uint8 volume in ZYX order, and takes the median of a 3 x 3 x 3 neighborhood. Table values are the medians across the modified positions.

| Group | Points | Before | After | Higher | Lower | Equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First two | 85 | 50 | 105 | 70 | 15 | 0 |
| Later three | 231 | 81 | 104 | 156 | 74 | 1 |
| All five | 316 | 66.5 | 104 | 226 | 89 | 1 |

The number of zero-valued neighborhoods fell from 65 to zero. Restricting the comparison to pairs with nonzero values at both positions gives median intensities of 83 and 103. Masking affects these numbers. Stronger CT response alone cannot establish sheet identity or ink visibility. Check cross-sections before accepting a candidate.

## Where the method can fail

- The method targets original `mesh/intermediate/tifxyz_original` grids with positive scan coordinates and approximately uniform sampling. Translation, rotation, recentering or prior normalization can invalidate its radial assumption.
- Genuine folds, tears or a different sampling density can produce misleading neighbors. The thresholds were developed on two grids. The other three grids test transfer within one scroll, and a single unchanged control provides limited evidence of specificity.
- Blocks of adjacent bad points can lack support. Residual long edges, especially in segment `20250611170257`, require separate inspection. The tool does not infer missing layers or fill invalid cells.
- The CLI holds the grid and working arrays in memory. Start with small segments. No downstream flattening, cross-scan scale calibration, ink rendering or text recognition was performed.
- [Public issue 3153](https://github.com/ScrollPrize/villa/issues/3153) discusses scale errors in related derived grids. These measurements apply to the upstream original grids. They do not show that the downstream scale problem has been resolved.

## Data and licensing

The code is released under the [MIT License](LICENSE). The dataset has its own [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/), subject to any asset-specific terms. Those terms apply separately to source material and derived meshes. The repair changes selected vertex positions. No raw or repaired scroll data is distributed here.

The benchmark uses *Vesuvius Challenge - CT Scans of Herculaneum Papyri*, Vesuvius Challenge (2026), accessed 28 December 2026. See the [dataset citation and creator credits](https://github.com/ScrollPrize/open-data#citation), [official format and citation guide](https://scrollprize.org/data), and [AWS Open Data listing](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/).
