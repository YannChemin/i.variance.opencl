#!/usr/bin/env python3
"""Build the local real pixel sample used by the real pixel tests.

The operator names a hyperspectral 3D raster on the command line; the
script draws cells from it at uniformly random positions and writes a bare
array of their spectra.

What the output file does and does not hide:

- it carries no easting, northing, coordinate reference system, extent,
  resolution, acquisition time, wavelength table, sensor name or project
  name, and the rows are shuffled with a fixed seed, so nothing in the file
  says where the cells are or what produced them;
- near duplicates are removed, so no two samples describe the same or a
  similar surface: a spectrum is kept only if its relative Euclidean
  distance to every spectrum already kept exceeds --min-distance, which
  bounds shape and brightness similarity in one test;
- **it is not anonymised.** A spectrum of several hundred bands is a high
  dimensional fingerprint. Anyone holding the source cube can match every
  sample back to its cell by nearest neighbour search in seconds. Dropping
  the coordinates stops a stranger locating the cells; it does not
  de-identify the sample against whoever owns the source data. The values
  themselves also carry scene content: the materials present, the
  illumination state and the radiometric calibration level.

So the output is a local artefact. It is excluded from version control by
tests/data/.gitignore, and it inherits the licence and confidentiality of
whatever the source raster belongs to. Do not publish or redistribute it.

Reading is done from a throwaway mapset (--tmp-mapset), so a concurrent
session holding the lock on the source mapset is never disturbed.

Usage:
    ./make_sample_fixture.py --project <gisdbase>/<project> \
        --raster3d <map> [--points 6000] [--cells 768]

SPDX-License-Identifier: Unlicense
"""

import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "data" / "hyperspectral_sample.npz"


def sample_spectra(project, raster3d, npoints, seed, grass_bin):
    """Query npoints random cells of the cube and return the raw text."""
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "spectra.txt"
        script = pathlib.Path(tmp) / "sample.sh"
        script.write_text(
            "set -e\n"
            f"g.region raster_3d={raster3d}\n"
            f"v.random output=pts npoints={npoints} seed={seed} --q --o\n"
            f"r3.what input={raster3d} points=pts output={out}"
            " separator=comma --q --o\n"
        )
        subprocess.run(
            [grass_bin, "--tmp-mapset", project, "--exec", "bash", str(script)],
            check=True,
        )
        return out.read_text()


def parse(text):
    """Drop the coordinates and every incomplete spectrum."""
    rows = []
    incomplete = 0
    for line in text.splitlines():
        fields = line.split(",")
        values = fields[2:]  # discard easting and northing here and for good
        if not values or any(v in ("*", "") for v in values):
            incomplete += 1
            continue
        rows.append([float(v) for v in values])
    return np.array(rows, dtype=np.float64), incomplete


def deduplicate(spectra, min_distance):
    """Greedy: keep a spectrum only if it is far enough from every kept one.

    The relative Euclidean distance ||a-b|| / mean(||a||, ||b||) rejects both
    a near identical shape and a near identical brightness in one test.
    """
    kept, norms = [], []
    for s in spectra:
        n = float(np.linalg.norm(s))
        if kept:
            k = np.asarray(kept)
            kn = np.asarray(norms)
            d = np.linalg.norm(k - s, axis=1) / (0.5 * (kn + n))
            if d.min() <= min_distance:
                continue
        kept.append(s)
        norms.append(n)
    return np.asarray(kept)


def diversity(spectra):
    """Worst case similarity actually achieved, for the fixture metadata."""
    norms = np.linalg.norm(spectra, axis=1)
    dist = np.linalg.norm(spectra[:, None, :] - spectra[None, :, :], axis=2) / (
        0.5 * (norms[:, None] + norms[None, :])
    )
    np.fill_diagonal(dist, np.inf)
    unit = spectra / norms[:, None]
    cos = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(cos, -1.0)
    return float(dist.min()), float(np.degrees(np.arccos(cos.max())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--project",
        required=True,
        help="path to the GRASS project holding the source 3D raster",
    )
    ap.add_argument("--raster3d", required=True, help="name of the source 3D raster")
    ap.add_argument("--grass-bin", default="grass")
    ap.add_argument("--points", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--min-distance", type=float, default=0.08)
    ap.add_argument(
        "--cells",
        type=int,
        default=768,
        help="cells to keep; must equal rows x cols of the test grid",
    )
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--cols", type=int, default=32)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if args.rows * args.cols != args.cells:
        sys.exit("rows x cols must equal cells: no cell may be repeated")

    text = sample_spectra(
        args.project, args.raster3d, args.points, args.seed, args.grass_bin
    )
    spectra, incomplete = parse(text)
    print(f"complete spectra {len(spectra)}, incomplete dropped {incomplete}")

    rng = np.random.default_rng(args.seed)
    spectra = spectra[rng.permutation(len(spectra))]
    unique = deduplicate(spectra, args.min_distance)
    print(f"unique spectra {len(unique)} at relative distance > {args.min_distance}")
    if len(unique) < args.cells:
        sys.exit(
            f"only {len(unique)} unique spectra, {args.cells} needed; raise "
            "--points or lower --min-distance"
        )
    unique = unique[: args.cells]

    min_dist, min_angle = diversity(unique)
    if not np.all(unique == np.round(unique)):
        sys.exit("spectra are not integral, int16 storage would lose data")
    data = unique.astype(np.int16)
    if not np.all(data.astype(np.float64) == unique):
        sys.exit("int16 storage is not lossless for this sample")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        spectra=data,
        rows=np.int32(args.rows),
        cols=np.int32(args.cols),
        note=np.str_(
            "real radiance samples, coordinates and metadata stripped, "
            "shuffled, near duplicates removed; local artefact, not for "
            "redistribution"
        ),
        min_relative_distance=np.float64(min_dist),
        min_sam_angle_deg=np.float64(min_angle),
        value_range=np.array([data.min(), data.max()], dtype=np.int32),
    )
    print(
        f"wrote {args.out} : {data.shape[0]} cells x {data.shape[1]} bands, "
        f"min relative distance {min_dist:.4f}, min SAM angle "
        f"{min_angle:.3f} deg, values {data.min()}..{data.max()}, "
        f"{args.out.stat().st_size / 1024:.0f} KB"
    )


if __name__ == "__main__":
    main()
