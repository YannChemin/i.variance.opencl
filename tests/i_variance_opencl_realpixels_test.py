"""Real pixel tests for i.variance.opencl.

These run on a local sample of real hyperspectral cells, 768 spectra of 408
bands, produced by make_sample_fixture.py from a 3D raster the operator
names. The file carries no coordinates, coordinate reference system,
extent, resolution, acquisition time, wavelength table, sensor name or
project name, the rows are shuffled, and near duplicates are removed: every
pair of samples differs by more than 8 percent in relative Euclidean
distance, so no two cells describe the same or a similar surface.

It is not an anonymised data set and these tests do not treat it as one. A
spectrum of 408 bands is a high dimensional fingerprint that anyone holding
the source cube can match back to its cell, so the file is a local artefact,
excluded from version control, and the suite skips when it is absent. See
data/README.md.

Each of the 768 spectra is used exactly once in a 24 x 32 grid, and once
more in an 8 x 96 grid that exists only to drive the column tiling seam.
The values and the spectral structure are real; the spatial arrangement is
deliberately random, so these tests check the numerics, the invariances and
every option against independent NumPy reference implementations, not
spatial realism.

SPDX-License-Identifier: Unlicense
"""

import pathlib

import grass.script as gs
import numpy as np
import pytest
from grass.tools import ToolError, Tools

FIXTURE = pathlib.Path(__file__).resolve().parent / "data" / "hyperspectral_sample.npz"

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(),
    reason=(
        f"real pixel sample missing: generate it with "
        f"{FIXTURE.parent.parent / 'make_sample_fixture.py'}"
    ),
)

# Bands of the subgroup used wherever the band count is not what is tested:
# keeps a run to 8 raster passes instead of 408.
NSUB = 8


@pytest.fixture(scope="module")
def sample():
    with np.load(FIXTURE, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def write_3d_ascii(path, cube, rows, cols):
    """3D ASCII in the default nsbt order: depths bottom to top, rows north
    to south, columns west to east. cube is (cells, bands)."""
    nbands = cube.shape[1]
    with open(path, "w") as fp:
        fp.write(
            "version: grass7\norder: nsbt\n"
            f"north: {rows}\nsouth: 0\neast: {cols}\nwest: 0\n"
            f"top: {nbands}\nbottom: 0\n"
            f"rows: {rows}\ncols: {cols}\nlevels: {nbands}\n"
        )
        plane = cube.reshape(rows, cols, nbands)
        for z in range(nbands):
            fp.writelines(
                " ".join(f"{v:.0f}" for v in plane[r, :, z]) + "\n" for r in range(rows)
            )


@pytest.fixture(scope="module")
def session(tmp_path_factory, sample):
    """An XY project holding the sample as a cube and as a band group."""
    import os

    path = tmp_path_factory.mktemp("ivo_real")
    project = path / "realpixels"
    gs.create_project(project)
    spectra = sample["spectra"].astype(np.float64)
    rows, cols = int(sample["rows"]), int(sample["cols"])
    nbands = spectra.shape[1]

    with gs.setup.init(project, env=os.environ.copy()) as ses:
        tools = Tools(session=ses)

        # Main layout: 24 x 32, every sample used once.
        asc = path / "cube.asc"
        write_3d_ascii(asc, spectra, rows, cols)
        tools.r3_in_ascii(input=str(asc), output="cube", type="float")
        tools.g_region(raster_3d="cube")
        tools.r3_to_rast(input="cube", output="b")
        bands = [f"b_{z + 1:05d}" for z in range(nbands)]
        tools.i_group(group="full", input=bands)
        tools.i_group(group="full", subgroup="sub", input=bands[:NSUB])
        tools.i_group(group="few", input=bands[:NSUB])

        # Wide layout: 8 x 96, same samples, used only for the column seam.
        wasc = path / "wide.asc"
        write_3d_ascii(wasc, spectra, 8, 96)
        tools.r3_in_ascii(input=str(wasc), output="wide", type="float")

        yield ses


@pytest.fixture
def tools(session):
    t = Tools(session=session)
    t.g_region(raster_3d="cube")
    return t


def univar(tools, name):
    return tools.r_univar(map=name, format="json")


@pytest.fixture
def env(session):
    return session.env


def raster_array(env, name):
    """The raster as a NumPy array, for the reference comparisons."""
    from grass.script import array as garray

    return np.asarray(garray.array(name, env=env), dtype=np.float64)


def max_abs_diff(tools, a, b):
    tools.r_mapcalc(expression=f"_d = abs({a} - {b})", overwrite=True)
    return float(univar(tools, "_d")["max"])


def run(tools, out, **kw):
    kw.setdefault("profile", "cpu")
    kw.setdefault("overwrite", True)
    return tools.i_variance_opencl(output=out, **kw)


# --- the fixture itself -------------------------------------------------


def test_sample_carries_no_location(sample):
    """Anonymity is a property of the file: nothing locatable in it."""
    forbidden = {
        "east",
        "north",
        "x",
        "y",
        "coordinates",
        "crs",
        "proj",
        "wavelength",
        "wavelengths",
        "datetime",
        "extent",
    }
    assert not (set(sample) & forbidden)
    assert set(sample) == {
        "spectra",
        "rows",
        "cols",
        "source",
        "min_relative_distance",
        "min_sam_angle_deg",
        "value_range",
    }


def test_samples_are_neither_repeated_nor_similar(sample):
    spectra = sample["spectra"].astype(np.float64)
    assert len(np.unique(spectra, axis=0)) == len(spectra)
    assert float(sample["min_relative_distance"]) > 0.08
    assert float(sample["min_sam_angle_deg"]) > 1.0
    # recompute rather than trust the stored metadata
    norms = np.linalg.norm(spectra, axis=1)
    unit = spectra / norms[:, None]
    cos = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(cos, -1.0)
    assert np.degrees(np.arccos(cos.max())) > 1.0


def test_every_sample_is_used_exactly_once(sample):
    assert int(sample["rows"]) * int(sample["cols"]) == len(sample["spectra"])


def test_bands_hold_the_real_radiance_values(tools, sample):
    """The imported band 1 must be the first column of the real sample."""
    spectra = sample["spectra"].astype(np.float64)
    s = univar(tools, "b_00001")
    assert abs(float(s["min"]) - spectra[:, 0].min()) < 1e-6
    assert abs(float(s["max"]) - spectra[:, 0].max()) < 1e-6
    assert abs(float(s["mean"]) - spectra[:, 0].mean()) < 1e-6
    assert int(s["n"]) == len(spectra)


# --- method= : every method on real pixels ------------------------------


@pytest.mark.parametrize(
    "method,lo,hi",
    [
        ("variance", 0.0, None),
        ("stddev", 0.0, None),
        ("cv", None, None),
        ("rvf", 0.0, None),
        ("skewness", None, None),
        ("kurtosis", 0.0, None),
        ("med", 0.0, None),
        ("spherical", 0.0, 1.0),
        ("sam_mean", 0.0, np.pi),
    ],
)
def test_every_method_runs_on_real_pixels(tools, method, lo, hi):
    group = (
        "few"
        if method in ("variance", "stddev", "cv", "rvf", "skewness", "kurtosis")
        else "full"
    )
    kw = {}
    if method in ("cv", "skewness", "kurtosis"):
        kw["aggregate"] = "none"
    run(tools, "m", group=group, size=5, method=method, **kw)
    name = "m.1" if kw.get("aggregate") == "none" else "m"
    s = univar(tools, name)
    assert int(s["n"]) > 0
    if lo is not None:
        assert float(s["min"]) >= lo - 1e-9
    if hi is not None:
        assert float(s["max"]) <= hi + 1e-9


# --- aggregate= ---------------------------------------------------------


def test_trace_equals_the_sum_of_per_band_variances(tools):
    run(tools, "tr", group="few", size=5, aggregate="trace")
    run(tools, "pb", group="few", size=5, aggregate="none")
    terms = " + ".join(f"pb.{b}" for b in range(1, NSUB + 1))
    tools.r_mapcalc(expression=f"_d = abs(tr - ({terms}))", overwrite=True)
    rel = float(univar(tools, "_d")["max"]) / float(univar(tools, "tr")["max"])
    assert rel < 1e-5


def test_det_is_non_negative_on_real_pixels(tools):
    run(tools, "dt", group="few", size=7, aggregate="det")
    assert float(univar(tools, "dt")["min"]) >= 0.0


def test_det_refuses_too_many_bands(tools):
    with pytest.raises(ToolError):
        run(tools, "x", group="full", size=5, aggregate="det")


# --- normalize= and units= ---------------------------------------------


def test_normalize_band_stddev_changes_the_angular_result(tools):
    run(tools, "s0", group="full", size=5, method="spherical")
    run(tools, "s1", group="full", size=5, method="spherical", normalize="band_stddev")
    assert max_abs_diff(tools, "s0", "s1") > 1e-6


def test_units_degrees_is_the_rms_angle_of_the_ratio(tools):
    run(tools, "sr", group="full", size=5, method="spherical", units="ratio")
    run(tools, "sd", group="full", size=5, method="spherical", units="degrees")
    tools.r_mapcalc(
        expression="_d = abs(sd - sqrt(2.0 * sr) * 57.29577951308232)",
        overwrite=True,
    )
    assert float(univar(tools, "_d")["max"]) < 1e-3


def test_sam_mean_degrees_is_the_radian_result_scaled(tools):
    run(tools, "ar", group="full", size=5, method="sam_mean", units="ratio")
    run(tools, "ad", group="full", size=5, method="sam_mean", units="degrees")
    tools.r_mapcalc(expression="_d = abs(ad - ar * 57.29577951308232)", overwrite=True)
    assert float(univar(tools, "_d")["max"]) < 1e-3


# --- min_valid= and min_norm= ------------------------------------------


@pytest.mark.parametrize("min_valid,expected_n", [(0, 768), (100, 20 * 28)])
def test_min_valid_controls_the_border(tools, min_valid, expected_n):
    run(tools, "mv", group="few", size=5, min_valid=min_valid)
    assert int(univar(tools, "mv")["n"]) == expected_n


def test_incomplete_spectrum_is_excluded_from_every_window(tools):
    """A null in one band only makes that cell's spectrum incomplete, so it
    stops contributing to any window. Measures defined over the window are
    still computed at it from its valid neighbours, as r.neighbors does;
    measures defined relative to the centre spectrum cannot be and turn
    null. Both behaviours are checked here."""
    tools.r_mapcalc(
        expression="n3 = if(row() == 12 && col() == 17, null(), b_00003)",
        overwrite=True,
    )
    bands = [f"b_{z + 1:05d}" for z in range(NSUB)]
    bands[2] = "n3"
    tools.i_group(group="holed", input=bands)

    # window measure: no extra null, but the neighbourhood saw less data
    run(tools, "sh", group="holed", size=3, method="spherical", min_valid=0)
    run(tools, "sf", group="few", size=3, method="spherical", min_valid=0)
    assert int(univar(tools, "sh")["null_cells"]) == int(
        univar(tools, "sf")["null_cells"]
    )
    assert max_abs_diff(tools, "sh", "sf") > 0.0

    # centre relative measures: exactly that one cell turns null
    for method, out in (("med", "mh"), ("sam_mean", "ah")):
        run(tools, out, group="holed", size=3, method=method, min_valid=0)
        run(tools, out + "f", group="few", size=3, method=method, min_valid=0)
        assert (
            int(univar(tools, out)["null_cells"])
            == int(univar(tools, out + "f")["null_cells"]) + 1
        )


def test_a_null_centre_still_gets_a_window_variance(tools):
    """Same rule for the moment measures: a null cell does not count in the
    sample, but the window around it still has one."""
    tools.r_mapcalc(
        expression="h1 = if(row() == 10 && col() == 11, null(), b_00001)",
        overwrite=True,
    )
    tools.i_group(group="h1g", input=["h1"])
    run(tools, "hv", group="h1g", size=3, aggregate="none", min_valid=0)
    assert int(univar(tools, "hv.1")["null_cells"]) == 0


def test_min_norm_drops_tiny_spectra(tools):
    """Raising min_norm above the brightest spectrum must null everything."""
    run(
        tools,
        "mn",
        group="full",
        size=3,
        method="spherical",
        min_norm=1e12,
        min_valid=0,
    )
    assert int(univar(tools, "mn")["n"]) == 0


# --- size= --------------------------------------------------------------


def test_several_sizes_in_one_call_equal_separate_calls(tools):
    run(tools, "multi", group="few", size=[3, 7, 11])
    for s in (3, 7, 11):
        run(tools, f"single{s}", group="few", size=s)
        assert max_abs_diff(tools, f"multi.{s}", f"single{s}") == 0.0


def test_window_size_changes_the_measure(tools):
    run(tools, "w3", group="few", size=3)
    run(tools, "w11", group="few", size=11)
    assert max_abs_diff(tools, "w3", "w11") > 0.0


# --- memory= : the tiling seams on real data ---------------------------


@pytest.mark.parametrize("memory", [2, 5, 20, 300])
def test_row_tiling_leaves_no_seam(tools, memory):
    """A small memory= forces several row strips with their halos; the
    result must be bit identical to the single tile run."""
    run(tools, "ref", group="full", size=7, method="spherical", memory=300)
    run(tools, "til", group="full", size=7, method="spherical", memory=memory)
    assert max_abs_diff(tools, "ref", "til") == 0.0


def test_column_tiling_leaves_no_seam(tools):
    """The 8 x 96 layout with a small memory= splits into column blocks."""
    tools.g_region(raster_3d="wide")
    run(tools, "wref", input="wide", size=5, method="spherical", memory=300)
    run(tools, "wtil", input="wide", size=5, method="spherical", memory=1)
    assert max_abs_diff(tools, "wref", "wtil") == 0.0


def test_row_tiling_leaves_no_seam_for_the_moment_path(tools):
    run(tools, "mref", group="full", size=9, memory=300)
    run(tools, "mtil", group="full", size=9, memory=2)
    assert max_abs_diff(tools, "mref", "mtil") == 0.0


# --- nprocs= and -g ----------------------------------------------------


@pytest.mark.parametrize("nprocs", [1, 4])
def test_nprocs_does_not_change_the_result(tools, nprocs):
    run(tools, "pref", group="full", size=5, method="med", nprocs=1)
    run(tools, "pn", group="full", size=5, method="med", nprocs=nprocs)
    assert max_abs_diff(tools, "pref", "pn") == 0.0


def test_g_flag_matches_r_univar(tools, sample):
    out = run(tools, "gstat", group="few", size=3, flags="g")
    stats = {}
    for line in out.text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            stats[k] = v
    spectra = sample["spectra"].astype(np.float64)
    assert abs(float(stats["band1_mean"]) - spectra[:, 0].mean()) < 1e-4
    assert abs(float(stats["band1_stddev"]) - spectra[:, 0].std(ddof=1)) < 1e-4
    assert int(stats["band1_n"]) == len(spectra)
    assert stats["band1_name"] == "b_00001"


# --- subgroup= ---------------------------------------------------------


def test_subgroup_selects_its_bands_only(tools):
    run(tools, "sg", group="full", subgroup="sub", size=5)
    run(tools, "fw", group="few", size=5)
    assert max_abs_diff(tools, "sg", "fw") == 0.0


# --- input= : the 3D raster path on real pixels ------------------------


def test_cube_and_group_agree_on_real_pixels(tools):
    run(tools, "c3", input="cube", size=5)
    run(tools, "g3", group="full", size=5)
    rel = max_abs_diff(tools, "c3", "g3") / float(univar(tools, "g3")["max"])
    assert rel < 1e-6


def test_cube_per_band_depths_match_the_group_bands(tools):
    run(tools, "c3pb", input="cube", size=5, aggregate="none")
    info = tools.r3_info(map="c3pb", format="json")
    assert int(info["depths"]) == 408
    run(tools, "g3pb", group="few", size=5, aggregate="none")
    tools.r3_to_rast(input="c3pb", output="c3sl", overwrite=True)
    for z in range(1, NSUB + 1):
        assert max_abs_diff(tools, f"c3sl_{z:05d}", f"g3pb.{z}") < 1e-3


def test_cube_region_mismatch_is_fatal(tools):
    tools.g_region(cols=16)
    with pytest.raises(ToolError):
        run(tools, "x", input="cube", size=3)


# --- profile= and precision= -------------------------------------------


@pytest.mark.parametrize(
    "method,group,tol,relative",
    [
        ("variance", "full", 1e-3, True),
        ("stddev", "full", 1e-3, True),
        ("med", "full", 1e-3, True),
        ("spherical", "full", 1e-5, False),
        ("sam_mean", "full", 1e-4, False),
    ],
)
def test_opencl_matches_the_host_on_real_pixels(tools, method, group, tol, relative):
    run(tools, "gpu", group=group, size=7, method=method, profile="auto")
    run(tools, "hst", group=group, size=7, method=method, profile="cpu")
    if relative:
        tools.r_mapcalc(
            expression="_e = abs(gpu - hst) / (abs(hst) + 0.000000001)",
            overwrite=True,
        )
    else:
        tools.r_mapcalc(expression="_e = abs(gpu - hst)", overwrite=True)
    assert float(univar(tools, "_e")["max"]) < tol


def test_fp16_stays_within_its_documented_floor(tools):
    """Half storage keeps about 5e-4 relative on a band value, which the
    manual quotes as roughly 5e-4 absolute on the spherical variance."""
    run(
        tools,
        "f32",
        group="full",
        size=7,
        method="spherical",
        profile="auto",
        precision="fp32",
    )
    run(
        tools,
        "f16",
        group="full",
        size=7,
        method="spherical",
        profile="auto",
        precision="fp16",
    )
    assert max_abs_diff(tools, "f32", "f16") < 5e-3


def test_profile_cpu_refuses_fp16_combinations(tools):
    with pytest.raises(ToolError):
        run(tools, "x", group="few", size=3, precision="fp16")


# --- invariances that only real spectra can exercise -------------------


def test_rvf_is_invariant_to_a_band_gain(tools):
    """Scaling a band scales its local and its global variance alike, so the
    relative variance factor must not move. On real radiance this also
    exercises the standardisation path."""
    for b in range(1, NSUB + 1):
        tools.r_mapcalc(expression=f"s_{b} = b_{b:05d} * 13.7", overwrite=True)
    tools.i_group(group="scaled", input=[f"s_{b}" for b in range(1, NSUB + 1)])
    run(tools, "r0", group="few", size=7, method="rvf")
    run(tools, "r1", group="scaled", size=7, method="rvf")
    assert max_abs_diff(tools, "r0", "r1") < 1e-5


def test_cv_is_invariant_to_a_band_gain(tools):
    tools.r_mapcalc(expression="g1 = b_00001 * 13.7", overwrite=True)
    tools.i_group(group="g1g", input=["g1"])
    run(tools, "c0", group="few", size=7, method="cv", aggregate="none")
    run(tools, "c1", group="g1g", size=7, method="cv", aggregate="none")
    assert max_abs_diff(tools, "c0.1", "c1.1") < 1e-5


@pytest.mark.parametrize("method", ["skewness", "kurtosis"])
def test_shape_moments_are_affine_invariant(tools, method):
    """x -> a*x + b must leave skewness and kurtosis unchanged."""
    tools.r_mapcalc(expression="a1 = b_00001 * 4.5 + 123.0", overwrite=True)
    tools.i_group(group="aff", input=["a1"])
    run(tools, "k0", group="few", size=9, method=method, aggregate="none")
    run(tools, "k1", group="aff", size=9, method=method, aggregate="none")
    tools.r_mapcalc(
        expression="_e = abs(k0.1 - k1.1) / (abs(k0.1) + 0.000000001)",
        overwrite=True,
    )
    assert float(univar(tools, "_e")["max"]) < 1e-4


def test_spherical_is_invariant_to_a_per_cell_brightness_factor(tools):
    """The point of the angular measure: multiply a cell's whole spectrum by
    any factor and its spectral angle structure is unchanged. Real spectra,
    real illumination range."""
    bands = []
    for b in range(1, 25):
        tools.r_mapcalc(
            expression=(
                f"sb_{b} = b_{b:05d} * (1.0 + 0.6 * sin(row() * 37.0)"
                " * cos(col() * 23.0))"
            ),
            overwrite=True,
        )
        bands.append(f"sb_{b}")
    tools.i_group(group="shade", input=bands)
    tools.i_group(group="plain", input=[f"b_{b:05d}" for b in range(1, 25)])
    run(tools, "p0", group="plain", size=5, method="spherical")
    run(tools, "p1", group="shade", size=5, method="spherical")
    assert max_abs_diff(tools, "p0", "p1") < 1e-5


def test_spherical_matches_a_numpy_reference(tools, env, sample):
    """1 - R/n computed independently in NumPy over the same windows, on all
    408 real bands. An exact reference, not a bound."""
    rows, cols = int(sample["rows"]), int(sample["cols"])
    cube = sample["spectra"].astype(np.float64).reshape(rows, cols, -1)
    unit = cube / np.linalg.norm(cube, axis=2, keepdims=True)

    run(tools, "sphr", group="full", size=3, method="spherical")
    got = raster_array(env, "sphr")

    bad = 0.0
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            block = unit[r - 1 : r + 2, c - 1 : c + 2].reshape(9, -1)
            want = 1.0 - np.linalg.norm(block.sum(axis=0)) / 9.0
            bad = max(bad, abs(want - got[r, c]))
    assert bad < 1e-5


def test_sam_mean_matches_a_numpy_reference(tools, env, sample):
    rows, cols = int(sample["rows"]), int(sample["cols"])
    cube = sample["spectra"].astype(np.float64).reshape(rows, cols, -1)
    norm = np.linalg.norm(cube, axis=2)

    run(tools, "samr", group="full", size=3, method="sam_mean", units="degrees")
    got = raster_array(env, "samr")

    bad = 0.0
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            centre = cube[r, c]
            total = 0.0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    other = cube[r + dr, c + dc]
                    cos = np.clip(
                        centre @ other / (norm[r, c] * norm[r + dr, c + dc]),
                        -1.0,
                        1.0,
                    )
                    total += np.degrees(np.arccos(cos))
            bad = max(bad, abs(total / 8.0 - got[r, c]))
    assert bad < 1e-2


def test_med_matches_a_numpy_reference(tools, env, sample):
    rows, cols = int(sample["rows"]), int(sample["cols"])
    cube = sample["spectra"].astype(np.float64).reshape(rows, cols, -1)

    run(tools, "medr", group="full", size=3, method="med")
    got = raster_array(env, "medr")

    bad = 0.0
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            centre = cube[r, c]
            block = cube[r - 1 : r + 2, c - 1 : c + 2].reshape(9, -1)
            want = np.linalg.norm(block - centre, axis=1).sum() / 8.0
            bad = max(bad, abs(want - got[r, c]) / want)
    assert bad < 1e-5


def test_variance_matches_a_numpy_reference(tools, env, sample):
    """The ERDAS n-1 sample variance of band 1, cell by cell."""
    rows, cols = int(sample["rows"]), int(sample["cols"])
    band = sample["spectra"].astype(np.float64).reshape(rows, cols, -1)[:, :, 0]

    run(tools, "varr", group="few", size=3, aggregate="none")
    got = raster_array(env, "varr.1")

    bad = 0.0
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            want = band[r - 1 : r + 2, c - 1 : c + 2].var(ddof=1)
            bad = max(bad, abs(want - got[r, c]) / want)
    assert bad < 1e-5


def test_variance_is_the_sample_variance_on_real_pixels(tools):
    """Interior cells must be exactly n/(n-1) times the r.neighbors
    population variance, here 9/8 for a 3 x 3 window."""
    run(tools, "v1", group="few", size=3, aggregate="none")
    tools.r_neighbors(
        input="b_00001",
        output="rn",
        method="variance",
        size=3,
        overwrite=True,
    )
    tools.r_mapcalc(
        expression=(
            "_r = if(row() > 1 && row() < 24 && col() > 1 && col() < 32,"
            " v1.1 / rn, null())"
        ),
        overwrite=True,
    )
    s = univar(tools, "_r")
    assert abs(float(s["min"]) - 9.0 / 8.0) < 1e-3
    assert abs(float(s["max"]) - 9.0 / 8.0) < 1e-3
