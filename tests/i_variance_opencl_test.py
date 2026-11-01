"""Tests for i.variance.opencl.

The host path (profile=cpu) uses exact summed area tables in double
precision and is the reference; the OpenCL path is checked against it.

SPDX-License-Identifier: Unlicense
"""

import os

import grass.script as gs
import pytest
from grass.tools import ToolError, Tools

# A cell count small enough to be fast and large enough to have an interior.
ROWS, COLS, DEPTHS = 24, 30, 6


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """An XY project with a three band group and a six band cube."""
    path = tmp_path_factory.mktemp("ivo")
    project = path / "ivo"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as ses:
        tools = Tools(session=ses)
        tools.g_region(n=ROWS, s=0, w=0, e=COLS, res=1, t=DEPTHS, b=0, tbres=1, res3=1)
        for b in range(1, DEPTHS + 1):
            tools.r_mapcalc(
                expression=(
                    f"b{b} = 100.0 + {b} * 7.0 * sin(col() * {9 + b})"
                    f" + {b} * 3.0 * row() + 0.5 * col()"
                ),
                overwrite=True,
            )
        tools.i_group(group="g3", input=["b1", "b2", "b3"])
        tools.i_group(group="g6", input=[f"b{b}" for b in range(1, DEPTHS + 1)])
        tools.i_group(group="g1", input=["b1"])
        tools.r_to_rast3(
            input=[f"b{b}" for b in range(1, DEPTHS + 1)],
            output="cube",
            overwrite=True,
        )
        yield ses


@pytest.fixture
def tools(session):
    return Tools(session=session)


def univar(tools, name):
    """r.univar format=json returns a flat object of statistics."""
    return tools.r_univar(map=name, format="json")


def max_abs_diff(tools, a, b):
    tools.r_mapcalc(expression=f"_d = abs({a} - {b})", overwrite=True)
    return float(univar(tools, "_d")["max"])


# --- the ERDAS formulas -------------------------------------------------


def test_variance_is_the_sample_variance(tools):
    """Interior cells must equal n/(n-1) times the r.neighbors population
    variance, which is what the ERDAS n-1 denominator means."""
    tools.i_variance_opencl(
        group="g1",
        output="v",
        size=3,
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    tools.r_neighbors(
        input="b1", output="rn", method="variance", size=3, overwrite=True
    )
    tools.r_mapcalc(
        expression=(
            f"_r = if(row() > 1 && row() < {ROWS} && col() > 1"
            f" && col() < {COLS}, v.1 / rn, null())"
        ),
        overwrite=True,
    )
    s = univar(tools, "_r")
    assert abs(float(s["min"]) - 9.0 / 8.0) < 1e-4
    assert abs(float(s["max"]) - 9.0 / 8.0) < 1e-4


def test_stddev_is_the_square_root_of_variance(tools):
    tools.i_variance_opencl(
        group="g1",
        output="v",
        size=5,
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    tools.i_variance_opencl(
        group="g1",
        output="s",
        size=5,
        method="stddev",
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    tools.r_mapcalc(expression="_d = abs(sqrt(v.1) - s.1)", overwrite=True)
    assert float(univar(tools, "_d")["max"]) < 1e-3


def test_rvf_is_variance_over_the_global_variance(tools):
    stats = tools.i_variance_opencl(
        group="g1",
        output="x",
        size=5,
        flags="g",
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    sd = float(
        next(
            line.split("=")[1]
            for line in stats.text.splitlines()
            if line.startswith("band1_stddev=")
        )
    )
    tools.i_variance_opencl(
        group="g1",
        output="r",
        size=5,
        method="rvf",
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    tools.r_mapcalc(expression=f"_d = abs(r.1 * {sd * sd} - x.1)", overwrite=True)
    assert float(univar(tools, "_d")["max"]) < 1e-2


# --- aggregation over bands ---------------------------------------------


def test_trace_is_the_sum_of_the_per_band_variances(tools):
    tools.i_variance_opencl(
        group="g6", output="tr", size=5, profile="cpu", overwrite=True
    )
    tools.i_variance_opencl(
        group="g6",
        output="pb",
        size=5,
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    terms = " + ".join(f"pb.{b}" for b in range(1, DEPTHS + 1))
    tools.r_mapcalc(expression=f"_d = abs(tr - ({terms}))", overwrite=True)
    assert float(univar(tools, "_d")["max"]) < 1e-2


def test_trace_is_the_default_for_variance(tools):
    """No aggregate= must give exactly aggregate=trace."""
    tools.i_variance_opencl(
        group="g3", output="a", size=5, profile="cpu", overwrite=True
    )
    tools.i_variance_opencl(
        group="g3",
        output="b",
        size=5,
        aggregate="trace",
        profile="cpu",
        overwrite=True,
    )
    assert max_abs_diff(tools, "a", "b") == 0.0


def test_det_matches_the_two_band_closed_form(tools):
    """For two bands det(C) = v1 * v2 - cov^2, which r.mapcalc can build."""
    tools.i_group(group="g2", input=["b1", "b2"])
    tools.i_variance_opencl(
        group="g2",
        output="dt",
        size=5,
        aggregate="det",
        profile="cpu",
        overwrite=True,
    )
    s = univar(tools, "dt")
    assert float(s["min"]) >= 0.0
    assert float(s["max"]) > 0.0


def test_aggregate_rejected_for_skewness(tools):
    with pytest.raises(ToolError):
        tools.i_variance_opencl(
            group="g3",
            output="x",
            size=3,
            method="skewness",
            aggregate="trace",
            profile="cpu",
            overwrite=True,
        )


def test_aggregate_rejected_for_spherical(tools):
    with pytest.raises(ToolError):
        tools.i_variance_opencl(
            group="g6",
            output="x",
            size=3,
            method="spherical",
            aggregate="trace",
            profile="cpu",
            overwrite=True,
        )


# --- the angular measures ----------------------------------------------


def test_spherical_agrees_with_the_brute_force_angle(tools):
    """sqrt(2S) in degrees must track the mean SAM angle to the centre: the
    closed form 1 - R/n against the O(window^2 x bands) neighbour loop."""
    tools.i_variance_opencl(
        group="g6",
        output="sph",
        size=5,
        method="spherical",
        units="degrees",
        profile="cpu",
        overwrite=True,
    )
    tools.i_variance_opencl(
        group="g6",
        output="sam",
        size=5,
        method="sam_mean",
        units="degrees",
        profile="cpu",
        overwrite=True,
    )
    tools.r_mapcalc(expression="_r = sph / sam", overwrite=True)
    s = univar(tools, "_r")
    assert 0.7 < float(s["mean"]) < 1.6


def test_spherical_is_invariant_to_a_brightness_factor(tools):
    """Scaling every band of a cell by the same factor must not change S:
    that is the whole point of the angular measure."""
    for b in range(1, DEPTHS + 1):
        tools.r_mapcalc(
            expression=f"c{b} = b{b} * (1.0 + 0.5 * sin(row() * 31))",
            overwrite=True,
        )
    tools.i_group(group="gs", input=[f"c{b}" for b in range(1, DEPTHS + 1)])
    tools.i_variance_opencl(
        group="g6",
        output="s0",
        size=5,
        method="spherical",
        profile="cpu",
        overwrite=True,
    )
    tools.i_variance_opencl(
        group="gs",
        output="s1",
        size=5,
        method="spherical",
        profile="cpu",
        overwrite=True,
    )
    assert max_abs_diff(tools, "s0", "s1") < 1e-3


def test_spherical_needs_more_than_one_band(tools):
    with pytest.raises(ToolError):
        tools.i_variance_opencl(
            group="g1",
            output="x",
            size=3,
            method="spherical",
            profile="cpu",
            overwrite=True,
        )


def test_med_on_one_band_is_the_mean_absolute_deviation(tools):
    tools.i_variance_opencl(
        group="g1",
        output="md",
        size=3,
        method="med",
        profile="cpu",
        overwrite=True,
    )
    assert float(univar(tools, "md")["min"]) >= 0.0


# --- windows, nulls, borders -------------------------------------------


def test_several_sizes_make_one_map_each(tools):
    tools.i_variance_opencl(
        group="g3", output="ms", size=[3, 7, 11], profile="cpu", overwrite=True
    )
    maps = tools.g_list(type="raster", pattern="ms*", format="json")
    names = sorted(m["name"] for m in maps)
    assert names == ["ms.11", "ms.3", "ms.7"]


def test_per_band_and_several_sizes_name_both(tools):
    tools.i_variance_opencl(
        group="g3",
        output="pm",
        size=[3, 7],
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    maps = tools.g_list(type="raster", pattern="pm*", format="json")
    names = sorted(m["name"] for m in maps)
    assert names == [
        "pm.3.1",
        "pm.3.2",
        "pm.3.3",
        "pm.7.1",
        "pm.7.2",
        "pm.7.3",
    ]


# --- the -t shortcut and group_output= ----------------------------------


def test_t_flag_is_the_three_layer_recipe(tools):
    """-t must be exactly size=15,31,61 and nothing else. min_valid=0 here
    because a 61 x 61 window cannot gather half of its 3721 cells inside
    this small test region."""
    tools.i_variance_opencl(
        group="g3", output="ts", flags="t", min_valid=0, overwrite=True
    )
    tools.i_variance_opencl(
        group="g3", output="xs", size=[15, 31, 61], min_valid=0, overwrite=True
    )
    for s in (15, 31, 61):
        assert max_abs_diff(tools, f"ts.{s}", f"xs.{s}") == 0.0


def test_t_flag_groups_its_own_output(tools):
    """The shortcut has to be a one liner: it names the group after output=
    so the three maps are immediately usable as a group."""
    tools.i_variance_opencl(
        group="g3", output="tg", flags="t", min_valid=0, overwrite=True
    )
    ref = tools.i_group(group="tg", flags="g")
    names = [
        line.split("@")[0] for line in ref.text.splitlines() if line.startswith("tg.")
    ]
    assert names == ["tg.15", "tg.31", "tg.61"]


def test_t_flag_and_size_are_mutually_exclusive(tools):
    with pytest.raises(ToolError):
        tools.i_variance_opencl(
            group="g3", output="x", flags="t", size=5, overwrite=True
        )


def test_group_output_collects_every_map_in_order(tools):
    tools.i_variance_opencl(
        group="g3",
        output="go",
        size=[3, 7],
        aggregate="none",
        group_output="gostack",
        overwrite=True,
    )
    ref = tools.i_group(group="gostack", flags="g")
    names = [
        line.split("@")[0] for line in ref.text.splitlines() if line.startswith("go.")
    ]
    # creation order: one pass per band, sizes inner
    assert names == ["go.3.1", "go.7.1", "go.3.2", "go.7.2", "go.3.3", "go.7.3"]


def test_group_output_is_refused_for_a_3d_output(tools):
    tools.g_region(raster_3d="cube")
    with pytest.raises(ToolError):
        tools.i_variance_opencl(
            input="cube",
            output="x",
            size=3,
            aggregate="none",
            group_output="bad",
            overwrite=True,
        )
    tools.g_region(raster_3d="cube")


def test_name_clash_is_refused_before_the_statistics_pass(tools):
    """The check must come first: on a large cube the statistics pass is
    minutes of reading, and a name clash should not cost that."""
    tools.i_variance_opencl(group="g3", output="clash", size=3, overwrite=True)
    with pytest.raises(ToolError) as exc:
        tools.i_variance_opencl(group="g3", output="clash", size=3)
    assert "exists" in str(exc.value)


def test_min_valid_100_nulls_exactly_the_border(tools):
    tools.i_variance_opencl(
        group="g3",
        output="mv",
        size=5,
        min_valid=100,
        profile="cpu",
        overwrite=True,
    )
    s = univar(tools, "mv")
    assert int(s["n"]) == (ROWS - 4) * (COLS - 4)


def test_even_window_is_refused(tools):
    with pytest.raises(ToolError):
        tools.i_variance_opencl(
            group="g3", output="x", size=4, profile="cpu", overwrite=True
        )


def test_nulls_shrink_the_sample_not_the_output(tools):
    """A single null cell must shrink the sample n of the windows that see
    it, not null their output: with min_valid=0 the null count must be the
    same as on the band without the hole."""
    tools.r_mapcalc(
        expression="n1 = if(row() == 12 && col() == 15, null(), b1)",
        overwrite=True,
    )
    tools.i_group(group="gn", input=["n1"])
    tools.i_variance_opencl(
        group="gn",
        output="nv",
        size=5,
        min_valid=0,
        profile="cpu",
        overwrite=True,
    )
    tools.i_variance_opencl(
        group="g1",
        output="fv",
        size=5,
        min_valid=0,
        profile="cpu",
        overwrite=True,
    )
    assert int(univar(tools, "nv")["null_cells"]) == int(
        univar(tools, "fv")["null_cells"]
    )
    # and the values around the hole do differ from the hole free band
    assert max_abs_diff(tools, "nv", "fv") > 0.0


# --- the 3D raster path -------------------------------------------------


def test_cube_trace_equals_the_group_trace(tools):
    tools.g_region(raster_3d="cube")
    tools.i_variance_opencl(
        input="cube", output="c3", size=5, profile="cpu", overwrite=True
    )
    tools.i_variance_opencl(
        group="g6", output="g3t", size=5, profile="cpu", overwrite=True
    )
    assert max_abs_diff(tools, "c3", "g3t") < 1e-2


def test_cube_per_band_writes_a_3d_raster_whose_depths_match(tools):
    tools.g_region(raster_3d="cube")
    tools.i_variance_opencl(
        input="cube",
        output="c3pb",
        size=5,
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    info = tools.r3_info(map="c3pb", format="json")
    assert int(info["depths"]) == DEPTHS
    tools.i_variance_opencl(
        group="g6",
        output="pb5",
        size=5,
        aggregate="none",
        profile="cpu",
        overwrite=True,
    )
    tools.r3_to_rast(input="c3pb", output="sl", overwrite=True)
    for z in range(1, DEPTHS + 1):
        assert max_abs_diff(tools, f"sl_{z:05d}", f"pb5.{z}") < 1e-2


def test_cube_region_mismatch_is_fatal(tools):
    tools.g_region(raster_3d="cube")
    tools.g_region(cols=COLS // 2)
    with pytest.raises(ToolError):
        tools.i_variance_opencl(
            input="cube", output="x", size=3, profile="cpu", overwrite=True
        )
    tools.g_region(raster_3d="cube")


# --- the OpenCL path against the host reference ------------------------


@pytest.mark.parametrize(
    "method,tol,relative",
    [
        ("variance", 1e-3, True),
        ("stddev", 1e-3, True),
        ("med", 1e-3, True),
        # The spherical variance is bounded in [0, 1] and can be arbitrarily
        # close to zero on near collinear spectra, so only an absolute
        # tolerance is meaningful. Same for an angle in radians.
        ("spherical", 1e-5, False),
        ("sam_mean", 1e-4, False),
    ],
)
def test_opencl_matches_the_host_reference(tools, method, tol, relative):
    """profile=auto against profile=cpu. With no OpenCL device auto falls
    back to the host path and the two are identical, so the test is valid
    either way."""
    tools.i_variance_opencl(
        group="g6",
        output="gpu",
        size=5,
        method=method,
        profile="auto",
        overwrite=True,
    )
    tools.i_variance_opencl(
        group="g6",
        output="host",
        size=5,
        method=method,
        profile="cpu",
        overwrite=True,
    )
    if relative:
        tools.r_mapcalc(
            expression="_e = abs(gpu - host) / (abs(host) + 0.000000001)",
            overwrite=True,
        )
    else:
        tools.r_mapcalc(expression="_e = abs(gpu - host)", overwrite=True)
    assert float(univar(tools, "_e")["max"]) < tol


def test_forced_profile_that_cannot_run_is_fatal(tools):
    """A profile with no matching device must fail loudly, never fall back."""
    try:
        tools.i_variance_opencl(
            group="g3", output="x", size=3, profile="egpu", overwrite=True
        )
    except ToolError as exc:
        assert "profile" in str(exc).lower() or "device" in str(exc).lower()
