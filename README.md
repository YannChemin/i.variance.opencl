# i.variance.opencl

Local (moving window) variance and related texture measures for a GRASS GIS
imagery group of any number of bands, or for a hyperspectral 3D raster.
OpenCL accelerated, with a device profile that adapts the compute path to
the hardware it finds.

The per band measures follow the ERDAS Field Guide definitions of variance,
skewness, kurtosis and mean Euclidean distance. On top of them the module
adds a **spherical (SAM) variance** in closed form, which is the measure
that actually scales to a cube with hundreds of bands.

## Quickest look

```sh
i.variance.opencl group=scene output=tex -t
```

`-t` is the ERDAS three layer recipe: `size=15,31,61`, plus an imagery
group named after `output=`. One line gives you `tex.15`, `tex.31`,
`tex.61` and the group `tex`, ready for `r.composite`, `i.pca` or a
classifier. It is both the fastest way to see what the module does on a new
scene and a sensible operational default.

## What lands on disk

Always GRASS raster maps (FCELL), never a file you have to parse. The count
and type depend on two things only: how many window sizes you asked for,
and whether the bands stay separate.

| invocation | outputs |
|---|---|
| `output=tex size=9` | one raster `tex` |
| `output=tex size=15,31,61` | three rasters `tex.15`, `tex.31`, `tex.61` |
| `output=tex -t` | the same three, plus the imagery group `tex` |
| `... aggregate=none` on a group | `tex.1 … tex.p`, one per band (times size) |
| `... aggregate=none` on a cube | one **3D raster** per size, same depths as the input |
| `... group_output=name` | any of the above, collected into one imagery group |

A 408 band cube with the default `aggregate=trace` gives you **one** map per
window size, not 408. That is the main design decision: the common case
collapses to a single interpretable layer.

## What the numbers mean

| method | units | reading |
|---|---|---|
| `variance` | data units squared (summed over bands with `trace`) | total local contrast, brightness dominated |
| `stddev` | data units | the same, back in radiance or reflectance units; this is what ERDAS outputs |
| `cv` | dimensionless | relative roughness; also the scene sigma that Lee, Sigma and Frost filters ask for |
| `rvf` | dimensionless | local variance over global variance, comparable across bands **and across scenes** |
| `skewness` | dimensionless | asymmetry; flags one sided outliers in the window |
| `kurtosis` | dimensionless, about 3 for normal | spikiness; flags impulse noise and bad detectors |
| `med` | data units | mean spectral distance from the centre cell to its neighbours |
| `spherical` | 0 to 1, or degrees | **spectral shape** heterogeneity, independent of brightness |
| `sam_mean` | radians or degrees | mean spectral angle to the centre cell |

The key pair is `variance`/`trace` against `spherical`. The first is
dominated by illumination: shading, BRDF, topography, exposure. The second
has that factor divided out. Two maps of the same scene, one saying where
brightness changes, the other where material changes.

## Where it earns its place

### 1. Picking pure cells before endmember extraction

`method=spherical` is low exactly where a neighbourhood is spectrally
homogeneous, a pure surface, and high at mixing boundaries. Thresholding it
gives a purity mask to restrict NFINDR or PPI to, instead of letting the
algorithm pick endmembers out of mixed cells:

```sh
i.variance.opencl input=<cube> output=purity size=5 method=spherical \
    units=degrees
r.mapcalc "pure = if(purity < 1.5, 1, null())"   # within 1.5 deg over 5x5
```

The same logic applies to building a spectral library: sample where
`spherical` is low and the spectra actually represent one surface. It is
also the right screen for picking stable dark dense vegetation cells for a
visibility inversion.

### 2. Finding the right window size, and checking the GSD

`method=rvf` over a size sweep traces the Woodcock and Strahler local
variance curve. The peak is the dominant object size in the scene, which
tells you directly whether the resolution is resolving crop rows, plant
crowns or soil clods, and what window any later spatial operation should
use:

```sh
for s in 3 5 9 15 23 31 45 61 ; do
    i.variance.opencl group=<g> output=rvf method=rvf size=$s --o
    echo -n "$s "; r.univar -g map=rvf | grep '^mean='
done
```

Peak window times cell size is the object size in ground units. `rvf` is
dimensionless, so the curve is comparable between flights and sensors.

### 3. Separating material texture from illumination texture

```sh
i.variance.opencl input=<cube> output=bright size=9                   # trace
i.variance.opencl input=<cube> output=shape  size=9 method=spherical
```

High `bright` with low `shape` is one material under varying illumination:
shading, BRDF, a slope. Low `bright` with high `shape` is a material
boundary at constant brightness. That distinction is hard to get any other
way, and it is directly diagnostic for BRDF correction residuals.

### 4. An extra layer for classification

The original ERDAS argument, and it still holds: a texture layer added to
the spectral bands separates classes that share a mean spectrum but differ
in sub-cell structure, a mown field from an unmown one, bare soil from a
sparse canopy. `aggregate=trace` or `spherical` gives one layer to append
rather than 408, and `-t` gives the three layer stack and its group in one
call.

### 5. Per band QA across hundreds of bands

`aggregate=none` with a small window gives a per band noise field: detector
striping shows as column structured variance, dead or hot detectors as
isolated spikes, and `kurtosis` flags impulse noise specifically. The `-g`
flag alone gives per band mean, standard deviation, min, max and valid count
for every band in one streaming pass, a fast screen for bad bands,
saturation and the water vapour regions before committing to a correction.

**On the status of these five:** the formulas, the units and the measured
costs below are verified, and the test suite includes NumPy reference
implementations checked cell by cell on real 408 band spectra. The
applications are well grounded in what the measures are, but they have not
been validated against ground truth. The purity threshold above, 1.5 degrees
over 5 x 5, is a starting point to calibrate, not a measured number.

## Positioning against what is already there

`r.texture` computes Haralick GLCM measures on a single quantised band, a
different family, and single band only. `r.neighbors` works one band at a
time with a population variance (divided by *n*, where this module divides
by *n - 1* as ERDAS specifies, hence an exact 9/8 ratio at 3 x 3). Neither
has a multivariate path, so on a cube you would run them 408 times and then
decide what to do with 408 maps. The point here is that `trace` and
`spherical` answer the question in one map, and `spherical` is the only
measure that is both genuinely multivariate and cheap enough to run at a
61 x 61 window over hundreds of bands.

## Why a spherical variance

Of the four ERDAS texture measures only mean Euclidean distance is written
for a multispectral image; variance, skewness and kurtosis are per band. For
a group with many bands the module therefore offers:

- `aggregate=trace` (the default) - the trace of the local covariance
  matrix, the sum over bands of the per band local variance. One map
  whatever the band count, at the cost of the per band pass.
- `method=spherical` - reduce every spectrum to a unit vector
  `u = x / ||x||`, take `R = ||sum(u)||` over the window and report

  ```
  S = 1 - R / n = mean(1 - cos theta)
  ```

  with `theta` the SAM angle to the window resultant. It is a variance in
  the spectral angle metric, and because `R` needs only the per band sums of
  the unit vectors it costs **O(bands) per cell, independent of the window
  size**: about 400 operations per cell against 1.5 million for the brute
  force angle loop at 61 x 61 over 400 bands.

  It is illumination invariant, it averages per band noise down by roughly
  the square root of the band count, and it is bounded and dimensionless.

The brute force form stays available as `method=sam_mean` so the closed form
can be validated against it; the test suite does exactly that.

## Methods

| method | measure | bands | cost per cell |
|---|---|---|---|
| `variance` | ERDAS `sum((x-M)^2)/(n-1)` | per band | O(window width) |
| `stddev` | its square root, what ERDAS outputs | per band | O(window width) |
| `cv` | coefficient of variation | per band | O(window width) |
| `rvf` | local variance / global variance | per band | O(window width) |
| `skewness` | ERDAS 3rd order | per band | O(window width) |
| `kurtosis` | ERDAS 4th order, not excess | per band | O(window width) |
| `med` | ERDAS mean Euclidean distance | all | O(window^2 x bands) |
| `spherical` | spherical (SAM) variance `1 - R/n` | all | O(bands) |
| `sam_mean` | mean SAM angle to the centre | all | O(window^2 x bands) |

`aggregate=none|trace|det` collapses a per band measure over the bands.
`aggregate=det` is the generalized variance, capped at 16 bands.

## Measured cost

480000 cells, 60 bands, Intel Iris Xe, mains power, kernel time only:

| method | 15 x 15 | 31 x 31 | 61 x 61 |
|---|---|---|---|
| `spherical` | 0.052 s | 0.072 s | 0.147 s |
| `variance` `aggregate=trace` | | | 0.152 s |
| `sam_mean` | 0.376 s | 1.962 s | 9.93 s |
| `med` | | | 9.69 s |

The vertical sliding pass is flat across all three sizes, which is the O(1)
in the window height; at 61 x 61 the closed form spherical variance is about
68 times faster than measuring the same quantity cell by cell. Asking for
three sizes in one call cost 3.60 s of wall clock against 3.17 s for one.

`precision=fp16` halves the transferred bytes as intended, 71.1 against
134.2 MB, and the kernels get about 14 percent faster, but the host side
conversion to half costs more than the transfer saves on an integrated GPU.
Measure before using it.

## Numerical notes

- The moment measures standardise each band by its global mean and standard
  deviation before the window pass. This is not cosmetic: the raw
  `sum(x^2) - sum(x)^2/n` of DN sized values loses most of its significant
  digits to cancellation in single precision.
- Window sums are separable: a horizontal pass of `w` additions per cell
  feeds a vertical sliding pass at O(1), so the cost does not grow with the
  window height and a 61 x 61 window is affordable. The host path uses exact
  summed area tables in double precision instead and is the reference.
- A null cell contributes nothing, not even to the count, so `n` is the
  number of valid cells and the `n - 1` denominator follows it. The
  multivariate measures require a complete spectrum, because an angle over a
  different band subset is not comparable with its neighbours.
- Measures defined over the window still produce a value at a cell whose own
  value is null, from the valid cells around it, as `r.neighbors` does.
  `med` and `sam_mean` are defined relative to the centre spectrum, so there
  they are null.

## Device adaptation

`profile=auto` prefers a discrete GPU, then an integrated one, and never
picks a CPU OpenCL device, because the host reference path beats GPU shaped
kernels on a CPU runtime. The chosen device and the reason are printed with
`--verbose`, and a forced profile that cannot run is a fatal error, never a
silent fallback.

- `cpu` runs the exact double precision host path with OpenMP.
- `igpu` maps buffers instead of copying, but lets the driver place them.
- `dgpu` copies and keeps the tile resident across every window size.
- `egpu` behaves like `dgpu` and maximises the tile to minimise the number
  of transfers. Overlapping transfers with compute on a second queue is not
  implemented yet.

## Build

```sh
ln -s $HOME/dev/i.variance.opencl \
      $HOME/dev/grass-addons/src/imagery/i.variance.opencl
make -C $HOME/dev/grass-addons/src/imagery/i.variance.opencl \
     MODULE_TOPDIR=$HOME/dev/grass
```

Needs an OpenCL ICD (`-lOpenCL`) and OpenMP. `kernels.h` is the committed C
string form of `kernels.cl`, so the binary carries its kernels and needs no
runtime lookup; regenerate it with `./gen_kernels.sh` (or `make kernels`)
after editing `kernels.cl`, and commit both.

## Tests

```sh
grass --tmp-project XY --exec python3 -m pytest tests -q      # 88 tests
```

`i_variance_opencl_test.py` (32 tests) runs on synthetic rasters: the ERDAS
formulas against `r.neighbors`, the trace against the sum of the per band
variances, the spherical closed form against the brute force angle loop, the
illumination invariance of the angular measures, null and border handling,
the `-t` shortcut and `group_output=`, the 3D raster path depth by depth, and
the OpenCL path against the exact double precision host path.

`i_variance_opencl_realpixels_test.py` (56 tests) runs every option on real
hyperspectral cells, 768 spectra of 408 bands: every `method`, every
`aggregate`, `normalize`, `units`, `min_valid`, `min_norm`, multi `size`,
`memory` tiling seams in rows and columns, `nprocs`, `subgroup`, `-g`,
`profile`, `precision`, both input paths, and four independent NumPy
reference implementations (variance, med, sam_mean, spherical) checked cell
by cell. It also pins the invariances only real spectra can exercise: `rvf`
and `cv` under a band gain, skewness and kurtosis under an affine change,
and `spherical` under a per cell brightness factor.

### Test data policy

The real pixel suite needs a local sample that **is not committed**.
Generate it from a hyperspectral 3D raster you have:

```sh
python3 tests/make_sample_fixture.py --project <gisdbase>/<project> \
    --raster3d <map>
```

The file carries no coordinates, CRS, extent, resolution, time, wavelength
table, sensor or project name, the rows are shuffled, and near duplicate
spectra are removed. It is still **not anonymised**: a 408 band spectrum is a
high dimensional fingerprint, and anyone holding the source cube can match
every sample back to its cell. `.gitignore` keeps it out of version control
and it inherits the licence and confidentiality of the source raster. Without
it the real pixel suite skips with a message; the synthetic suite always runs.

## Profiling

```sh
I_VARIANCE_OPENCL_PROFILE=1 i.variance.opencl ... --verbose
```

prints per kernel call counts and times and the achieved transfer bandwidth,
timed with `clFinish` and the wall clock because event timestamps are wrong
on some drivers. `I_VARIANCE_OPENCL_KERNELS=/path/kernels.cl` loads kernels
from a file instead of the copy compiled into the binary.

## References

ERDAS Field Guide, fifth edition, chapter 5 (Enhancement: Texture, Radar
Imagery Enhancement) and appendix A (Math Topics: Statistics); Irons and
Petersen 1981; Blom et al. 1982; Woodcock and Strahler 1987; Mardia and Jupp
2000; Fisher, Lewis and Embleton 1987; Kruse et al. 1993; Lee 1981. Full
citations in the module manual.

## Licence

Unlicense (public domain). See `LICENSE`.
