# Local test data

`hyperspectral_sample.npz` is generated on this machine by
`../make_sample_fixture.py` from a 3D raster the operator names on the
command line. **It is not committed and must not be**: it holds real
radiance values, and a spectral sample is a high dimensional fingerprint
that anyone holding the source cube can match back to its cells by nearest
neighbour search. Stripping the coordinates stops a stranger locating the
cells; it does not de-identify the sample against the owner of the source
data. Treat the file as a derived product of whatever project the source
belongs to, with that project's licence and confidentiality.

`.gitignore` excludes `*.npz` here. The real pixel tests skip with a
message when the file is absent.
