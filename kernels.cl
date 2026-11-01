/* i.variance.opencl device kernels.
 * SPDX-License-Identifier: Unlicense
 *
 * Window sums are separable: a horizontal pass that sums w cells per output
 * cell (coalesced, cache friendly) feeds a vertical pass that slides over h
 * rows at O(1) per cell. Cost is therefore independent of the window height
 * and linear in its width, which is what makes a 61x61 window affordable.
 * Null cells are NaN in the input and contribute nothing, not even to the
 * count, so n is the number of valid cells in the window.
 */

#ifdef IVO_FP16
#define IVO_LOAD(p, i) vload_half((i), (p))
typedef __global const half *ivo_band_ptr;
#else
#define IVO_LOAD(p, i) ((p)[(i)])
typedef __global const float *ivo_band_ptr;
#endif

/* Horizontal sums of 1, z, z^2, z^3, z^4 for one band plane.
 * ph layout: [plane][hrows][ncols], 5 planes. */
__kernel void box_h_moments(__global const float *band, __global float *ph,
                            const int hrows, const int hcols, const int ncols,
                            const int rmax, const int r)
{
    const int j = get_global_id(0);
    const int hr = get_global_id(1);

    if (j >= ncols || hr >= hrows)
        return;

    const int c0 = j + rmax - r;
    const __global float *row = band + (size_t)hr * hcols;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;

    for (int c = c0; c <= c0 + 2 * r; c++) {
        const float v = row[c];

        if (isnan(v))
            continue;
        const float v2 = v * v;

        s0 += 1.0f;
        s1 += v;
        s2 += v2;
        s3 += v2 * v;
        s4 += v2 * v2;
    }

    const size_t stride = (size_t)hrows * ncols;
    const size_t o = (size_t)hr * ncols + j;

    ph[o] = s0;
    ph[o + stride] = s1;
    ph[o + 2 * stride] = s2;
    ph[o + 3 * stride] = s3;
    ph[o + 4 * stride] = s4;
}

/* Horizontal sums of a plain plane (NaN counts as zero), for the valid cell
 * count and for pre-divided data. */
__kernel void box_h_plane(__global const float *src, __global float *ph,
                          const int hrows, const int hcols, const int ncols,
                          const int rmax, const int r, const int nplanes)
{
    const int j = get_global_id(0);
    const int hr = get_global_id(1);
    const int p = get_global_id(2);

    if (j >= ncols || hr >= hrows || p >= nplanes)
        return;

    const __global float *row =
        src + (size_t)p * hrows * hcols + (size_t)hr * hcols;
    const int c0 = j + rmax - r;
    float s = 0.0f;

    for (int c = c0; c <= c0 + 2 * r; c++) {
        const float v = row[c];

        if (!isnan(v))
            s += v;
    }
    ph[(size_t)p * hrows * ncols + (size_t)hr * ncols + j] = s;
}

/* Horizontal sums of the unit vectors u = x / ||x||, one plane per band of
 * the chunk. Cells without a complete spectrum contribute zero. */
__kernel void box_h_unit(ivo_band_ptr bands, __global const float *norm,
                         __global const float *valid, __global float *ph,
                         const int hrows, const int hcols, const int ncols,
                         const int rmax, const int r, const int nbands)
{
    const int j = get_global_id(0);
    const int hr = get_global_id(1);
    const int b = get_global_id(2);

    if (j >= ncols || hr >= hrows || b >= nbands)
        return;

    const size_t hpix = (size_t)hrows * hcols;
    const size_t rowo = (size_t)hr * hcols;
    const int c0 = j + rmax - r;
    float s = 0.0f;

    for (int c = c0; c <= c0 + 2 * r; c++) {
        if (valid[rowo + c] == 0.0f)
            continue;
        s += IVO_LOAD(bands, (size_t)b * hpix + rowo + c) / norm[rowo + c];
    }
    ph[(size_t)b * hrows * ncols + (size_t)hr * ncols + j] = s;
}

/* Vertical sliding sum over nplanes planes. One work item per column and
 * plane; a work group spans consecutive columns, so each row it touches is
 * read coalesced. */
__kernel void box_v(__global const float *ph, __global float *out,
                    const int hrows, const int ncols, const int nrows,
                    const int rmax, const int r, const int nplanes)
{
    const int j = get_global_id(0);
    const int p = get_global_id(1);

    if (j >= ncols || p >= nplanes)
        return;

    const __global float *src = ph + (size_t)p * hrows * ncols;
    __global float *dst = out + (size_t)p * nrows * ncols;
    const int top = rmax - r;
    float s = 0.0f;

    for (int hr = top; hr <= top + 2 * r; hr++)
        s += src[(size_t)hr * ncols + j];
    dst[j] = s;

    for (int i = 1; i < nrows; i++) {
        s -= src[(size_t)(top + i - 1) * ncols + j];
        s += src[(size_t)(top + i + 2 * r) * ncols + j];
        dst[(size_t)i * ncols + j] = s;
    }
}

/* Window sums to the requested measure. Must stay in step with
 * ivo_host_finalize() in compute.c, which is the reference. */
__kernel void finalize_moments(__global const float *S, __global float *out,
                               const int npix, const int method,
                               const float mu, const float sd,
                               const float min_count, const int accumulate)
{
    const int i = get_global_id(0);

    if (i >= npix)
        return;

    const float n = S[i];

    if (n < min_count || n < 2.0f) {
        out[i] = NAN;
        return;
    }

    const float S1 = S[i + npix];
    const float S2 = S[i + 2 * npix];
    const float S3 = S[i + 3 * npix];
    const float S4 = S[i + 4 * npix];
    const float m1 = S1 / n;
    float var_z = (S2 - S1 * S1 / n) / (n - 1.0f);

    if (var_z < 0.0f)
        var_z = 0.0f;
    const float var_x = var_z * sd * sd;

    if (accumulate) {
        out[i] += var_x;
        return;
    }

    float v = NAN;

    switch (method) {
    case 0: /* variance */
        v = var_x;
        break;
    case 1: /* stddev */
        v = sqrt(var_x);
        break;
    case 2: { /* cv */
        const float mean_x = mu + sd * m1;

        v = fabs(mean_x) > 0.0f ? sqrt(var_x) / mean_x : NAN;
        break;
    }
    case 3: /* rvf */
        v = var_z;
        break;
    case 4: { /* skewness */
        const float mu3 = S3 / n - 3.0f * m1 * S2 / n + 2.0f * m1 * m1 * m1;

        v = var_z > 0.0f ? n * mu3 / ((n - 1.0f) * pow(var_z, 1.5f)) : NAN;
        break;
    }
    case 5: { /* kurtosis */
        const float mu4 = S4 / n - 4.0f * m1 * S3 / n +
                          6.0f * m1 * m1 * S2 / n - 3.0f * m1 * m1 * m1 * m1;

        v = var_z > 0.0f ? n * mu4 / ((n - 1.0f) * var_z * var_z) : NAN;
        break;
    }
    default:
        break;
    }
    out[i] = v;
}

/* acc += sum over the chunk bands of (window sum of u)^2. Accumulating the
 * squared band sums is what keeps the resultant length computable one band
 * chunk at a time, so device memory does not grow with the band count. */
__kernel void sph_accum(__global const float *boxu, __global float *acc,
                        const int npix, const int nbands)
{
    const int i = get_global_id(0);

    if (i >= npix)
        return;

    float s = 0.0f;

    for (int b = 0; b < nbands; b++) {
        const float v = boxu[(size_t)b * npix + i];

        s += v * v;
    }
    acc[i] += s;
}

/* S = 1 - R/n, optionally reported as the root mean square SAM angle
 * sqrt(2S) in degrees. */
__kernel void sph_final(__global const float *acc, __global const float *cnt,
                        __global float *out, const int npix,
                        const float min_count, const int degrees)
{
    const int i = get_global_id(0);

    if (i >= npix)
        return;

    const float n = cnt[i];

    if (n < min_count || n < 2.0f) {
        out[i] = NAN;
        return;
    }

    float S = 1.0f - sqrt(acc[i]) / n;

    if (S < 0.0f)
        S = 0.0f;
    out[i] = degrees ? sqrt(2.0f * S) * 57.29577951308232f : S;
}

/* ERDAS mean Euclidean distance. O(window^2 x bands) per cell: the square
 * root over the band sum cannot be separated, so every neighbour is visited
 * with the whole spectrum resident. */
__kernel void med(ivo_band_ptr bands, __global const float *valid,
                  __global float *out, const int hrows, const int hcols,
                  const int ncols, const int nrows, const int rmax,
                  const int r, const int nbands, const float min_count)
{
    const int j = get_global_id(0);
    const int i = get_global_id(1);

    if (j >= ncols || i >= nrows)
        return;

    const size_t hpix = (size_t)hrows * hcols;
    const size_t ci = (size_t)(i + rmax) * hcols + (j + rmax);
    const size_t o = (size_t)i * ncols + j;

    if (valid[ci] == 0.0f) {
        out[o] = NAN;
        return;
    }

    float sum = 0.0f;
    int n = 0;

    for (int di = -r; di <= r; di++) {
        for (int dj = -r; dj <= r; dj++) {
            const size_t k = ci + (size_t)di * hcols + dj;

            if (valid[k] == 0.0f)
                continue;
            n++;
            if (k == ci)
                continue;

            float d2 = 0.0f;

            for (int b = 0; b < nbands; b++) {
                const float d = IVO_LOAD(bands, (size_t)b * hpix + ci) -
                                IVO_LOAD(bands, (size_t)b * hpix + k);

                d2 += d * d;
            }
            sum += sqrt(d2);
        }
    }
    out[o] = (n >= min_count && n >= 2) ? sum / (float)(n - 1) : NAN;
}

/* Mean SAM angle to the window centre. */
__kernel void sam_mean(ivo_band_ptr bands, __global const float *norm,
                       __global const float *valid, __global float *out,
                       const int hrows, const int hcols, const int ncols,
                       const int nrows, const int rmax, const int r,
                       const int nbands, const float min_count,
                       const int degrees)
{
    const int j = get_global_id(0);
    const int i = get_global_id(1);

    if (j >= ncols || i >= nrows)
        return;

    const size_t hpix = (size_t)hrows * hcols;
    const size_t ci = (size_t)(i + rmax) * hcols + (j + rmax);
    const size_t o = (size_t)i * ncols + j;

    if (valid[ci] == 0.0f) {
        out[o] = NAN;
        return;
    }

    float sum = 0.0f;
    int n = 0;

    for (int di = -r; di <= r; di++) {
        for (int dj = -r; dj <= r; dj++) {
            const size_t k = ci + (size_t)di * hcols + dj;

            if (valid[k] == 0.0f)
                continue;
            n++;
            if (k == ci)
                continue;

            float dot = 0.0f;

            for (int b = 0; b < nbands; b++)
                dot += IVO_LOAD(bands, (size_t)b * hpix + ci) *
                       IVO_LOAD(bands, (size_t)b * hpix + k);

            float c = dot / (norm[ci] * norm[k]);

            c = clamp(c, -1.0f, 1.0f);
            sum += acos(c);
        }
    }
    if (n >= min_count && n >= 2) {
        const float v = sum / (float)(n - 1);

        out[o] = degrees ? v * 57.29577951308232f : v;
    }
    else
        out[o] = NAN;
}
