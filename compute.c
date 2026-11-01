/*
 * MODULE:    i.variance.opencl
 * AUTHOR(S): Yann Chemin
 * PURPOSE:   Host reference implementation of every measure, in double
 *            precision with exact integral images. profile=cpu runs this
 *            path, and the OpenCL kernels are validated against it.
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <grass/glocale.h>

#include "local.h"

#define IVO_NAN (0.0 / 0.0)

/* Summed area tables of 1, z, z^2, z^3, z^4 over the halo block, then one
 * four corner lookup per output cell and window size. The data are already
 * standardised by the global band mean and standard deviation, which keeps
 * every sum of order n and removes the cancellation that makes raw DN sums
 * of squares useless. Null cells contribute nothing, including to the count,
 * so the sample size n is the number of valid cells in the window. */
void ivo_host_box_moments(const float *band, int hrows, int hcols, int ncols,
                          int nrows, int rmax, int r, double *S)
{
    size_t w = (size_t)hcols + 1;
    size_t h = (size_t)hrows + 1;
    double *I;
    int k, i, j;
    size_t npix = (size_t)nrows * ncols;

    I = G_calloc(5 * w * h, sizeof(double));

    for (i = 0; i < hrows; i++) {
        for (j = 0; j < hcols; j++) {
            double v = band[(size_t)i * hcols + j];
            double p[5];

            if (isnan(v)) {
                p[0] = p[1] = p[2] = p[3] = p[4] = 0.0;
            }
            else {
                p[0] = 1.0;
                p[1] = v;
                p[2] = v * v;
                p[3] = p[2] * v;
                p[4] = p[2] * p[2];
            }
            for (k = 0; k < 5; k++) {
                double *Ik = I + (size_t)k * w * h;

                Ik[(size_t)(i + 1) * w + (j + 1)] =
                    p[k] + Ik[(size_t)i * w + (j + 1)] +
                    Ik[(size_t)(i + 1) * w + j] - Ik[(size_t)i * w + j];
            }
        }
    }

    for (k = 0; k < 5; k++) {
        const double *Ik = I + (size_t)k * w * h;
        double *Sk = S + (size_t)k * npix;

        for (i = 0; i < nrows; i++) {
            int r0 = i + rmax - r;
            int r1 = i + rmax + r + 1;

            for (j = 0; j < ncols; j++) {
                int c0 = j + rmax - r;
                int c1 = j + rmax + r + 1;

                Sk[(size_t)i * ncols + j] =
                    Ik[(size_t)r1 * w + c1] - Ik[(size_t)r0 * w + c1] -
                    Ik[(size_t)r1 * w + c0] + Ik[(size_t)r0 * w + c0];
            }
        }
    }
    G_free(I);
}

/* Box sum of a single plane, used for the valid cell count. */
void ivo_host_box_plane(const float *src, int hrows, int hcols, int ncols,
                        int nrows, int rmax, int r, double *out)
{
    size_t w = (size_t)hcols + 1;
    size_t h = (size_t)hrows + 1;
    double *I = G_calloc(w * h, sizeof(double));
    int i, j;

    for (i = 0; i < hrows; i++)
        for (j = 0; j < hcols; j++) {
            double v = src[(size_t)i * hcols + j];

            if (isnan(v))
                v = 0.0;
            I[(size_t)(i + 1) * w + (j + 1)] = v + I[(size_t)i * w + (j + 1)] +
                                               I[(size_t)(i + 1) * w + j] -
                                               I[(size_t)i * w + j];
        }

    for (i = 0; i < nrows; i++) {
        int r0 = i + rmax - r, r1 = i + rmax + r + 1;

        for (j = 0; j < ncols; j++) {
            int c0 = j + rmax - r, c1 = j + rmax + r + 1;

            out[(size_t)i * ncols + j] =
                I[(size_t)r1 * w + c1] - I[(size_t)r0 * w + c1] -
                I[(size_t)r1 * w + c0] + I[(size_t)r0 * w + c0];
        }
    }
    G_free(I);
}

/* Window sums to the requested measure. The central moments are formed from
 * the raw moments of the standardised values; variance is the ERDAS
 * Sum((x-M)^2)/(n-1), and skewness and kurtosis keep the ERDAS
 * normalisation, which is not the excess kurtosis. */
void ivo_host_finalize(const struct ivo_ctx *ctx, const double *S, int npix,
                       double mu, double sd, double min_count, int accumulate,
                       double *out)
{
    int i;
    const double *S0 = S, *S1 = S + npix, *S2 = S + 2 * (size_t)npix,
                 *S3 = S + 3 * (size_t)npix, *S4 = S + 4 * (size_t)npix;

    for (i = 0; i < npix; i++) {
        double n = S0[i], m1, mu3, mu4, var_z, var_x, v;

        if (n < min_count || n < 2.0) {
            out[i] = IVO_NAN;
            continue;
        }
        m1 = S1[i] / n;
        var_z = (S2[i] - S1[i] * S1[i] / n) / (n - 1.0);
        if (var_z < 0.0)
            var_z = 0.0;
        var_x = var_z * sd * sd;

        if (accumulate) {
            /* Trace of the local covariance matrix: the sum over bands of
             * the per band local variance, in the units of the data. */
            out[i] += var_x;
            continue;
        }

        switch (ctx->method) {
        case IVO_VARIANCE:
            v = var_x;
            break;
        case IVO_STDDEV:
            v = sqrt(var_x);
            break;
        case IVO_RVF:
            v = var_z; /* local variance over global variance */
            break;
        case IVO_CV: {
            double mean_x = mu + sd * m1;

            v = fabs(mean_x) > 0.0 ? sqrt(var_x) / mean_x : IVO_NAN;
            break;
        }
        case IVO_SKEWNESS:
            mu3 = S3[i] / n - 3.0 * m1 * S2[i] / n + 2.0 * m1 * m1 * m1;
            v = var_z > 0.0 ? n * mu3 / ((n - 1.0) * pow(var_z, 1.5)) : IVO_NAN;
            break;
        case IVO_KURTOSIS:
            mu4 = S4[i] / n - 4.0 * m1 * S3[i] / n + 6.0 * m1 * m1 * S2[i] / n -
                  3.0 * m1 * m1 * m1 * m1;
            v = var_z > 0.0 ? n * mu4 / ((n - 1.0) * var_z * var_z) : IVO_NAN;
            break;
        default:
            v = IVO_NAN;
            break;
        }
        out[i] = v;
    }
}

/* Turn an accumulated trace into the requested measure. */
void ivo_trace_finalize(const struct ivo_ctx *ctx, double *acc, int npix)
{
    int i;

    for (i = 0; i < npix; i++) {
        if (isnan(acc[i]))
            continue;
        switch (ctx->method) {
        case IVO_STDDEV:
            acc[i] = sqrt(acc[i]);
            break;
        case IVO_RVF:
            acc[i] /= ctx->in.total_global_var;
            break;
        default:
            break;
        }
    }
}

/* Spherical (SAM) variance S = 1 - R/n, with R the length of the resultant
 * of the unit spectra in the window. S equals the mean of (1 - cos theta)
 * over the window, theta being the SAM angle to the resultant direction, so
 * it is a variance in the SAM metric and needs only per band sums of the
 * unit vectors: one box sum per band, no neighbour loop. */
void ivo_host_spherical(const struct ivo_ctx *ctx, const struct ivo_tile *t,
                        int r, double *out)
{
    size_t npix = (size_t)t->nrows * t->ncols;
    size_t hpix = (size_t)t->hrows * t->hcols;
    double *cnt = G_malloc(npix * sizeof(double));
    double *box = G_malloc(npix * sizeof(double));
    double *acc = G_calloc(npix, sizeof(double));
    float *u = G_malloc(hpix * sizeof(float));
    double min_count = ctx->min_valid_frac * (2 * r + 1) * (2 * r + 1);
    int b;
    size_t i;

    if (min_count < 2.0)
        min_count = 2.0;

    ivo_host_box_plane(t->valid, t->hrows, t->hcols, t->ncols, t->nrows,
                       ctx->rmax, r, cnt);

    for (b = 0; b < ctx->in.nbands; b++) {
        const float *plane = t->data + (size_t)b * hpix;

        for (i = 0; i < hpix; i++)
            u[i] = t->valid[i] > 0.0f ? (float)(plane[i] / t->norm[i]) : 0.0f;
        ivo_host_box_plane(u, t->hrows, t->hcols, t->ncols, t->nrows, ctx->rmax,
                           r, box);
        for (i = 0; i < npix; i++)
            acc[i] += box[i] * box[i];
    }

    for (i = 0; i < npix; i++) {
        double n = cnt[i], S;

        if (n < min_count || n < 2.0) {
            out[i] = IVO_NAN;
            continue;
        }
        S = 1.0 - sqrt(acc[i]) / n;
        if (S < 0.0)
            S = 0.0;
        if (ctx->units_degrees)
            S = sqrt(2.0 * S) * 180.0 / M_PI;
        out[i] = S;
    }

    G_free(cnt);
    G_free(box);
    G_free(acc);
    G_free(u);
}

/* ERDAS mean Euclidean distance, Sum_ij sqrt(Sum_lambda (xc - xij)^2)/(n-1).
 * The square root couples the bands, so unlike the moments this cannot be
 * reduced to band sums: it costs O(window^2 x bands) per cell. */
void ivo_host_med(const struct ivo_ctx *ctx, const struct ivo_tile *t, int r,
                  double *out)
{
    size_t hpix = (size_t)t->hrows * t->hcols;
    double min_count = ctx->min_valid_frac * (2 * r + 1) * (2 * r + 1);
    int i, j, nb = ctx->in.nbands;

    if (min_count < 2.0)
        min_count = 2.0;

#pragma omp parallel for schedule(static) private(j) if (ctx->nprocs > 1)
    for (i = 0; i < t->nrows; i++) {
        for (j = 0; j < t->ncols; j++) {
            size_t ci = (size_t)(i + ctx->rmax) * t->hcols + (j + ctx->rmax);
            double sum = 0.0;
            long n = 0;
            int di, dj, b;

            if (t->valid[ci] == 0.0f) {
                out[(size_t)i * t->ncols + j] = IVO_NAN;
                continue;
            }
            for (di = -r; di <= r; di++) {
                for (dj = -r; dj <= r; dj++) {
                    size_t k = ci + (size_t)di * t->hcols + dj;
                    double d2 = 0.0;

                    if (t->valid[k] == 0.0f)
                        continue;
                    n++;
                    if (k == ci)
                        continue;
                    for (b = 0; b < nb; b++) {
                        double d = (double)t->data[(size_t)b * hpix + ci] -
                                   (double)t->data[(size_t)b * hpix + k];

                        d2 += d * d;
                    }
                    sum += sqrt(d2);
                }
            }
            out[(size_t)i * t->ncols + j] =
                (n >= min_count && n >= 2) ? sum / (double)(n - 1) : IVO_NAN;
        }
    }
}

/* Mean SAM angle between the window centre spectrum and its neighbours. */
void ivo_host_sam_mean(const struct ivo_ctx *ctx, const struct ivo_tile *t,
                       int r, double *out)
{
    size_t hpix = (size_t)t->hrows * t->hcols;
    double min_count = ctx->min_valid_frac * (2 * r + 1) * (2 * r + 1);
    int i, j, nb = ctx->in.nbands;

    if (min_count < 2.0)
        min_count = 2.0;

#pragma omp parallel for schedule(static) private(j) if (ctx->nprocs > 1)
    for (i = 0; i < t->nrows; i++) {
        for (j = 0; j < t->ncols; j++) {
            size_t ci = (size_t)(i + ctx->rmax) * t->hcols + (j + ctx->rmax);
            double sum = 0.0;
            long n = 0;
            int di, dj, b;

            if (t->valid[ci] == 0.0f) {
                out[(size_t)i * t->ncols + j] = IVO_NAN;
                continue;
            }
            for (di = -r; di <= r; di++) {
                for (dj = -r; dj <= r; dj++) {
                    size_t k = ci + (size_t)di * t->hcols + dj;
                    double dot = 0.0, c;

                    if (t->valid[k] == 0.0f)
                        continue;
                    n++;
                    if (k == ci)
                        continue;
                    for (b = 0; b < nb; b++)
                        dot += (double)t->data[(size_t)b * hpix + ci] *
                               (double)t->data[(size_t)b * hpix + k];
                    c = dot / ((double)t->norm[ci] * (double)t->norm[k]);
                    if (c > 1.0)
                        c = 1.0;
                    if (c < -1.0)
                        c = -1.0;
                    sum += acos(c);
                }
            }
            if (n >= min_count && n >= 2) {
                double v = sum / (double)(n - 1);

                out[(size_t)i * t->ncols + j] =
                    ctx->units_degrees ? v * 180.0 / M_PI : v;
            }
            else
                out[(size_t)i * t->ncols + j] = IVO_NAN;
        }
    }
}

/* Cholesky determinant of a symmetric positive definite matrix, in place.
 * Returns 0 if the matrix is not positive definite. */
static int chol_det(double *a, int p, double *det)
{
    int i, j, k;
    double logdet = 0.0;

    for (i = 0; i < p; i++) {
        for (j = 0; j <= i; j++) {
            double s = a[i * p + j];

            for (k = 0; k < j; k++)
                s -= a[i * p + k] * a[j * p + k];
            if (i == j) {
                if (!(s > 0.0))
                    return 0;
                a[i * p + i] = sqrt(s);
                logdet += 2.0 * log(a[i * p + i]);
            }
            else
                a[i * p + j] = s / a[j * p + j];
        }
    }
    *det = exp(logdet);
    return 1;
}

/* Generalized variance det(C) of the local covariance matrix. Needs
 * p(p+1)/2 cross products per window, which is why it is capped at a small
 * number of bands and always runs on the host. */
void ivo_host_det(const struct ivo_ctx *ctx, const struct ivo_tile *t, int r,
                  double *out)
{
    int nb = ctx->in.nbands;
    int npair = nb * (nb + 1) / 2;
    size_t npix = (size_t)t->nrows * t->ncols;
    size_t hpix = (size_t)t->hrows * t->hcols;
    double min_count = ctx->min_valid_frac * (2 * r + 1) * (2 * r + 1);
    double *cnt = G_malloc(npix * sizeof(double));
    double *sum = G_malloc((size_t)nb * npix * sizeof(double));
    double *cross = G_malloc((size_t)npair * npix * sizeof(double));
    float *prod = G_malloc(hpix * sizeof(float));
    int a, b, idx;
    size_t i;
    double scale = 1.0; /* det(C_x) = det(C_z) * prod(sd_b^2) */

    if (min_count < 2.0)
        min_count = 2.0;
    for (b = 0; b < nb; b++)
        scale *= ctx->in.stats[b].sd * ctx->in.stats[b].sd;

    ivo_host_box_plane(t->valid, t->hrows, t->hcols, t->ncols, t->nrows,
                       ctx->rmax, r, cnt);
    for (b = 0; b < nb; b++) {
        const float *pb = t->data + (size_t)b * hpix;

        for (i = 0; i < hpix; i++)
            prod[i] = t->valid[i] > 0.0f ? pb[i] : (float)IVO_NAN;
        ivo_host_box_plane(prod, t->hrows, t->hcols, t->ncols, t->nrows,
                           ctx->rmax, r, sum + (size_t)b * npix);
    }
    idx = 0;
    for (a = 0; a < nb; a++) {
        for (b = 0; b <= a; b++, idx++) {
            const float *pa = t->data + (size_t)a * hpix;
            const float *pb = t->data + (size_t)b * hpix;

            for (i = 0; i < hpix; i++)
                prod[i] = t->valid[i] > 0.0f ? pa[i] * pb[i] : (float)IVO_NAN;
            ivo_host_box_plane(prod, t->hrows, t->hcols, t->ncols, t->nrows,
                               ctx->rmax, r, cross + (size_t)idx * npix);
        }
    }

    for (i = 0; i < npix; i++) {
        double n = cnt[i], det;
        double C[IVO_DET_MAX_BAND * IVO_DET_MAX_BAND];

        if (n < min_count || n < nb + 1) {
            out[i] = IVO_NAN;
            continue;
        }
        idx = 0;
        for (a = 0; a < nb; a++)
            for (b = 0; b <= a; b++, idx++) {
                double c = (cross[(size_t)idx * npix + i] -
                            sum[(size_t)a * npix + i] *
                                sum[(size_t)b * npix + i] / n) /
                           (n - 1.0);

                C[a * nb + b] = c;
                C[b * nb + a] = c;
            }
        out[i] = chol_det(C, nb, &det) ? det * scale : IVO_NAN;
    }

    G_free(cnt);
    G_free(sum);
    G_free(cross);
    G_free(prod);
}
