/*
 * MODULE:    i.variance.opencl
 * AUTHOR(S): Yann Chemin
 * PURPOSE:   Input abstraction over an imagery group and a 3D raster, global
 *            per band statistics, and tile reading.
 * SPDX-License-Identifier: Unlicense
 *
 * Progress is reported through G_percent(), which MetaMonitor
 * (https://github.com/YannChemin/MetaMonitor) picks up from its GRASS shim.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <grass/glocale.h>

#include "local.h"

/* Read nrows rows of one depth of the 3D raster into a float buffer, in the
 * map's own cell coordinates. Rast3d_get_block() works in native map
 * coordinates, which is why the module insists the 3D region matches the map.
 * Layout: buf[y * ncols + x]. */
static void read3d_block(struct ivo_ctx *ctx, int c0, int r0, int z, int ncols,
                         int nrows, float *buf)
{
    Rast3d_get_block(ctx->in.map3d, c0, r0, z, ncols, nrows, 1, buf,
                     FCELL_TYPE);
}

void ivo_input_open(struct ivo_ctx *ctx, const char *group,
                    const char *subgroup, const char *input3d)
{
    int b;

    if (input3d != NULL) {
        RASTER3D_Region cur, mapreg;
        struct Cell_head reg2d;
        const char *mapset;

        ctx->in.is3d = 1;
        Rast3d_init_defaults();
        mapset = G_find_raster3d(input3d, "");
        if (mapset == NULL)
            G_fatal_error(_("3D raster map <%s> not found"), input3d);

        if (!Rast3d_read_region_map(input3d, mapset, &mapreg))
            G_fatal_error(_("Unable to read the region of 3D raster map <%s>"),
                          input3d);
        Rast3d_get_window(&cur);

        /* Bulk block reads bypass window resampling, so a region that does
         * not match the map would silently shift the result. */
        if (cur.rows != mapreg.rows || cur.cols != mapreg.cols ||
            cur.depths != mapreg.depths ||
            fabs(cur.north - mapreg.north) > 1e-9 ||
            fabs(cur.west - mapreg.west) > 1e-9)
            G_fatal_error(
                _("The current 3D region does not match 3D raster map <%s> "
                  "(region %dx%dx%d, map %dx%dx%d). This module reads the cube "
                  "in its own cell grid; run: g.region raster_3d=%s"),
                input3d, cur.rows, cur.cols, cur.depths, mapreg.rows,
                mapreg.cols, mapreg.depths, input3d);

        ctx->in.map3d = Rast3d_open_cell_old(input3d, mapset, &mapreg,
                                             RASTER3D_TILE_SAME_AS_FILE,
                                             RASTER3D_USE_CACHE_DEFAULT);
        if (ctx->in.map3d == NULL)
            G_fatal_error(_("Unable to open 3D raster map <%s>"), input3d);
        Rast3d_region_copy(&ctx->in.reg3d, &mapreg);

        ctx->in.rows = mapreg.rows;
        ctx->in.cols = mapreg.cols;
        ctx->in.nbands = mapreg.depths;

        Rast3d_extract2d_region(&mapreg, &reg2d);
        if (reg2d.rows != Rast_window_rows() ||
            reg2d.cols != Rast_window_cols())
            G_fatal_error(_("The 2D region (%dx%d) does not match the 2D part "
                            "of 3D raster map <%s> (%dx%d); run: "
                            "g.region raster_3d=%s"),
                          Rast_window_rows(), Rast_window_cols(), input3d,
                          reg2d.rows, reg2d.cols, input3d);

        ctx->in.bandname = G_malloc(ctx->in.nbands * sizeof(char *));
        for (b = 0; b < ctx->in.nbands; b++)
            G_asprintf(&ctx->in.bandname[b], "depth%d", b + 1);
    }
    else {
        if (subgroup != NULL) {
            if (!I_get_subgroup_ref(group, subgroup, &ctx->in.ref))
                G_fatal_error(_("Subgroup <%s> of group <%s> not found"),
                              subgroup, group);
        }
        else {
            if (!I_get_group_ref(group, &ctx->in.ref))
                G_fatal_error(_("Group <%s> not found"), group);
        }
        ctx->in.nbands = ctx->in.ref.nfiles;
        if (ctx->in.nbands < 1)
            G_fatal_error(_("Group <%s> contains no raster maps"), group);

        ctx->in.rows = Rast_window_rows();
        ctx->in.cols = Rast_window_cols();
        ctx->in.fd = G_malloc(ctx->in.nbands * sizeof(int));
        ctx->in.bandname = G_malloc(ctx->in.nbands * sizeof(char *));
        for (b = 0; b < ctx->in.nbands; b++) {
            ctx->in.fd[b] = Rast_open_old(ctx->in.ref.file[b].name,
                                          ctx->in.ref.file[b].mapset);
            ctx->in.bandname[b] = G_store(ctx->in.ref.file[b].name);
        }
    }

    G_verbose_message(_("Input: %d band(s), %d rows, %d columns"),
                      ctx->in.nbands, ctx->in.rows, ctx->in.cols);
}

/* One streaming pass for the per band mean and standard deviation. The moment
 * path standardises every band by these before building the window sums: the
 * raw sums of squares of DN sized values lose far too much to cancellation in
 * single precision, and the standardised form also makes rvf fall out
 * directly. */
void ivo_input_stats(struct ivo_ctx *ctx)
{
    int b, row, col;
    double *mean, *m2;
    long *n;

    ctx->in.stats = G_malloc(ctx->in.nbands * sizeof(struct ivo_band_stats));
    mean = G_calloc(ctx->in.nbands, sizeof(double));
    m2 = G_calloc(ctx->in.nbands, sizeof(double));
    n = G_calloc(ctx->in.nbands, sizeof(long));

    for (b = 0; b < ctx->in.nbands; b++) {
        ctx->in.stats[b].min = 1.0 / 0.0;
        ctx->in.stats[b].max = -1.0 / 0.0;
    }

    G_message(_("Computing global per band statistics..."));
    if (ctx->in.is3d) {
        float *buf = G_malloc((size_t)ctx->in.cols * sizeof(float));

        for (b = 0; b < ctx->in.nbands; b++) {
            for (row = 0; row < ctx->in.rows; row++) {
                read3d_block(ctx, 0, row, b, ctx->in.cols, 1, buf);
                for (col = 0; col < ctx->in.cols; col++) {
                    double v = buf[col], d;

                    if (Rast3d_is_null_value_num(&buf[col], FCELL_TYPE))
                        continue;
                    n[b]++;
                    d = v - mean[b];
                    mean[b] += d / (double)n[b];
                    m2[b] += d * (v - mean[b]);
                    if (v < ctx->in.stats[b].min)
                        ctx->in.stats[b].min = v;
                    if (v > ctx->in.stats[b].max)
                        ctx->in.stats[b].max = v;
                }
            }
            G_percent(b + 1, ctx->in.nbands, 2);
        }
        G_free(buf);
    }
    else {
        DCELL *buf = Rast_allocate_d_buf();

        for (b = 0; b < ctx->in.nbands; b++) {
            for (row = 0; row < ctx->in.rows; row++) {
                Rast_get_d_row(ctx->in.fd[b], buf, row);
                for (col = 0; col < ctx->in.cols; col++) {
                    double v = buf[col], d;

                    if (Rast_is_d_null_value(&buf[col]))
                        continue;
                    n[b]++;
                    d = v - mean[b];
                    mean[b] += d / (double)n[b];
                    m2[b] += d * (v - mean[b]);
                    if (v < ctx->in.stats[b].min)
                        ctx->in.stats[b].min = v;
                    if (v > ctx->in.stats[b].max)
                        ctx->in.stats[b].max = v;
                }
            }
            G_percent(b + 1, ctx->in.nbands, 2);
        }
        G_free(buf);
    }

    ctx->in.total_global_var = 0.0;
    for (b = 0; b < ctx->in.nbands; b++) {
        ctx->in.stats[b].count = n[b];
        ctx->in.stats[b].mean = mean[b];
        if (n[b] < 2)
            G_fatal_error(_("Band <%s> has %ld non-null cells in the current "
                            "region; at least 2 are needed"),
                          ctx->in.bandname[b], n[b]);
        ctx->in.stats[b].sd = sqrt(m2[b] / (double)(n[b] - 1));
        if (!(ctx->in.stats[b].sd > 0.0))
            G_fatal_error(_("Band <%s> is constant over the region, its local "
                            "variance is zero everywhere"),
                          ctx->in.bandname[b]);
        ctx->in.total_global_var += ctx->in.stats[b].sd * ctx->in.stats[b].sd;
        G_verbose_message(_("Band <%s>: mean %.8g, sd %.8g, n %ld"),
                          ctx->in.bandname[b], ctx->in.stats[b].mean,
                          ctx->in.stats[b].sd, n[b]);
    }

    G_free(mean);
    G_free(m2);
    G_free(n);
}

void ivo_input_close(struct ivo_ctx *ctx)
{
    int b;

    if (ctx->in.is3d) {
        if (ctx->in.map3d != NULL)
            Rast3d_close(ctx->in.map3d);
    }
    else {
        for (b = 0; b < ctx->in.nbands; b++)
            Rast_close(ctx->in.fd[b]);
        G_free(ctx->in.fd);
        I_free_group_ref(&ctx->in.ref);
    }
    for (b = 0; b < ctx->in.nbands; b++)
        G_free(ctx->in.bandname[b]);
    G_free(ctx->in.bandname);
    G_free(ctx->in.stats);
}

/* Pick the tile so that the resident data, the halo and the full width output
 * row buffers stay inside memory=. Only the angular measures and the
 * generalized variance need the whole spectrum resident; the moment measures
 * stream one band at a time and get a full width tile. */
void ivo_choose_tile(struct ivo_ctx *ctx, int *tile_rows, int *tile_cols)
{
    double budget = (double)ctx->memory_mb * 1024.0 * 1024.0;
    int nbres = ctx->all_bands_resident ? ctx->in.nbands : 1;
    double per_row_buf = (double)ctx->nsizes * ctx->in.cols * sizeof(double);
    double rows;

    /* Half the budget for the input tile, half for the output row buffers. */
    budget *= 0.5;

    *tile_cols = ctx->in.cols;
    rows = budget / ((double)nbres * (ctx->in.cols + 2.0 * ctx->rmax) *
                     sizeof(float)) -
           2.0 * ctx->rmax;

    while (rows < 8.0 && *tile_cols > 64) {
        *tile_cols /= 2;
        rows = budget / ((double)nbres * (*tile_cols + 2.0 * ctx->rmax) *
                         sizeof(float)) -
               2.0 * ctx->rmax;
    }
    if (rows < 1.0)
        G_fatal_error(_("memory=%ld MB is not enough for %d band(s) and a "
                        "window of %d cells; raise memory= or reduce size="),
                      ctx->memory_mb, nbres, 2 * ctx->rmax + 1);

    if (rows > ctx->in.rows)
        rows = ctx->in.rows;
    /* Keep the output row buffers inside the other half of the budget. */
    while (rows > 1.0 && rows * per_row_buf > budget)
        rows *= 0.5;

    *tile_rows = (int)rows;
    if (*tile_rows < 1)
        *tile_rows = 1;
}

void ivo_tile_alloc(struct ivo_ctx *ctx, struct ivo_tile *t, int max_rows,
                    int max_cols)
{
    size_t hr = (size_t)max_rows + 2 * ctx->rmax;
    size_t hc = (size_t)max_cols + 2 * ctx->rmax;

    memset(t, 0, sizeof(*t));
    t->nbres = ctx->all_bands_resident ? ctx->in.nbands : 1;
    t->data = G_malloc((size_t)t->nbres * hr * hc * sizeof(float));
    if (ctx->all_bands_resident) {
        t->norm = G_malloc(hr * hc * sizeof(float));
        t->valid = G_malloc(hr * hc * sizeof(float));
    }
}

void ivo_tile_free(struct ivo_tile *t)
{
    G_free(t->data);
    if (t->norm != NULL)
        G_free(t->norm);
    if (t->valid != NULL)
        G_free(t->valid);
    memset(t, 0, sizeof(*t));
}

/* Fill t->data for bands [band_first, band_first + nbands). Cells outside the
 * computational region are NaN, exactly like null cells inside it, so a border
 * window simply sees fewer valid cells. */
void ivo_tile_read(struct ivo_ctx *ctx, struct ivo_tile *t, int band_first,
                   int nbands)
{
    int k, i, j;
    int hr0 = t->r0 - ctx->rmax, hc0 = t->c0 - ctx->rmax;
    const float nanv = (float)(0.0 / 0.0);
    int rows_in, r_from, r_to;
    float *strip;

    if (nbands > t->nbres)
        G_fatal_error(_("Internal error: %d bands requested, %d resident"),
                      nbands, t->nbres);

    r_from = hr0 < 0 ? 0 : hr0;
    r_to = hr0 + t->hrows;
    if (r_to > ctx->in.rows)
        r_to = ctx->in.rows;
    rows_in = r_to - r_from;

    for (k = 0; k < nbands; k++) {
        float *plane = t->data + (size_t)k * t->hrows * t->hcols;
        int b = band_first + k;
        double mu = 0.0, isd = 1.0;

        if (ctx->standardise) {
            mu = ctx->in.stats[b].mean;
            isd = 1.0 / ctx->in.stats[b].sd;
        }
        else if (ctx->norm == IVO_NORM_BAND_SD) {
            isd = 1.0 / ctx->in.stats[b].sd;
        }

        for (i = 0; i < t->hrows * t->hcols; i++)
            plane[i] = nanv;
        if (rows_in <= 0)
            continue;

        if (ctx->in.is3d) {
            int c_from = hc0 < 0 ? 0 : hc0;
            int c_to = hc0 + t->hcols;
            int cols_in;

            if (c_to > ctx->in.cols)
                c_to = ctx->in.cols;
            cols_in = c_to - c_from;
            if (cols_in <= 0)
                continue;
            strip = G_malloc((size_t)rows_in * cols_in * sizeof(float));
            read3d_block(ctx, c_from, r_from, b, cols_in, rows_in, strip);
            for (i = 0; i < rows_in; i++) {
                float *dst = plane + (size_t)(r_from - hr0 + i) * t->hcols;
                const float *src = strip + (size_t)i * cols_in;

                for (j = 0; j < cols_in; j++) {
                    if (Rast3d_is_null_value_num(&src[j], FCELL_TYPE))
                        continue;
                    dst[c_from - hc0 + j] = (float)((src[j] - mu) * isd);
                }
            }
            G_free(strip);
        }
        else {
            DCELL *buf = Rast_allocate_d_buf();

            for (i = 0; i < rows_in; i++) {
                float *dst = plane + (size_t)(r_from - hr0 + i) * t->hcols;

                Rast_get_d_row(ctx->in.fd[b], buf, r_from + i);
                for (j = 0; j < t->hcols; j++) {
                    int col = hc0 + j;

                    if (col < 0 || col >= ctx->in.cols)
                        continue;
                    if (Rast_is_d_null_value(&buf[col]))
                        continue;
                    dst[j] = (float)((buf[col] - mu) * isd);
                }
            }
            G_free(buf);
        }
    }
}

/* Spectrum norms and the complete spectrum mask, needed by the angular
 * measures. A cell counts only if every band is non-null there: an angle
 * computed over a different band subset is not comparable with its
 * neighbours. */
void ivo_tile_spectra(struct ivo_ctx *ctx, struct ivo_tile *t)
{
    size_t npix = (size_t)t->hrows * t->hcols;
    size_t stride = npix;
    int b;
    size_t i;
    long dropped = 0;
    int angular = ctx->method == IVO_SPHERICAL || ctx->method == IVO_SAM_MEAN ||
                  ctx->method == IVO_MED;

    for (i = 0; i < npix; i++) {
        t->norm[i] = 0.0f;
        t->valid[i] = 1.0f;
    }
    for (b = 0; b < ctx->in.nbands; b++) {
        const float *plane = t->data + (size_t)b * stride;

        for (i = 0; i < npix; i++) {
            float v = plane[i];

            if (isnan(v))
                t->valid[i] = 0.0f;
            else
                t->norm[i] += v * v;
        }
    }
    for (i = 0; i < npix; i++) {
        if (t->valid[i] == 0.0f) {
            t->norm[i] = (float)(0.0 / 0.0);
            continue;
        }
        t->norm[i] = (float)sqrt((double)t->norm[i]);
        /* min_norm is an angular notion: a near zero spectrum has no
         * direction. It must not touch the covariance based measures,
         * whose standardised spectra are legitimately near zero where the
         * data equal the global band means. */
        if (!angular)
            continue;
        if (!(t->norm[i] > ctx->min_norm)) {
            t->valid[i] = 0.0f;
            t->norm[i] = (float)(0.0 / 0.0);
            dropped++;
        }
    }
    if (dropped > 0)
        G_debug(2, "%ld cells dropped on min_norm in this tile", dropped);
}
