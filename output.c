/*
 * MODULE:    i.variance.opencl
 * AUTHOR(S): Yann Chemin
 * PURPOSE:   Output map management: one 2D raster per window size and band,
 *            or one 3D raster per window size when the input is a cube and
 *            the bands are kept separate.
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <grass/glocale.h>

#include "local.h"

/* Tiles one cell deep, with a cache of two tile rows, so that writing a 3D
 * output row by row within one depth fills every tile completely before
 * moving on and the cache stays around two megabytes per map. */
#define IVO_OUT_TILE_XY 32
#define IVO_OUT_CACHE 2

static char *map_name(const struct ivo_ctx *ctx, int isize, int band)
{
    char *s = NULL;

    if (ctx->out.perband && !ctx->out.is3d) {
        if (ctx->nsizes > 1)
            G_asprintf(&s, "%s.%d.%d", ctx->out.basename, ctx->size[isize],
                       band + 1);
        else
            G_asprintf(&s, "%s.%d", ctx->out.basename, band + 1);
    }
    else {
        if (ctx->nsizes > 1)
            G_asprintf(&s, "%s.%d", ctx->out.basename, ctx->size[isize]);
        else
            G_asprintf(&s, "%s", ctx->out.basename);
    }
    return s;
}

static void check_name(const struct ivo_ctx *ctx, const char *name)
{
    if (!G_legal_filename(name))
        G_fatal_error(_("<%s> is not a legal map name"), name);
    if (ctx->out.is3d) {
        if (G_find_raster3d(name, G_mapset()) != NULL && !ctx->out.overwrite)
            G_fatal_error(_("3D raster map <%s> exists; use --overwrite to "
                            "replace it"),
                          name);
    }
    else if (G_find_raster((char *)name, G_mapset()) != NULL &&
             !ctx->out.overwrite)
        G_fatal_error(
            _("Raster map <%s> exists; use --overwrite to replace it"), name);
}

/* Remember every 2D map created, so group_output= can collect them. */
static void remember(struct ivo_ctx *ctx, const char *name)
{
    if (ctx->out.nall == ctx->out.nall_alloc) {
        ctx->out.nall_alloc =
            ctx->out.nall_alloc ? ctx->out.nall_alloc * 2 : 16;
        ctx->out.all =
            G_realloc(ctx->out.all, ctx->out.nall_alloc * sizeof(char *));
    }
    ctx->out.all[ctx->out.nall++] = G_store(name);
}

/* Decide the output layout. Shared by the early name check and the open, so
 * the two can never disagree about what will be written. */
static void plan(struct ivo_ctx *ctx, const char *basename, int overwrite)
{
    ctx->out.basename = G_store(basename);
    ctx->out.overwrite = overwrite;
    ctx->out.nsizes = ctx->nsizes;
    ctx->out.perband =
        ctx->agg == IVO_AGG_NONE &&
        (ctx->method == IVO_VARIANCE || ctx->method == IVO_STDDEV ||
         ctx->method == IVO_CV || ctx->method == IVO_RVF ||
         ctx->method == IVO_SKEWNESS || ctx->method == IVO_KURTOSIS);
    ctx->out.is3d = ctx->in.is3d && ctx->out.perband;
}

/* Refuse every clashing or illegal name before the statistics pass, which on
 * a large cube is minutes of reading. Nothing is created here. */
void ivo_output_check(struct ivo_ctx *ctx, const char *basename, int overwrite)
{
    int s, b;

    plan(ctx, basename, overwrite);

    for (s = 0; s < ctx->nsizes; s++) {
        if (ctx->out.perband && !ctx->out.is3d) {
            for (b = 0; b < ctx->in.nbands; b++) {
                char *n = map_name(ctx, s, b);

                check_name(ctx, n);
                G_free(n);
            }
        }
        else {
            char *n = map_name(ctx, s, 0);

            check_name(ctx, n);
            G_free(n);
        }
    }

    if (ctx->group_output != NULL) {
        if (!G_legal_filename(ctx->group_output))
            G_fatal_error(_("<%s> is not a legal imagery group name"),
                          ctx->group_output);
        if (ctx->out.is3d)
            G_fatal_error(
                _("group_output= collects 2D raster maps, but this "
                  "combination writes a 3D raster; drop group_output= or use "
                  "aggregate=trace to get 2D maps"));
        if (I_find_group(ctx->group_output) && !overwrite)
            G_fatal_error(_("Imagery group <%s> exists; use --overwrite to "
                            "replace it"),
                          ctx->group_output);
    }
}

void ivo_output_open(struct ivo_ctx *ctx, const char *basename, int overwrite)
{
    int s;

    (void)basename;
    (void)overwrite;
    ctx->out.name = G_calloc(ctx->nsizes, sizeof(char *));
    ctx->out.fd = G_malloc(ctx->nsizes * sizeof(int));
    for (s = 0; s < ctx->nsizes; s++)
        ctx->out.fd[s] = -1;

    if (ctx->out.is3d) {
        int oldX, oldY, oldZ, oldType, cache;

        ctx->out.m3d = G_calloc(ctx->nsizes, sizeof(RASTER3D_Map *));
        ctx->out.rowbuf3d = G_malloc((size_t)ctx->in.cols * sizeof(FCELL));
        Rast3d_init_defaults();
        Rast3d_get_tile_dimension(&oldX, &oldY, &oldZ);
        oldType = Rast3d_get_file_type();
        Rast3d_set_tile_dimension(IVO_OUT_TILE_XY, IVO_OUT_TILE_XY, 1);
        Rast3d_set_file_type(FCELL_TYPE);
        cache = Rast3d_cache_size_encode(RASTER3D_USE_CACHE_X, IVO_OUT_CACHE);
        for (s = 0; s < ctx->nsizes; s++) {
            ctx->out.name[s] = map_name(ctx, s, 0);
            ctx->out.m3d[s] = Rast3d_open_cell_new(ctx->out.name[s],
                                                   RASTER3D_TILE_SAME_AS_FILE,
                                                   cache, &ctx->in.reg3d);
            if (ctx->out.m3d[s] == NULL)
                G_fatal_error(_("Unable to create 3D raster map <%s>"),
                              ctx->out.name[s]);
        }
        Rast3d_set_tile_dimension(oldX, oldY, oldZ);
        Rast3d_set_file_type(oldType);
    }
    else {
        ctx->out.rowbuf = Rast_allocate_d_buf();
    }

    G_verbose_message(_("%d output map(s) per pass, %d pass(es)"), ctx->nsizes,
                      ctx->out.perband && !ctx->out.is3d ? ctx->in.nbands : 1);
}

void ivo_output_begin_pass(struct ivo_ctx *ctx, int pass, int npass)
{
    int s;

    ctx->out.pass = pass;
    ctx->out.npass = npass;
    if (ctx->out.is3d)
        return; /* the 3D maps stay open, the pass selects the depth */

    for (s = 0; s < ctx->nsizes; s++) {
        if (ctx->out.name[s] != NULL)
            G_free(ctx->out.name[s]);
        ctx->out.name[s] = map_name(ctx, s, pass);
        ctx->out.fd[s] = Rast_open_new(ctx->out.name[s], FCELL_TYPE);
        remember(ctx, ctx->out.name[s]);
    }
}

void ivo_output_put(struct ivo_ctx *ctx, int isize, int row, const double *buf,
                    int ncols, int col0)
{
    int c;

    if (ctx->out.is3d) {
        for (c = 0; c < ncols; c++) {
            FCELL v;

            if (isnan(buf[c]))
                Rast3d_set_null_value(&v, 1, FCELL_TYPE);
            else
                v = (FCELL)buf[c];
            if (Rast3d_put_value(ctx->out.m3d[isize], col0 + c, row,
                                 ctx->out.pass, &v, FCELL_TYPE) < 0)
                G_fatal_error(_("Error writing 3D raster map <%s>"),
                              ctx->out.name[isize]);
        }
        return;
    }

    for (c = 0; c < ncols; c++) {
        if (isnan(buf[c]))
            Rast_set_d_null_value(&ctx->out.rowbuf[col0 + c], 1);
        else
            ctx->out.rowbuf[col0 + c] = (DCELL)buf[c];
    }
    Rast_put_d_row(ctx->out.fd[isize], ctx->out.rowbuf);
}

static void write_history(const char *name, int is3d)
{
    struct History hist;

    if (is3d) {
        Rast3d_read_history(name, G_mapset(), &hist);
        Rast_command_history(&hist);
        Rast3d_write_history(name, &hist);
        return;
    }
    Rast_short_history(name, "raster", &hist);
    Rast_command_history(&hist);
    Rast_write_history(name, &hist);
}

void ivo_output_end_pass(struct ivo_ctx *ctx)
{
    int s;

    if (ctx->out.is3d)
        return;
    for (s = 0; s < ctx->nsizes; s++) {
        Rast_close(ctx->out.fd[s]);
        ctx->out.fd[s] = -1;
        write_history(ctx->out.name[s], 0);
        G_verbose_message(_("Created raster map <%s>"), ctx->out.name[s]);
    }
}

/* Build the imagery group from the maps just written. */
static void put_group(struct ivo_ctx *ctx)
{
    struct Ref ref;
    int i;

    I_init_group_ref(&ref);
    for (i = 0; i < ctx->out.nall; i++)
        I_add_file_to_group_ref(ctx->out.all[i], G_mapset(), &ref);
    if (!I_put_group_ref(ctx->group_output, &ref))
        G_fatal_error(_("Unable to write imagery group <%s>"),
                      ctx->group_output);
    I_free_group_ref(&ref);
    G_message(_("Imagery group <%s> created with %d raster map(s)"),
              ctx->group_output, ctx->out.nall);
}

void ivo_output_close(struct ivo_ctx *ctx)
{
    int s, i;

    if (ctx->out.is3d) {
        for (s = 0; s < ctx->nsizes; s++) {
            if (!Rast3d_close(ctx->out.m3d[s]))
                G_fatal_error(_("Error closing 3D raster map <%s>"),
                              ctx->out.name[s]);
            write_history(ctx->out.name[s], 1);
            G_verbose_message(_("Created 3D raster map <%s>"),
                              ctx->out.name[s]);
        }
        G_free(ctx->out.m3d);
        G_free(ctx->out.rowbuf3d);
    }
    else
        G_free(ctx->out.rowbuf);

    if (ctx->group_output != NULL && ctx->out.nall > 0)
        put_group(ctx);

    for (s = 0; s < ctx->nsizes; s++)
        if (ctx->out.name[s] != NULL)
            G_free(ctx->out.name[s]);
    G_free(ctx->out.name);
    G_free(ctx->out.fd);
    G_free(ctx->out.basename);
    for (i = 0; i < ctx->out.nall; i++)
        G_free(ctx->out.all[i]);
    G_free(ctx->out.all);
}
