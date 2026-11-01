/*
 * MODULE:    i.variance.opencl
 * AUTHOR(S): Yann Chemin
 * PURPOSE:   Local (moving window) variance and related texture measures for
 *            an imagery group of any number of bands or for a hyperspectral
 *            3D raster, with an OpenCL compute path that adapts to the device.
 *            Follows the ERDAS Field Guide definitions of variance, skewness,
 *            kurtosis and mean Euclidean distance, and adds a spherical (SAM)
 *            variance for cubes with many bands.
 * SPDX-License-Identifier: Unlicense
 *
 * Progress is reported through G_percent(), which MetaMonitor
 * (https://github.com/YannChemin/MetaMonitor) picks up from its GRASS shim.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <grass/glocale.h>

#include "local.h"

static enum ivo_method parse_method(const char *s)
{
    if (strcmp(s, "variance") == 0)
        return IVO_VARIANCE;
    if (strcmp(s, "stddev") == 0)
        return IVO_STDDEV;
    if (strcmp(s, "cv") == 0)
        return IVO_CV;
    if (strcmp(s, "rvf") == 0)
        return IVO_RVF;
    if (strcmp(s, "skewness") == 0)
        return IVO_SKEWNESS;
    if (strcmp(s, "kurtosis") == 0)
        return IVO_KURTOSIS;
    if (strcmp(s, "med") == 0)
        return IVO_MED;
    if (strcmp(s, "spherical") == 0)
        return IVO_SPHERICAL;
    if (strcmp(s, "sam_mean") == 0)
        return IVO_SAM_MEAN;
    G_fatal_error(_("Unknown method <%s>"), s);
}

static int method_is_scalar(enum ivo_method m)
{
    return m == IVO_VARIANCE || m == IVO_STDDEV || m == IVO_CV ||
           m == IVO_RVF || m == IVO_SKEWNESS || m == IVO_KURTOSIS;
}

/* Methods for which aggregate= is meaningful at all. */
static int method_aggregatable(enum ivo_method m)
{
    return m == IVO_VARIANCE || m == IVO_STDDEV || m == IVO_RVF;
}

int main(int argc, char *argv[])
{
    struct GModule *module;
    struct {
        struct Option *group, *subgroup, *input, *output, *size, *method,
            *aggregate, *normalize, *units, *min_valid, *min_norm, *profile,
            *precision, *memory, *nprocs, *group_output;
    } opt;
    struct {
        struct Flag *stats, *three;
    } flg;
    struct ivo_ctx ctx;
    int i, s, b, npass, pass;
    int tile_rows, tile_cols, nstrips, ncolblk, strip, blk;
    double **rowbuf, **acc, *S;
    long total_tiles, done_tiles;

    G_gisinit(argv[0]);

    module = G_define_module();
    G_add_keyword(_("imagery"));
    G_add_keyword(_("statistics"));
    G_add_keyword(_("texture"));
    G_add_keyword(_("variance"));
    G_add_keyword(_("hyperspectral"));
    G_add_keyword(_("parallel"));
    G_add_keyword(_("OpenCL"));
    module->description =
        _("Computes local (moving window) variance and related texture "
          "measures for an imagery group or a 3D raster of any number of "
          "bands.");

    opt.group = G_define_standard_option(G_OPT_I_GROUP);
    opt.group->required = NO;
    opt.group->guisection = _("Input");

    opt.subgroup = G_define_standard_option(G_OPT_I_SUBGROUP);
    opt.subgroup->required = NO;
    opt.subgroup->guisection = _("Input");

    opt.input = G_define_standard_option(G_OPT_R3_INPUT);
    opt.input->required = NO;
    opt.input->description = _("Name of input 3D raster map (band per depth)");
    opt.input->guisection = _("Input");

    opt.output = G_define_standard_option(G_OPT_R_BASENAME_OUTPUT);
    opt.output->description = _("Base name for output maps");

    opt.size = G_define_option();
    opt.size->key = "size";
    opt.size->type = TYPE_INTEGER;
    opt.size->required = NO;
    opt.size->multiple = YES;
    opt.size->answer = "3";
    opt.size->label = _("Moving window size(s) in cells");
    opt.size->description =
        _("Odd numbers only; one output map per size, e.g. size=15,31,61");
    opt.size->guisection = _("Window");

    opt.method = G_define_option();
    opt.method->key = "method";
    opt.method->type = TYPE_STRING;
    opt.method->required = NO;
    opt.method->answer = "variance";
    opt.method->options = "variance,stddev,cv,rvf,skewness,kurtosis,med,"
                          "spherical,sam_mean";
    opt.method->description = _("Local measure to compute");
    opt.method->descriptions =
        _("variance;Sample variance in the window (ERDAS variance);"
          "stddev;Standard deviation (what the ERDAS Variance option "
          "outputs);"
          "cv;Coefficient of variation, local sd / local mean;"
          "rvf;Relative variance factor, local variance / global variance;"
          "skewness;Skewness, 3rd order (ERDAS normalisation);"
          "kurtosis;Kurtosis, 4th order (ERDAS normalisation);"
          "med;Mean Euclidean distance to the window centre, all bands;"
          "spherical;Spherical (SAM) variance 1 - R/n, all bands;"
          "sam_mean;Mean SAM angle to the window centre, all bands");

    opt.aggregate = G_define_option();
    opt.aggregate->key = "aggregate";
    opt.aggregate->type = TYPE_STRING;
    opt.aggregate->required = NO;
    opt.aggregate->options = "none,trace,det";
    opt.aggregate->label = _("How to collapse a per-band measure over bands");
    opt.aggregate->description =
        _("Default: trace for method=variance, stddev and rvf, none otherwise");

    opt.normalize = G_define_option();
    opt.normalize->key = "normalize";
    opt.normalize->type = TYPE_STRING;
    opt.normalize->required = NO;
    opt.normalize->answer = "none";
    opt.normalize->options = "none,band_stddev";
    opt.normalize->description =
        _("Per-band pre-scaling for med, spherical and sam_mean");

    opt.units = G_define_option();
    opt.units->key = "units";
    opt.units->type = TYPE_STRING;
    opt.units->required = NO;
    opt.units->answer = "ratio";
    opt.units->options = "ratio,degrees";
    opt.units->description =
        _("Output units for spherical and sam_mean measures");

    opt.min_valid = G_define_option();
    opt.min_valid->key = "min_valid";
    opt.min_valid->type = TYPE_DOUBLE;
    opt.min_valid->required = NO;
    opt.min_valid->answer = "50";
    opt.min_valid->options = "0-100";
    opt.min_valid->description =
        _("Minimum percentage of valid cells in the window");

    opt.min_norm = G_define_option();
    opt.min_norm->key = "min_norm";
    opt.min_norm->type = TYPE_DOUBLE;
    opt.min_norm->required = NO;
    opt.min_norm->answer = "1e-6";
    opt.min_norm->description =
        _("Spectra with a Euclidean norm below this are treated as null");

    opt.profile = G_define_option();
    opt.profile->key = "profile";
    opt.profile->type = TYPE_STRING;
    opt.profile->required = NO;
    opt.profile->answer = "auto";
    opt.profile->options = "auto,cpu,igpu,dgpu,egpu";
    opt.profile->label = _("Device profile the compute path is tuned for");
    opt.profile->description =
        _("cpu runs the exact double precision host reference path");

    opt.precision = G_define_option();
    opt.precision->key = "precision";
    opt.precision->type = TYPE_STRING;
    opt.precision->required = NO;
    opt.precision->answer = "fp32";
    opt.precision->options = "fp32,fp16";
    opt.precision->description =
        _("Device storage precision for med, spherical and sam_mean");

    opt.group_output = G_define_option();
    opt.group_output->key = "group_output";
    opt.group_output->type = TYPE_STRING;
    opt.group_output->required = NO;
    opt.group_output->key_desc = "name";
    opt.group_output->label =
        _("Name of an imagery group to create from the output maps");
    opt.group_output->description =
        _("The maps are added in the order they are created, so the window "
          "sizes appear in the order given in size=");
    opt.group_output->guisection = _("Output");

    opt.memory = G_define_standard_option(G_OPT_MEMORYMB);
    opt.nprocs = G_define_standard_option(G_OPT_M_NPROCS);

    flg.three = G_define_flag();
    flg.three->key = 't';
    flg.three->label =
        _("Three layer texture stack: the same as size=15,31,61");
    flg.three->description =
        _("The window sizes the ERDAS Field Guide recommends for geologic "
          "and vegetation discrimination; also collects the three maps into "
          "an imagery group named after output=, unless group_output= gives "
          "another name");
    flg.three->guisection = _("Window");

    flg.stats = G_define_flag();
    flg.stats->key = 'g';
    flg.stats->description =
        _("Print global per-band statistics in shell script style");

    G_option_required(opt.group, opt.input, NULL);
    G_option_exclusive(opt.group, opt.input, NULL);
    G_option_requires(opt.subgroup, opt.group, NULL);
    G_option_exclusive(opt.size, flg.three, NULL);

    if (G_parser(argc, argv))
        exit(EXIT_FAILURE);

    memset(&ctx, 0, sizeof(ctx));
    ctx.method = parse_method(opt.method->answer);
    ctx.prof = IVO_PROF_AUTO;
    if (strcmp(opt.profile->answer, "cpu") == 0)
        ctx.prof = IVO_PROF_CPU;
    else if (strcmp(opt.profile->answer, "igpu") == 0)
        ctx.prof = IVO_PROF_IGPU;
    else if (strcmp(opt.profile->answer, "dgpu") == 0)
        ctx.prof = IVO_PROF_DGPU;
    else if (strcmp(opt.profile->answer, "egpu") == 0)
        ctx.prof = IVO_PROF_EGPU;

    ctx.norm = strcmp(opt.normalize->answer, "band_stddev") == 0
                   ? IVO_NORM_BAND_SD
                   : IVO_NORM_NONE;
    ctx.units_degrees = strcmp(opt.units->answer, "degrees") == 0;
    ctx.fp16 = strcmp(opt.precision->answer, "fp16") == 0;
    ctx.min_valid_frac = atof(opt.min_valid->answer) / 100.0;
    ctx.min_norm = atof(opt.min_norm->answer);
    ctx.memory_mb = atol(opt.memory->answer);
    ctx.nprocs = G_set_omp_num_threads(opt.nprocs);
    if (ctx.nprocs < 1)
        ctx.nprocs = 1;
    ctx.profile_timing = getenv("I_VARIANCE_OPENCL_PROFILE") != NULL;

    /* Window sizes. The -t shortcut is the ERDAS three layer recipe. */
    if (flg.three->answer) {
        ctx.size[0] = 15;
        ctx.size[1] = 31;
        ctx.size[2] = 61;
        ctx.nsizes = 3;
        ctx.rmax = 30;
    }
    else
        for (i = 0; opt.size->answers[i]; i++) {
            if (i >= IVO_MAX_SIZES)
                G_fatal_error(_("At most %d window sizes can be given"),
                              IVO_MAX_SIZES);
            ctx.size[i] = atoi(opt.size->answers[i]);
            if (ctx.size[i] < 3 || ctx.size[i] % 2 == 0)
                G_fatal_error(_("Window size must be an odd number of at least "
                                "3, got %d"),
                              ctx.size[i]);
            if (ctx.size[i] / 2 > ctx.rmax)
                ctx.rmax = ctx.size[i] / 2;
        }
    if (!flg.three->answer)
        ctx.nsizes = i;

    /* -t is meant to be a one line shortcut, so it groups its own output
     * unless the name is given explicitly. */
    ctx.group_output = opt.group_output->answer;
    if (ctx.group_output == NULL && flg.three->answer)
        ctx.group_output = opt.output->answer;

    /* Aggregation: resolve the default, then check it is legal. */
    if (opt.aggregate->answer == NULL)
        ctx.agg =
            method_aggregatable(ctx.method) ? IVO_AGG_TRACE : IVO_AGG_NONE;
    else if (strcmp(opt.aggregate->answer, "none") == 0)
        ctx.agg = IVO_AGG_NONE;
    else if (strcmp(opt.aggregate->answer, "trace") == 0)
        ctx.agg = IVO_AGG_TRACE;
    else
        ctx.agg = IVO_AGG_DET;

    if (!method_is_scalar(ctx.method)) {
        if (opt.aggregate->answer != NULL && ctx.agg != IVO_AGG_NONE)
            G_fatal_error(_("method=%s is already a multivariate measure; "
                            "aggregate=%s is not applicable"),
                          opt.method->answer, opt.aggregate->answer);
        ctx.agg = IVO_AGG_NONE;
    }
    else if (ctx.agg == IVO_AGG_TRACE && !method_aggregatable(ctx.method))
        G_fatal_error(_("aggregate=trace is only defined for method=variance, "
                        "stddev and rvf; use aggregate=none with method=%s"),
                      opt.method->answer);
    else if (ctx.agg == IVO_AGG_DET && ctx.method != IVO_VARIANCE)
        G_fatal_error(_("aggregate=det (generalized variance) is only defined "
                        "for method=variance"));

    if (ctx.norm == IVO_NORM_BAND_SD && method_is_scalar(ctx.method))
        G_fatal_error(_("normalize= applies to method=med, spherical and "
                        "sam_mean only"));
    if (ctx.fp16 && method_is_scalar(ctx.method))
        G_fatal_error(_("precision=fp16 applies to method=med, spherical and "
                        "sam_mean only"));

    ctx.standardise = method_is_scalar(ctx.method);
    ctx.all_bands_resident =
        ctx.method == IVO_MED || ctx.method == IVO_SAM_MEAN ||
        ctx.method == IVO_SPHERICAL || ctx.agg == IVO_AGG_DET;

    ivo_input_open(&ctx, opt.group->answer, opt.subgroup->answer,
                   opt.input->answer);

    if (ctx.method == IVO_SPHERICAL && ctx.in.nbands < 2)
        G_fatal_error(_("method=spherical needs at least 2 bands; with a "
                        "single band every spectrum is the same unit vector "
                        "and the measure is identically zero"));
    if (ctx.method == IVO_SPHERICAL && ctx.in.nbands < 5)
        G_warning(_("method=spherical with only %d bands is weakly "
                    "constrained; it is meant for many bands"),
                  ctx.in.nbands);
    if (ctx.agg == IVO_AGG_DET && ctx.in.nbands > IVO_DET_MAX_BAND)
        G_fatal_error(_("aggregate=det needs the full local covariance matrix "
                        "and is limited to %d bands, the input has %d; reduce "
                        "the bands first (i.pca) or use a subgroup"),
                      IVO_DET_MAX_BAND, ctx.in.nbands);
    if (ctx.agg == IVO_AGG_DET && ctx.in.nbands > 8)
        G_warning(_("the generalized variance of %d bands usually underflows "
                    "to zero; 8 bands or fewer are advisable"),
                  ctx.in.nbands);
    if ((ctx.method == IVO_MED || ctx.method == IVO_SAM_MEAN) &&
        ctx.rmax > 15 && ctx.in.nbands > 64)
        G_warning(_("method=%s costs O(window^2 x bands) per cell: %d bands in "
                    "a %dx%d window is %ld operations per cell"),
                  opt.method->answer, ctx.in.nbands, 2 * ctx.rmax + 1,
                  2 * ctx.rmax + 1,
                  (long)ctx.in.nbands * (2 * ctx.rmax + 1) *
                      (2 * ctx.rmax + 1));

    /* Every output name is checked before the statistics pass, which on a
     * large cube is minutes of reading. */
    ivo_output_check(&ctx, opt.output->answer, module->overwrite);

    ivo_input_stats(&ctx);
    if (flg.stats->answer) {
        for (b = 0; b < ctx.in.nbands; b++)
            fprintf(stdout,
                    "band%d_name=%s\nband%d_mean=%.10g\nband%d_stddev=%.10g\n"
                    "band%d_min=%.10g\nband%d_max=%.10g\nband%d_n=%ld\n",
                    b + 1, ctx.in.bandname[b], b + 1, ctx.in.stats[b].mean,
                    b + 1, ctx.in.stats[b].sd, b + 1, ctx.in.stats[b].min,
                    b + 1, ctx.in.stats[b].max, b + 1, ctx.in.stats[b].count);
        fprintf(stdout, "total_global_variance=%.10g\n",
                ctx.in.total_global_var);
    }

    if (ctx.prof != IVO_PROF_CPU) {
        if (!ivo_ocl_init(&ctx)) {
            if (ctx.prof != IVO_PROF_AUTO)
                G_fatal_error(_("No OpenCL device matches profile=%s"),
                              opt.profile->answer);
            G_warning(_("No usable OpenCL device found, falling back to the "
                        "host reference path"));
            ctx.prof = IVO_PROF_CPU;
        }
    }
    if (ctx.agg == IVO_AGG_DET && ctx.ocl != NULL)
        G_verbose_message(
            _("aggregate=det is computed on the host for any profile"));

    ivo_output_open(&ctx, opt.output->answer, module->overwrite);
    ivo_choose_tile(&ctx, &tile_rows, &tile_cols);
    G_verbose_message(_("Tile %d x %d cells, halo %d, %d band(s) resident"),
                      tile_rows, tile_cols, ctx.rmax,
                      ctx.all_bands_resident ? ctx.in.nbands : 1);

    nstrips = (ctx.in.rows + tile_rows - 1) / tile_rows;
    ncolblk = (ctx.in.cols + tile_cols - 1) / tile_cols;
    npass = (ctx.agg == IVO_AGG_NONE && method_is_scalar(ctx.method))
                ? ctx.in.nbands
                : 1;

    rowbuf = G_malloc(ctx.nsizes * sizeof(double *));
    acc = G_malloc(ctx.nsizes * sizeof(double *));
    for (s = 0; s < ctx.nsizes; s++) {
        rowbuf[s] = G_malloc((size_t)tile_rows * ctx.in.cols * sizeof(double));
        acc[s] = G_malloc((size_t)tile_rows * tile_cols * sizeof(double));
    }
    S = G_malloc(5 * (size_t)tile_rows * tile_cols * sizeof(double));

    total_tiles = (long)npass * nstrips * ncolblk;
    done_tiles = 0;

    for (pass = 0; pass < npass; pass++) {
        struct ivo_tile t;

        ivo_output_begin_pass(&ctx, pass, npass);
        ivo_tile_alloc(&ctx, &t, tile_rows, tile_cols);

        for (strip = 0; strip < nstrips; strip++) {
            t.r0 = strip * tile_rows;
            t.nrows = ctx.in.rows - t.r0;
            if (t.nrows > tile_rows)
                t.nrows = tile_rows;

            for (blk = 0; blk < ncolblk; blk++) {
                int npix, r;
                double min_count;

                t.c0 = blk * tile_cols;
                t.ncols = ctx.in.cols - t.c0;
                if (t.ncols > tile_cols)
                    t.ncols = tile_cols;
                t.hrows = t.nrows + 2 * ctx.rmax;
                t.hcols = t.ncols + 2 * ctx.rmax;
                npix = t.nrows * t.ncols;

                /* The angular measures and the generalized variance need the
                 * whole spectrum of every cell, read and uploaded once per
                 * tile and reused by every window size. */
                if (ctx.all_bands_resident) {
                    ivo_tile_read(&ctx, &t, 0, ctx.in.nbands);
                    ivo_tile_spectra(&ctx, &t);
                    if (ctx.ocl != NULL)
                        ivo_ocl_upload_spectra(&ctx, &t);
                }

                switch (ctx.method) {
                case IVO_MED:
                case IVO_SAM_MEAN:
                case IVO_SPHERICAL:
                    for (s = 0; s < ctx.nsizes; s++) {
                        r = ctx.size[s] / 2;
                        if (ctx.ocl != NULL) {
                            if (ctx.method == IVO_MED)
                                ivo_ocl_med(&ctx, &t, s, r);
                            else if (ctx.method == IVO_SAM_MEAN)
                                ivo_ocl_sam_mean(&ctx, &t, s, r);
                            else
                                ivo_ocl_spherical(&ctx, &t, s, r);
                            ivo_ocl_read(&ctx, &t, s, acc[s]);
                        }
                        else if (ctx.method == IVO_MED)
                            ivo_host_med(&ctx, &t, r, acc[s]);
                        else if (ctx.method == IVO_SAM_MEAN)
                            ivo_host_sam_mean(&ctx, &t, r, acc[s]);
                        else
                            ivo_host_spherical(&ctx, &t, r, acc[s]);
                    }
                    break;

                default:
                    if (ctx.agg == IVO_AGG_DET) {
                        for (s = 0; s < ctx.nsizes; s++)
                            ivo_host_det(&ctx, &t, ctx.size[s] / 2, acc[s]);
                        break;
                    }
                    if (ctx.agg == IVO_AGG_TRACE) {
                        /* One streaming pass over the bands, accumulating the
                         * trace of the local covariance matrix. */
                        for (s = 0; s < ctx.nsizes; s++) {
                            if (ctx.ocl != NULL)
                                ivo_ocl_zero_acc(&ctx, s, npix);
                            else
                                for (i = 0; i < npix; i++)
                                    acc[s][i] = 0.0;
                        }
                        for (b = 0; b < ctx.in.nbands; b++) {
                            ivo_tile_read(&ctx, &t, b, 1);
                            if (ctx.ocl != NULL)
                                ivo_ocl_upload_band(&ctx, &t, t.data);
                            for (s = 0; s < ctx.nsizes; s++) {
                                r = ctx.size[s] / 2;
                                min_count = ctx.min_valid_frac * ctx.size[s] *
                                            ctx.size[s];
                                if (ctx.ocl != NULL)
                                    ivo_ocl_moments(
                                        &ctx, &t, s, r, ctx.in.stats[b].mean,
                                        ctx.in.stats[b].sd, min_count, 1);
                                else {
                                    ivo_host_box_moments(
                                        t.data, t.hrows, t.hcols, t.ncols,
                                        t.nrows, ctx.rmax, r, S);
                                    ivo_host_finalize(&ctx, S, npix,
                                                      ctx.in.stats[b].mean,
                                                      ctx.in.stats[b].sd,
                                                      min_count, 1, acc[s]);
                                }
                            }
                        }
                        for (s = 0; s < ctx.nsizes; s++) {
                            if (ctx.ocl != NULL)
                                ivo_ocl_read(&ctx, &t, s, acc[s]);
                            ivo_trace_finalize(&ctx, acc[s], npix);
                        }
                        break;
                    }
                    /* One band per pass, kept separate. */
                    ivo_tile_read(&ctx, &t, pass, 1);
                    if (ctx.ocl != NULL)
                        ivo_ocl_upload_band(&ctx, &t, t.data);
                    for (s = 0; s < ctx.nsizes; s++) {
                        r = ctx.size[s] / 2;
                        min_count =
                            ctx.min_valid_frac * ctx.size[s] * ctx.size[s];
                        if (ctx.ocl != NULL) {
                            ivo_ocl_moments(
                                &ctx, &t, s, r, ctx.in.stats[pass].mean,
                                ctx.in.stats[pass].sd, min_count, 0);
                            ivo_ocl_read(&ctx, &t, s, acc[s]);
                        }
                        else {
                            ivo_host_box_moments(t.data, t.hrows, t.hcols,
                                                 t.ncols, t.nrows, ctx.rmax, r,
                                                 S);
                            ivo_host_finalize(
                                &ctx, S, npix, ctx.in.stats[pass].mean,
                                ctx.in.stats[pass].sd, min_count, 0, acc[s]);
                        }
                    }
                    break;
                }

                /* Scatter the tile results into the region wide rows. */
                for (s = 0; s < ctx.nsizes; s++)
                    for (i = 0; i < t.nrows; i++)
                        memcpy(rowbuf[s] + (size_t)i * ctx.in.cols + t.c0,
                               acc[s] + (size_t)i * t.ncols,
                               (size_t)t.ncols * sizeof(double));

                G_percent(++done_tiles, total_tiles, 1);
            }

            for (i = 0; i < t.nrows; i++)
                for (s = 0; s < ctx.nsizes; s++)
                    ivo_output_put(&ctx, s, t.r0 + i,
                                   rowbuf[s] + (size_t)i * ctx.in.cols,
                                   ctx.in.cols, 0);
        }
        ivo_tile_free(&t);
        ivo_output_end_pass(&ctx);
    }
    G_percent(1, 1, 1);

    for (s = 0; s < ctx.nsizes; s++) {
        G_free(rowbuf[s]);
        G_free(acc[s]);
    }
    G_free(rowbuf);
    G_free(acc);
    G_free(S);

    if (ctx.ocl) {
        ivo_ocl_report(&ctx);
        ivo_ocl_free(&ctx);
    }
    ivo_output_close(&ctx);
    ivo_input_close(&ctx);

    exit(EXIT_SUCCESS);
}
