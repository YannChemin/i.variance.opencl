/*
 * MODULE:    i.variance.opencl
 * AUTHOR(S): Yann Chemin
 * PURPOSE:   Shared declarations: options, input/output abstraction, tiles.
 * SPDX-License-Identifier: Unlicense
 */

#ifndef IVO_LOCAL_H
#define IVO_LOCAL_H

#include <grass/gis.h>
#include <grass/imagery.h>
#include <grass/raster.h>
#include <grass/raster3d.h>

#define IVO_MAX_SIZES 16
#define IVO_DET_MAX_BAND 16

/* Local measure computed in the moving window. */
enum ivo_method {
    IVO_VARIANCE = 0, /* ERDAS variance, Sum((x-M)^2)/(n-1) */
    IVO_STDDEV,       /* square root of the above (= ERDAS "Variance" output) */
    IVO_CV,           /* coefficient of variation, local sd / local mean */
    IVO_RVF,          /* relative variance factor, local variance / global */
    IVO_SKEWNESS,     /* ERDAS skewness, 3rd order */
    IVO_KURTOSIS,     /* ERDAS kurtosis, 4th order */
    IVO_MED,          /* ERDAS mean Euclidean distance, 1st order, all bands */
    IVO_SPHERICAL,    /* spherical (SAM) variance, 1 - R/n, all bands */
    IVO_SAM_MEAN      /* mean SAM angle to the window centre, all bands */
};

/* How per-band scalar measures are collapsed over the bands. */
enum ivo_aggregate { IVO_AGG_NONE = 0, IVO_AGG_TRACE, IVO_AGG_DET };

/* Device class the kernels are tuned for. */
enum ivo_profile {
    IVO_PROF_AUTO = 0,
    IVO_PROF_CPU,
    IVO_PROF_IGPU,
    IVO_PROF_DGPU,
    IVO_PROF_EGPU
};

/* Per-band pre-scaling of the angular measures. */
enum ivo_normalize { IVO_NORM_NONE = 0, IVO_NORM_BAND_SD };

struct ivo_band_stats {
    double mean, sd, min, max;
    long count; /* number of non-null cells over the region */
};

struct ivo_input {
    int is3d;
    /* imagery group */
    struct Ref ref;
    int *fd;
    /* 3D raster */
    RASTER3D_Map *map3d;
    RASTER3D_Region reg3d;
    /* Origin of the computational window in the map's own cell grid, and the
     * map's tile dimensions. Rast3d_get_block() indexes the map's grid, not
     * the window, so every read adds these offsets. Row 0 is the north edge
     * and depth 0 the bottom, which is the direction of each offset. */
    int off_r, off_c, off_z;
    int tdx, tdy, tdz;
    /* common */
    int nbands, rows, cols;
    char **bandname;
    struct ivo_band_stats *stats;
    double total_global_var; /* sum over bands of sd^2 */
};

struct ivo_output {
    /* One pass writes nsizes maps: a 2D raster per window size, or one depth
     * of a 3D raster per window size when the input is a 3D raster and the
     * bands are kept separate. */
    int nsizes, is3d, perband, npass;
    int pass; /* band index of the running pass, 0 when aggregated */
    char *basename;
    int overwrite;
    char **name; /* nsizes names of the maps of the running pass */
    char **all;  /* every 2D map created, in creation order */
    int nall, nall_alloc;
    int *fd;            /* nsizes 2D descriptors, -1 when unused */
    RASTER3D_Map **m3d; /* nsizes 3D maps, opened once for the whole run */
    DCELL *rowbuf;      /* one region wide row buffer */
    FCELL *rowbuf3d;
};

/* A block of output cells plus the halo needed by the largest window. */
struct ivo_tile {
    int r0, c0;       /* first output row / column in the region */
    int nrows, ncols; /* output extent */
    int hrows, hcols; /* halo extent, = nrows + 2 * rmax, ncols + 2 * rmax */
    int nbres;        /* bands held resident in data[] */
    float *data;      /* nbres * hrows * hcols, standardised, NaN = null */
    float *norm;      /* hrows * hcols spectrum norms, NaN = incomplete */
    float *valid;     /* hrows * hcols, 1.0 complete spectrum, else 0.0 */
};

struct ivo_ctx {
    enum ivo_method method;
    enum ivo_aggregate agg;
    enum ivo_profile prof;
    enum ivo_normalize norm;
    int size[IVO_MAX_SIZES];
    int nsizes, rmax;
    int all_bands_resident; /* method needs the whole spectrum per pixel */
    int standardise;        /* moment methods work on (x - mu) / sd */
    int units_degrees;
    int fp16;
    double min_valid_frac;
    double min_norm;
    long memory_mb;
    int nprocs;
    const char *group_output; /* imagery group to build from the outputs */
    int profile_timing;       /* I_VARIANCE_OPENCL_PROFILE */
    struct ivo_input in;
    struct ivo_output out;
    void *ocl; /* struct ivo_ocl *, NULL on the host path */
};

/* input.c */
void ivo_input_open(struct ivo_ctx *ctx, const char *group,
                    const char *subgroup, const char *input3d);
void ivo_input_stats(struct ivo_ctx *ctx);
void ivo_input_close(struct ivo_ctx *ctx);
void ivo_tile_alloc(struct ivo_ctx *ctx, struct ivo_tile *t, int max_rows,
                    int max_cols);
void ivo_tile_free(struct ivo_tile *t);
void ivo_tile_read(struct ivo_ctx *ctx, struct ivo_tile *t, int band_first,
                   int nbands);
void ivo_tile_spectra(struct ivo_ctx *ctx, struct ivo_tile *t);
void ivo_choose_tile(struct ivo_ctx *ctx, int *tile_rows, int *tile_cols);

/* output.c */
void ivo_output_check(struct ivo_ctx *ctx, const char *basename, int overwrite);
void ivo_output_open(struct ivo_ctx *ctx, const char *basename, int overwrite);
void ivo_output_begin_pass(struct ivo_ctx *ctx, int pass, int npass);
void ivo_output_put(struct ivo_ctx *ctx, int isize, int row, const double *buf,
                    int ncols, int col0);
void ivo_output_end_pass(struct ivo_ctx *ctx);
void ivo_output_close(struct ivo_ctx *ctx);

/* compute.c, host reference path */
void ivo_host_box_moments(const float *band, int hrows, int hcols, int ncols,
                          int nrows, int rmax, int r, double *S);
void ivo_host_finalize(const struct ivo_ctx *ctx, const double *S, int npix,
                       double mu, double sd, double min_count, int accumulate,
                       double *out);
void ivo_host_box_plane(const float *src, int hrows, int hcols, int ncols,
                        int nrows, int rmax, int r, double *out);
void ivo_host_spherical(const struct ivo_ctx *ctx, const struct ivo_tile *t,
                        int r, double *out);
void ivo_host_med(const struct ivo_ctx *ctx, const struct ivo_tile *t, int r,
                  double *out);
void ivo_host_sam_mean(const struct ivo_ctx *ctx, const struct ivo_tile *t,
                       int r, double *out);
void ivo_host_det(const struct ivo_ctx *ctx, const struct ivo_tile *t, int r,
                  double *out);
void ivo_trace_finalize(const struct ivo_ctx *ctx, double *acc, int npix);

/* ocl.c */
int ivo_ocl_init(struct ivo_ctx *ctx);
void ivo_ocl_free(struct ivo_ctx *ctx);
void ivo_ocl_upload_band(struct ivo_ctx *ctx, const struct ivo_tile *t,
                         const float *plane);
void ivo_ocl_upload_spectra(struct ivo_ctx *ctx, const struct ivo_tile *t);
void ivo_ocl_zero_acc(struct ivo_ctx *ctx, int isize, int npix);
void ivo_ocl_moments(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                     int r, double mu, double sd, double min_count,
                     int accumulate);
void ivo_ocl_spherical(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                       int r);
void ivo_ocl_med(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                 int r);
void ivo_ocl_sam_mean(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                      int r);
void ivo_ocl_read(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                  double *out);
void ivo_ocl_report(const struct ivo_ctx *ctx);

#endif
