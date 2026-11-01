/*
 * MODULE:    i.variance.opencl
 * AUTHOR(S): Yann Chemin
 * PURPOSE:   OpenCL back end: device discovery, a device profile that drives
 *            buffer and transfer strategy, and the kernel launches.
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include <grass/glocale.h>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include "kernels.h"
#include "local.h"

#define IVO_NKERN 8

struct ivo_ocl {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel k_box_h_moments, k_box_h_plane, k_box_h_unit, k_box_v;
    cl_kernel k_finalize, k_sph_accum, k_sph_final, k_med, k_sam_mean;

    cl_mem d_band;  /* nb_dev * hpix, float or half */
    cl_mem d_norm;  /* hpix */
    cl_mem d_valid; /* hpix */
    cl_mem d_ph;    /* nplanes * hrows * ncols */
    cl_mem d_box;   /* nplanes * nrows * ncols */
    cl_mem d_acc;   /* nsizes * npix */
    cl_mem d_cnt;   /* npix */

    int nb_dev;  /* bands the device buffer holds */
    int nplanes; /* planes the box buffers hold */
    size_t hpix_max, npix_max;
    int unified;
    int zero_copy; /* map instead of copy on unified memory */
    char name[256], vendor[128];
    cl_ulong gmem, max_alloc, lmem;
    cl_uint cus;
    int fp16_ext;
    enum ivo_profile prof;

    /* profiling */
    int timing;
    double t_kern[IVO_NKERN];
    long n_kern[IVO_NKERN];
    double bytes_up, bytes_down;
    double t_up, t_down;
};

static const char *kern_label[IVO_NKERN] = {
    "box_h_moments", "box_h_plane", "box_h_unit", "box_v",
    "finalize",      "sph_accum",   "med/sam",    "sph_final"};

static double wallclock(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

static void ck(cl_int err, const char *what)
{
    if (err != CL_SUCCESS)
        G_fatal_error(_("OpenCL error %d in %s"), (int)err, what);
}

/* Half precision store, used only for the band buffer of the angular
 * measures: unit vector components live in [-1, 1], where fp16 keeps about
 * 3e-4 relative, far below any real spectral signal, and halves the traffic
 * on the memory bound pass. */
static unsigned short f32_to_f16(float f)
{
    unsigned int x;
    unsigned int sign, exp, man;

    memcpy(&x, &f, sizeof(x));
    sign = (x >> 16) & 0x8000u;
    exp = (x >> 23) & 0xffu;
    man = x & 0x7fffffu;

    if (exp == 255)
        return (unsigned short)(sign | 0x7c00u | (man ? 0x200u : 0u));
    if (exp > 142)
        return (unsigned short)(sign | 0x7bffu); /* clamp to max normal */
    if (exp < 113) {
        if (exp < 103)
            return (unsigned short)sign;
        man |= 0x800000u;
        man >>= (126 - exp);
        return (unsigned short)(sign | man);
    }
    return (unsigned short)(sign | ((exp - 112) << 10) | (man >> 13));
}

static enum ivo_profile classify(cl_device_id dev)
{
    cl_device_type type = 0;
    cl_bool unified = CL_FALSE;

    clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                    &unified, NULL);
    if (type & CL_DEVICE_TYPE_CPU)
        return IVO_PROF_CPU;
    return unified ? IVO_PROF_IGPU : IVO_PROF_DGPU;
}

static int pick_device(struct ivo_ocl *o, enum ivo_profile want)
{
    cl_platform_id plats[16];
    cl_uint nplat = 0, i, j, nd;
    cl_device_id devs[16];
    cl_device_id best = NULL;
    cl_platform_id best_plat = NULL;
    cl_uint best_cus = 0;
    enum ivo_profile best_prof = IVO_PROF_CPU;

    if (clGetPlatformIDs(16, plats, &nplat) != CL_SUCCESS || nplat == 0)
        return 0;

    for (i = 0; i < nplat; i++) {
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
            CL_SUCCESS)
            continue;
        for (j = 0; j < nd; j++) {
            enum ivo_profile p = classify(devs[j]);
            cl_uint cus = 0;

            clGetDeviceInfo(devs[j], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus),
                            &cus, NULL);
            /* egpu is a link property the runtime does not expose, so it is
             * only ever reached by an explicit request and then behaves like
             * a discrete device with overlapped transfers. */
            if (want == IVO_PROF_EGPU && p != IVO_PROF_DGPU)
                continue;
            if (want != IVO_PROF_AUTO && want != IVO_PROF_EGPU && p != want)
                continue;
            /* auto never picks a CPU device: the host reference path beats
             * GPU shaped kernels on a CPU runtime. */
            if (want == IVO_PROF_AUTO && p == IVO_PROF_CPU)
                continue;
            if (best == NULL ||
                (want == IVO_PROF_AUTO && p == IVO_PROF_DGPU &&
                 best_prof != IVO_PROF_DGPU) ||
                (p == best_prof && cus > best_cus)) {
                best = devs[j];
                best_plat = plats[i];
                best_cus = cus;
                best_prof = p;
            }
        }
    }
    if (best == NULL)
        return 0;

    o->device = best;
    o->platform = best_plat;
    o->prof = want == IVO_PROF_EGPU ? IVO_PROF_EGPU : best_prof;
    o->cus = best_cus;
    clGetDeviceInfo(best, CL_DEVICE_NAME, sizeof(o->name), o->name, NULL);
    clGetDeviceInfo(best, CL_DEVICE_VENDOR, sizeof(o->vendor), o->vendor, NULL);
    clGetDeviceInfo(best, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(o->gmem), &o->gmem,
                    NULL);
    clGetDeviceInfo(best, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(o->max_alloc),
                    &o->max_alloc, NULL);
    clGetDeviceInfo(best, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(o->lmem), &o->lmem,
                    NULL);
    {
        cl_bool u = CL_FALSE;
        char ext[4096] = "";

        clGetDeviceInfo(best, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(u), &u,
                        NULL);
        o->unified = u == CL_TRUE;
        clGetDeviceInfo(best, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, NULL);
        o->fp16_ext = strstr(ext, "cl_khr_fp16") != NULL;
    }
    /* Unified memory earns mapped transfers, but not host allocated buffers:
     * letting the driver place them measured faster on Intel iGPUs. */
    o->zero_copy = o->unified;
    return 1;
}

int ivo_ocl_init(struct ivo_ctx *ctx)
{
    struct ivo_ocl *o = G_calloc(1, sizeof(struct ivo_ocl));
    cl_int err;
    char opts[128];
    size_t hpix, npix, pmax;
    int tile_rows, tile_cols;

    if (!pick_device(o, ctx->prof)) {
        G_free(o);
        return 0;
    }

    if (ctx->fp16 && !o->fp16_ext)
        G_verbose_message(
            _("Device reports no cl_khr_fp16; half storage still works "
              "through vload_half, arithmetic stays single precision"));

    o->context = clCreateContext(NULL, 1, &o->device, NULL, NULL, &err);
    ck(err, "clCreateContext");
    o->queue = clCreateCommandQueue(o->context, o->device, 0, &err);
    ck(err, "clCreateCommandQueue");

    {
        const char *src = ivo_kernel_source;
        char *filesrc = NULL;
        const char *path = getenv("I_VARIANCE_OPENCL_KERNELS");

        if (path != NULL) {
            FILE *fp = fopen(path, "rb");
            long len;

            if (fp == NULL)
                G_fatal_error(_("Unable to read kernel file <%s>"), path);
            fseek(fp, 0, SEEK_END);
            len = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            filesrc = G_malloc(len + 1);
            if (fread(filesrc, 1, len, fp) != (size_t)len)
                G_fatal_error(_("Unable to read kernel file <%s>"), path);
            filesrc[len] = '\0';
            fclose(fp);
            src = filesrc;
            G_verbose_message(_("Using kernels from <%s>"), path);
        }
        o->program = clCreateProgramWithSource(o->context, 1, &src, NULL, &err);
        ck(err, "clCreateProgramWithSource");
        if (filesrc != NULL)
            G_free(filesrc);
    }

    snprintf(opts, sizeof(opts), "-cl-std=CL1.2 -cl-mad-enable%s",
             ctx->fp16 ? " -DIVO_FP16" : "");
    err = clBuildProgram(o->program, 1, &o->device, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t len = 0;
        char *log;

        clGetProgramBuildInfo(o->program, o->device, CL_PROGRAM_BUILD_LOG, 0,
                              NULL, &len);
        log = G_malloc(len + 1);
        clGetProgramBuildInfo(o->program, o->device, CL_PROGRAM_BUILD_LOG, len,
                              log, NULL);
        log[len] = '\0';
        G_fatal_error(_("OpenCL kernel build failed on <%s>:\n%s"), o->name,
                      log);
    }

#define GETK(f, n)                                  \
    do {                                            \
        o->f = clCreateKernel(o->program, n, &err); \
        ck(err, "clCreateKernel " n);               \
    } while (0)
    GETK(k_box_h_moments, "box_h_moments");
    GETK(k_box_h_plane, "box_h_plane");
    GETK(k_box_h_unit, "box_h_unit");
    GETK(k_box_v, "box_v");
    GETK(k_finalize, "finalize_moments");
    GETK(k_sph_accum, "sph_accum");
    GETK(k_sph_final, "sph_final");
    GETK(k_med, "med");
    GETK(k_sam_mean, "sam_mean");
#undef GETK

    ivo_choose_tile(ctx, &tile_rows, &tile_cols);
    hpix = (size_t)(tile_rows + 2 * ctx->rmax) * (tile_cols + 2 * ctx->rmax);
    npix = (size_t)tile_rows * tile_cols;
    o->hpix_max = hpix;
    o->npix_max = npix;

    /* How many bands the device holds at once. The angular measures need the
     * whole spectrum for every neighbour, so they take all of them; the
     * spherical variance only needs a chunk, because the resultant is built
     * from a sum over bands of squared band sums. */
    if (ctx->method == IVO_MED || ctx->method == IVO_SAM_MEAN)
        o->nb_dev = ctx->in.nbands;
    else if (ctx->method == IVO_SPHERICAL) {
        size_t per_band = hpix * (ctx->fp16 ? 2 : 4) +
                          (size_t)(tile_rows + 2 * ctx->rmax) * tile_cols * 4 +
                          npix * 4;
        size_t budget =
            (size_t)(o->max_alloc < o->gmem / 2 ? o->max_alloc : o->gmem / 2);

        o->nb_dev = (int)(budget / per_band);
        if (o->nb_dev < 1)
            o->nb_dev = 1;
        if (o->nb_dev > ctx->in.nbands)
            o->nb_dev = ctx->in.nbands;
    }
    else
        o->nb_dev = 1;

    pmax = o->nb_dev > 5 ? (size_t)o->nb_dev : 5;
    o->nplanes = (int)pmax;

    {
        size_t band_bytes = (size_t)o->nb_dev * hpix * (ctx->fp16 ? 2 : 4);
        size_t ph_bytes =
            pmax * (size_t)(tile_rows + 2 * ctx->rmax) * tile_cols * 4;
        size_t box_bytes = pmax * npix * 4;

        if (band_bytes > o->max_alloc)
            G_fatal_error(
                _("A tile of %d band(s) needs %.1f MB, above the device "
                  "maximum allocation of %.1f MB; lower memory= so the tile "
                  "shrinks, or reduce size="),
                o->nb_dev, band_bytes / 1048576.0, o->max_alloc / 1048576.0);

        o->d_band = clCreateBuffer(o->context, CL_MEM_READ_ONLY, band_bytes,
                                   NULL, &err);
        ck(err, "d_band");
        o->d_norm =
            clCreateBuffer(o->context, CL_MEM_READ_ONLY, hpix * 4, NULL, &err);
        ck(err, "d_norm");
        o->d_valid =
            clCreateBuffer(o->context, CL_MEM_READ_ONLY, hpix * 4, NULL, &err);
        ck(err, "d_valid");
        o->d_ph =
            clCreateBuffer(o->context, CL_MEM_READ_WRITE, ph_bytes, NULL, &err);
        ck(err, "d_ph");
        o->d_box = clCreateBuffer(o->context, CL_MEM_READ_WRITE, box_bytes,
                                  NULL, &err);
        ck(err, "d_box");
        o->d_acc = clCreateBuffer(o->context, CL_MEM_READ_WRITE,
                                  (size_t)ctx->nsizes * npix * 4, NULL, &err);
        ck(err, "d_acc");
        o->d_cnt =
            clCreateBuffer(o->context, CL_MEM_READ_WRITE, npix * 4, NULL, &err);
        ck(err, "d_cnt");
    }

    o->timing = ctx->profile_timing;
    ctx->ocl = o;
    ctx->prof = o->prof;
    G_verbose_message(
        _("OpenCL device <%s> (%s), profile %s: %u compute units, %.1f GB "
          "global, %.1f MB max allocation, unified memory %s, %d band(s) "
          "resident on device"),
        o->name, o->vendor,
        o->prof == IVO_PROF_IGPU
            ? "igpu"
            : (o->prof == IVO_PROF_DGPU
                   ? "dgpu"
                   : (o->prof == IVO_PROF_EGPU ? "egpu" : "cpu")),
        o->cus, o->gmem / 1073741824.0, o->max_alloc / 1048576.0,
        o->unified ? "yes" : "no", o->nb_dev);
    return 1;
}

static void run(struct ivo_ocl *o, cl_kernel k, int dim, const size_t *gws,
                int slot)
{
    cl_int err;
    double t0 = 0.0;
    size_t g[3] = {1, 1, 1};
    size_t lws[3] = {64, 1, 1};
    int i;

    /* Round the fastest moving dimension up to the work group size so a group
     * covers consecutive columns and its reads coalesce. The kernels bounds
     * check, so the extra items simply return. */
    for (i = 0; i < dim; i++)
        g[i] = gws[i];
    g[0] = ((gws[0] + lws[0] - 1) / lws[0]) * lws[0];

    if (o->timing)
        t0 = wallclock();
    err = clEnqueueNDRangeKernel(o->queue, k, dim, NULL, g, lws, 0, NULL, NULL);
    ck(err, "clEnqueueNDRangeKernel");
    if (o->timing) {
        /* Event timestamps are unreliable on some drivers (rusticl iris), so
         * the profiling switch times with clFinish and the wall clock. */
        ck(clFinish(o->queue), "clFinish");
        o->t_kern[slot] += wallclock() - t0;
    }
    o->n_kern[slot]++;
}

static void upload(struct ivo_ocl *o, cl_mem buf, const void *src, size_t bytes)
{
    double t0 = wallclock();

    if (o->zero_copy) {
        cl_int err;
        void *p = clEnqueueMapBuffer(o->queue, buf, CL_TRUE, CL_MAP_WRITE, 0,
                                     bytes, 0, NULL, NULL, &err);

        ck(err, "clEnqueueMapBuffer");
        memcpy(p, src, bytes);
        ck(clEnqueueUnmapMemObject(o->queue, buf, p, 0, NULL, NULL),
           "clEnqueueUnmapMemObject");
        ck(clFinish(o->queue), "clFinish(map)");
    }
    else
        ck(clEnqueueWriteBuffer(o->queue, buf, CL_TRUE, 0, bytes, src, 0, NULL,
                                NULL),
           "clEnqueueWriteBuffer");
    o->bytes_up += bytes;
    o->t_up += wallclock() - t0;
}

static void download(struct ivo_ocl *o, cl_mem buf, size_t offset, void *dst,
                     size_t bytes)
{
    double t0 = wallclock();

    ck(clEnqueueReadBuffer(o->queue, buf, CL_TRUE, offset, bytes, dst, 0, NULL,
                           NULL),
       "clEnqueueReadBuffer");
    o->bytes_down += bytes;
    o->t_down += wallclock() - t0;
}

/* Copy one band plane to the device, converting to half when asked. */
static void put_band(struct ivo_ctx *ctx, const struct ivo_tile *t,
                     const float *plane, int slot)
{
    struct ivo_ocl *o = ctx->ocl;
    size_t hpix = (size_t)t->hrows * t->hcols;
    double t0 = wallclock();

    if (ctx->fp16) {
        unsigned short *h = G_malloc(hpix * sizeof(unsigned short));
        size_t i;

        for (i = 0; i < hpix; i++)
            h[i] = f32_to_f16(plane[i]);
        ck(clEnqueueWriteBuffer(o->queue, o->d_band, CL_TRUE,
                                (size_t)slot * hpix * 2, hpix * 2, h, 0, NULL,
                                NULL),
           "put_band(half)");
        G_free(h);
        o->bytes_up += hpix * 2;
    }
    else {
        ck(clEnqueueWriteBuffer(o->queue, o->d_band, CL_TRUE,
                                (size_t)slot * hpix * 4, hpix * 4, plane, 0,
                                NULL, NULL),
           "put_band");
        o->bytes_up += hpix * 4;
    }
    o->t_up += wallclock() - t0;
}

void ivo_ocl_upload_band(struct ivo_ctx *ctx, const struct ivo_tile *t,
                         const float *plane)
{
    put_band(ctx, t, plane, 0);
}

void ivo_ocl_upload_spectra(struct ivo_ctx *ctx, const struct ivo_tile *t)
{
    struct ivo_ocl *o = ctx->ocl;
    size_t hpix = (size_t)t->hrows * t->hcols;
    int b;

    upload(o, o->d_norm, t->norm, hpix * 4);
    upload(o, o->d_valid, t->valid, hpix * 4);
    if (ctx->method == IVO_MED || ctx->method == IVO_SAM_MEAN)
        for (b = 0; b < ctx->in.nbands; b++)
            put_band(ctx, t, t->data + (size_t)b * hpix, b);
}

#define SETI(k, n, v)                                                       \
    do {                                                                    \
        int tmp_ = (v);                                                     \
        ck(clSetKernelArg((k), (n), sizeof(int), &tmp_), "clSetKernelArg"); \
    } while (0)
#define SETF(k, n, v)                                                         \
    do {                                                                      \
        float tmp_ = (float)(v);                                              \
        ck(clSetKernelArg((k), (n), sizeof(float), &tmp_), "clSetKernelArg"); \
    } while (0)
#define SETM(k, n, v) \
    ck(clSetKernelArg((k), (n), sizeof(cl_mem), &(v)), "clSetKernelArg")

/* Box sums of the count plane into d_cnt. */
static void box_count(struct ivo_ctx *ctx, const struct ivo_tile *t, int r)
{
    struct ivo_ocl *o = ctx->ocl;
    size_t gws[3];

    SETM(o->k_box_h_plane, 0, o->d_valid);
    SETM(o->k_box_h_plane, 1, o->d_ph);
    SETI(o->k_box_h_plane, 2, t->hrows);
    SETI(o->k_box_h_plane, 3, t->hcols);
    SETI(o->k_box_h_plane, 4, t->ncols);
    SETI(o->k_box_h_plane, 5, ctx->rmax);
    SETI(o->k_box_h_plane, 6, r);
    SETI(o->k_box_h_plane, 7, 1);
    gws[0] = t->ncols;
    gws[1] = t->hrows;
    gws[2] = 1;
    run(o, o->k_box_h_plane, 3, gws, 1);

    SETM(o->k_box_v, 0, o->d_ph);
    SETM(o->k_box_v, 1, o->d_cnt);
    SETI(o->k_box_v, 2, t->hrows);
    SETI(o->k_box_v, 3, t->ncols);
    SETI(o->k_box_v, 4, t->nrows);
    SETI(o->k_box_v, 5, ctx->rmax);
    SETI(o->k_box_v, 6, r);
    SETI(o->k_box_v, 7, 1);
    gws[0] = t->ncols;
    gws[1] = 1;
    run(o, o->k_box_v, 2, gws, 3);
}

void ivo_ocl_moments(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                     int r, double mu, double sd, double min_count,
                     int accumulate)
{
    struct ivo_ocl *o = ctx->ocl;
    size_t gws[3];
    size_t npix = (size_t)t->nrows * t->ncols;
    cl_int err;
    cl_mem sub;
    cl_buffer_region reg;

    SETM(o->k_box_h_moments, 0, o->d_band);
    SETM(o->k_box_h_moments, 1, o->d_ph);
    SETI(o->k_box_h_moments, 2, t->hrows);
    SETI(o->k_box_h_moments, 3, t->hcols);
    SETI(o->k_box_h_moments, 4, t->ncols);
    SETI(o->k_box_h_moments, 5, ctx->rmax);
    SETI(o->k_box_h_moments, 6, r);
    gws[0] = t->ncols;
    gws[1] = t->hrows;
    run(o, o->k_box_h_moments, 2, gws, 0);

    SETM(o->k_box_v, 0, o->d_ph);
    SETM(o->k_box_v, 1, o->d_box);
    SETI(o->k_box_v, 2, t->hrows);
    SETI(o->k_box_v, 3, t->ncols);
    SETI(o->k_box_v, 4, t->nrows);
    SETI(o->k_box_v, 5, ctx->rmax);
    SETI(o->k_box_v, 6, r);
    SETI(o->k_box_v, 7, 5);
    gws[0] = t->ncols;
    gws[1] = 5;
    run(o, o->k_box_v, 2, gws, 3);

    reg.origin = (size_t)isize * npix * 4;
    reg.size = npix * 4;
    sub = clCreateSubBuffer(o->d_acc, CL_MEM_READ_WRITE,
                            CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
    ck(err, "clCreateSubBuffer");

    SETM(o->k_finalize, 0, o->d_box);
    SETM(o->k_finalize, 1, sub);
    SETI(o->k_finalize, 2, (int)npix);
    SETI(o->k_finalize, 3, (int)ctx->method);
    SETF(o->k_finalize, 4, mu);
    SETF(o->k_finalize, 5, sd);
    SETF(o->k_finalize, 6, min_count);
    SETI(o->k_finalize, 7, accumulate);
    gws[0] = npix;
    run(o, o->k_finalize, 1, gws, 4);
    clReleaseMemObject(sub);
}

void ivo_ocl_zero_acc(struct ivo_ctx *ctx, int isize, int npix)
{
    struct ivo_ocl *o = ctx->ocl;
    float *z = G_calloc(npix, sizeof(float));
    double t0 = wallclock();

    ck(clEnqueueWriteBuffer(o->queue, o->d_acc, CL_TRUE,
                            (size_t)isize * npix * 4, (size_t)npix * 4, z, 0,
                            NULL, NULL),
       "zero d_acc");
    o->bytes_up += (size_t)npix * 4;
    o->t_up += wallclock() - t0;
    G_free(z);
}

void ivo_ocl_spherical(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                       int r)
{
    struct ivo_ocl *o = ctx->ocl;
    size_t npix = (size_t)t->nrows * t->ncols;
    size_t hpix = (size_t)t->hrows * t->hcols;
    size_t gws[3];
    int first;
    double min_count = ctx->min_valid_frac * (2 * r + 1) * (2 * r + 1);
    cl_int err;
    cl_mem sub;
    cl_buffer_region reg;

    if (min_count < 2.0)
        min_count = 2.0;

    box_count(ctx, t, r);
    ivo_ocl_zero_acc(ctx, isize, (int)npix);

    reg.origin = (size_t)isize * npix * 4;
    reg.size = npix * 4;
    sub = clCreateSubBuffer(o->d_acc, CL_MEM_READ_WRITE,
                            CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
    ck(err, "clCreateSubBuffer");

    for (first = 0; first < ctx->in.nbands; first += o->nb_dev) {
        int nb = ctx->in.nbands - first;
        int b;

        if (nb > o->nb_dev)
            nb = o->nb_dev;
        for (b = 0; b < nb; b++)
            put_band(ctx, t, t->data + (size_t)(first + b) * hpix, b);

        SETM(o->k_box_h_unit, 0, o->d_band);
        SETM(o->k_box_h_unit, 1, o->d_norm);
        SETM(o->k_box_h_unit, 2, o->d_valid);
        SETM(o->k_box_h_unit, 3, o->d_ph);
        SETI(o->k_box_h_unit, 4, t->hrows);
        SETI(o->k_box_h_unit, 5, t->hcols);
        SETI(o->k_box_h_unit, 6, t->ncols);
        SETI(o->k_box_h_unit, 7, ctx->rmax);
        SETI(o->k_box_h_unit, 8, r);
        SETI(o->k_box_h_unit, 9, nb);
        gws[0] = t->ncols;
        gws[1] = t->hrows;
        gws[2] = nb;
        run(o, o->k_box_h_unit, 3, gws, 2);

        SETM(o->k_box_v, 0, o->d_ph);
        SETM(o->k_box_v, 1, o->d_box);
        SETI(o->k_box_v, 2, t->hrows);
        SETI(o->k_box_v, 3, t->ncols);
        SETI(o->k_box_v, 4, t->nrows);
        SETI(o->k_box_v, 5, ctx->rmax);
        SETI(o->k_box_v, 6, r);
        SETI(o->k_box_v, 7, nb);
        gws[0] = t->ncols;
        gws[1] = nb;
        run(o, o->k_box_v, 2, gws, 3);

        SETM(o->k_sph_accum, 0, o->d_box);
        SETM(o->k_sph_accum, 1, sub);
        SETI(o->k_sph_accum, 2, (int)npix);
        SETI(o->k_sph_accum, 3, nb);
        gws[0] = npix;
        run(o, o->k_sph_accum, 1, gws, 5);
    }

    SETM(o->k_sph_final, 0, sub);
    SETM(o->k_sph_final, 1, o->d_cnt);
    SETM(o->k_sph_final, 2, sub);
    SETI(o->k_sph_final, 3, (int)npix);
    SETF(o->k_sph_final, 4, min_count);
    SETI(o->k_sph_final, 5, ctx->units_degrees);
    gws[0] = npix;
    run(o, o->k_sph_final, 1, gws, 7);
    clReleaseMemObject(sub);
}

static void direct_kernel(struct ivo_ctx *ctx, const struct ivo_tile *t,
                          int isize, int r, int is_sam)
{
    struct ivo_ocl *o = ctx->ocl;
    size_t npix = (size_t)t->nrows * t->ncols;
    size_t gws[2];
    double min_count = ctx->min_valid_frac * (2 * r + 1) * (2 * r + 1);
    cl_kernel k = is_sam ? o->k_sam_mean : o->k_med;
    cl_int err;
    cl_mem sub;
    cl_buffer_region reg;
    int a = 0;

    if (min_count < 2.0)
        min_count = 2.0;

    reg.origin = (size_t)isize * npix * 4;
    reg.size = npix * 4;
    sub = clCreateSubBuffer(o->d_acc, CL_MEM_READ_WRITE,
                            CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
    ck(err, "clCreateSubBuffer");

    SETM(k, a++, o->d_band);
    if (is_sam)
        SETM(k, a++, o->d_norm);
    SETM(k, a++, o->d_valid);
    SETM(k, a++, sub);
    SETI(k, a++, t->hrows);
    SETI(k, a++, t->hcols);
    SETI(k, a++, t->ncols);
    SETI(k, a++, t->nrows);
    SETI(k, a++, ctx->rmax);
    SETI(k, a++, r);
    SETI(k, a++, ctx->in.nbands);
    SETF(k, a++, min_count);
    if (is_sam)
        SETI(k, a++, ctx->units_degrees);

    gws[0] = t->ncols;
    gws[1] = t->nrows;
    run(o, k, 2, gws, 6);
    clReleaseMemObject(sub);
}

void ivo_ocl_med(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                 int r)
{
    direct_kernel(ctx, t, isize, r, 0);
}

void ivo_ocl_sam_mean(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                      int r)
{
    direct_kernel(ctx, t, isize, r, 1);
}

void ivo_ocl_read(struct ivo_ctx *ctx, const struct ivo_tile *t, int isize,
                  double *out)
{
    struct ivo_ocl *o = ctx->ocl;
    size_t npix = (size_t)t->nrows * t->ncols;
    float *tmp = G_malloc(npix * sizeof(float));
    size_t i;

    download(o, o->d_acc, (size_t)isize * npix * 4, tmp, npix * 4);
    for (i = 0; i < npix; i++)
        out[i] = tmp[i];
    G_free(tmp);
}

void ivo_ocl_report(const struct ivo_ctx *ctx)
{
    const struct ivo_ocl *o = ctx->ocl;
    int i;
    double total = 0.0;

    if (!ctx->profile_timing)
        return;

    for (i = 0; i < IVO_NKERN; i++)
        total += o->t_kern[i];

    fprintf(stderr, "i.variance.opencl profile, device <%s>\n", o->name);
    for (i = 0; i < IVO_NKERN; i++)
        if (o->n_kern[i] > 0)
            fprintf(stderr, "  %-14s %8ld calls %9.3f s\n", kern_label[i],
                    o->n_kern[i], o->t_kern[i]);
    fprintf(stderr, "  %-14s %8s %9.3f s\n", "kernels total", "", total);
    fprintf(stderr, "  host to device %8.1f MB %9.3f s  %7.2f GB/s\n",
            o->bytes_up / 1048576.0, o->t_up,
            o->t_up > 0.0 ? o->bytes_up / o->t_up / 1e9 : 0.0);
    fprintf(stderr, "  device to host %8.1f MB %9.3f s  %7.2f GB/s\n",
            o->bytes_down / 1048576.0, o->t_down,
            o->t_down > 0.0 ? o->bytes_down / o->t_down / 1e9 : 0.0);
}

void ivo_ocl_free(struct ivo_ctx *ctx)
{
    struct ivo_ocl *o = ctx->ocl;

    if (o == NULL)
        return;
    clReleaseMemObject(o->d_band);
    clReleaseMemObject(o->d_norm);
    clReleaseMemObject(o->d_valid);
    clReleaseMemObject(o->d_ph);
    clReleaseMemObject(o->d_box);
    clReleaseMemObject(o->d_acc);
    clReleaseMemObject(o->d_cnt);
    clReleaseKernel(o->k_box_h_moments);
    clReleaseKernel(o->k_box_h_plane);
    clReleaseKernel(o->k_box_h_unit);
    clReleaseKernel(o->k_box_v);
    clReleaseKernel(o->k_finalize);
    clReleaseKernel(o->k_sph_accum);
    clReleaseKernel(o->k_sph_final);
    clReleaseKernel(o->k_med);
    clReleaseKernel(o->k_sam_mean);
    clReleaseProgram(o->program);
    clReleaseCommandQueue(o->queue);
    clReleaseContext(o->context);
    G_free(o);
    ctx->ocl = NULL;
}
