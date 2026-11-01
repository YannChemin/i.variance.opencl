MODULE_TOPDIR = ../..

PGM = i.variance.opencl

LIBES = $(RASTER3DLIB) $(IMAGERYLIB) $(RASTERLIB) $(GISLIB) $(MATHLIB)
DEPENDENCIES = $(RASTER3DDEP) $(IMAGERYDEP) $(RASTERDEP) $(GISDEP)

EXTRA_INC = $(OCLINCPATH) $(OPENMP_INCPATH)
EXTRA_CFLAGS = -std=c11 -DCL_TARGET_OPENCL_VERSION=120 $(OPENMP_CFLAGS)
EXTRA_LIBS = $(OCLLIBPATH) $(OCLLIB) $(OPENMP_LIBPATH) $(OPENMP_LIB)

include $(MODULE_TOPDIR)/include/Make/Module.make

default: cmd

# kernels.h is the committed C-string form of kernels.cl, so the binary is
# self-contained and needs no runtime lookup of an etc/ file. Regenerate it
# after editing kernels.cl; I_VARIANCE_OPENCL_KERNELS overrides it at run
# time for development.
kernels:
	./gen_kernels.sh

.PHONY: kernels
