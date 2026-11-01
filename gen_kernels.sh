#!/bin/sh
# Regenerate kernels.h (a C string literal) from kernels.cl.
# Run after every edit of kernels.cl and commit both files.
set -e
cd "$(dirname "$0")"
{
    printf '/* Generated from kernels.cl by gen_kernels.sh -- do not edit. */\n'
    printf '#ifndef IVO_KERNELS_H\n#define IVO_KERNELS_H\n\n'
    printf 'static const char *ivo_kernel_source =\n'
    sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/^/    "/' -e 's/$/\\n"/' kernels.cl
    printf '    ;\n\n#endif\n'
} > kernels.h
echo "kernels.h regenerated from kernels.cl"
