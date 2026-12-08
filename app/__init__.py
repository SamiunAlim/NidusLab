"""PDF chatbot for Machine_Learning_Essentials.pdf."""

import os

# Limit BLAS/OpenMP threads before numpy/torch load. With the default (one
# thread per CPU core) OpenBLAS failed to allocate memory on a 8 GB laptop;
# the workload here is tiny, so a few threads lose nothing.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")
