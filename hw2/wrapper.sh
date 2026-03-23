#! /bin/bash
mkdir -p nsys_reports
# Output to ./nsys_reports/rank_$N.nsys-rep
nsys profile \
    -o "./nsys_reports/hw2b-35.nsys-rep" \
    --mpi-impl openmpi  \
    --trace openmp,mpi,ucx,osrt,nvtx \
    $@

    #-o "./nsys_reports/rank_$PMI_RANK.nsys-rep" \