#! /bin/bash
mkdir -p nsys_reports
# Output to ./nsys_reports/rank_$N.nsys-rep
nsys profile \
    -o "./nsys_reports/all-finalnewN4_test.nsys-rep" \
    --mpi-impl openmpi  \
    --trace openmp,mpi,ucx,osrt,nvtx \
    $@

    #-o "./nsys_reports/rank_$PMI_RANK.nsys-rep" \


# if use mpi:
# #! /bin/bash
# mkdir -p nsys_reports
# # Output to ./nsys_reports/rank_$N.nsys-rep
# nsys profile \
#     -o "./nsys_reports/all-benchN1_n1.nsys-rep" \
#     --mpi-impl mpich  \
#     --trace mpi,ucx,osrt,nvtx \
#     $@

#     #-o "./nsys_reports/rank_$PMI_RANK.nsys-rep" \
#     # mpich if using mpi