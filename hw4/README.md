---
title: Parallel Programming HW4
tags: [PP]

---

# Parallel Programming HW4 - FlashAttention

# 0. SPEC
This assignment focuses on implementing the forward pass of the FlashAttention. You will gain an understanding of how efficient attention mechanisms work and how CUDA can be utilized to accelerate them. In this assignment, you will realize the performance benefits of optimizing the attention computation on GPUs. Finally, you are encouraged to explore and apply additional optimization strategies to maximize performance .

* REQUIREMENTS
In this assignment, you are asked to implement a CUDA-based program for the forward pass of the FlashAttention.
  - Your implementation must leverage CUDA to compute the forward pass of
  FlashAttention.
  - You need to implement using the core concepts of the FlashAttention algorithm,
  including kernel fusion and tiling techniques.
  - You are encouraged to optimize program performance by adjusting the data
  replacement and parallelism levels.
  - The program must correctly handle memory management, kernel launches, and
  ensure the correctness of the attention computation.



# 1. Implementation

## 1-1 Basic:
* the Attention flow is followed in lab
<img src="../images/hw4_11.png" width = "400">

step1: $S=QK^T$
step2: $P$ is to normalize the row
step3: $O=PV$ final output of  weighted sum of the value vectors 

* Note: the d constant is also dim, as in most transformer architectures (like BERT or GPT), the embedding dimension d = dmodel (the constant to be sqrt)
## 1-2 Optimization implementation (Tile Algorithm)



* **Tile Algorithm for matrix multiplication**
As in the step 1 $S=QK^T$ and step 3 $O=PV$, it involves a lots of matrix multiplication -> use Tile Algorithm to move block(TILE) of A B matrix to the SMEM -> to reduce the access to the global memory -> which increase speed

the lecture slide perfectly illustrate it:
<img src="../images/hw4_12.png" width = "400">

* TILE size setup
from the spec below, we have
- Maximum number of threads per block = 1024
- shared memomory / per block = 49 KB (49152 B).
-> we set the TILE = 16 * 16, so each TB can have 4 TILES, make it more efficiently to dispatch the job among SM

* in step2: $P$ is to normalize the row, use regular formula in global memory

# 2. Profiling Results

```
srun -p nvidia -N1 -n1 --gres=gpu:1 nvprof --metrics achieved_occupancy,sm_efficiency,shared_load_throughput,shared_store_throughput,gld_throughput,gst_throughput,inst_integer ./hw3-2 ./testcases/c20.1 ./c20.1.out
```
![image](../images/hw4_2.png)


see the function ```matmul``` especially
1. occupancy: 
the ratio of active warps on an SM to the maximum number of active warps supported by the SM [link](<https://docs.nvidia.com/gameworks/content/developertools/desktop/analysis/report/cudaexperiments/kernellevel/achievedoccupancy.htm>)
2. sm efficiency: 
as we desing the SMEM usage to make the heaviest calculation of matrix multiplication be **almost 100% usage**.
3. shared memory load/store throughput:
can see **the throughput is 11 times than global's**, so calculating at the SMEM level is very important.
4. global load/store throughput:
Load throughput 233GB/s compared to the 1080 memory bandwith (320GB/s) it's close to 1, which is ideal.



# 3. Experiemental Analysis

* Test case chosen: t18  (B,N,d) = (300,1024,64)

## 3-1 System Spec

to run deviceQuery.cpp. It's important to programm to align with hardware spec
<font size=0.1>
```
  CUDA Driver Version / Runtime Version          12.6 / 12.6
  CUDA Capability Major/Minor version number:    6.1
  Total amount of global memory:                 8107 MBytes (8500871168 bytes)
  (20) Multiprocessors, (128) CUDA Cores/MP:     2560 CUDA Cores
  GPU Max Clock rate:                            1734 MHz (1.73 GHz)
  Memory Clock rate:                             5005 Mhz
  Memory Bus Width:                              256-bit
  L2 Cache Size:                                 2097152 bytes
  Maximum Texture Dimension Size (x,y,z)         1D=(131072), 2D=(131072, 65536), 3D=(16384, 16384, 16384)
  Maximum Layered 1D Texture Size, (num) layers  1D=(32768), 2048 layers
  Maximum Layered 2D Texture Size, (num) layers  2D=(32768, 32768), 2048 layers
  Total amount of constant memory:               65536 bytes(
  Total amount of shared memory per block:       49152 bytes
  Total number of registers available per block: 65536
  Warp size:                                     32
  Maximum number of threads per multiprocessor:  2048
  Maximum number of threads per block:           1024
  Max dimension size of a thread block (x,y,z): (1024, 1024, 64)
  Max dimension size of a grid size    (x,y,z): (2147483647, 65535, 65535)
  Maximum memory pitch:                          2147483647 bytes
  Texture alignment:                             512 bytes
  Concurrent copy and kernel execution:          Yes with 2 copy engine(s)
  Run time limit on kernels:                     No
  Integrated GPU sharing Host Memory:            No
  Support host page-locked memory mapping:       Yes
  Alignment requirement for Surfaces:            Yes
  Device has ECC support:                        Disabled
  Device supports Unified Addressing (UVA):      Yes
  Supports Cooperative Kernel Launch:            Yes
  Supports MultiDevice Co-op Kernel Launch:      Yes
  Device PCI Domain ID / Bus ID / location ID:   0 / 0 / 1
```
</font>





## 3-2 Result

the sequential version run time is too long to calculate to compare, see the time distribution for analysis instead

for optimized version, the time is 0.292686s



## 3-3 Time Distribution
use nsys report
![image](../images/hw4_33.png)


we found the matrix multiplicaton compute time is decreased significantly, so only account for 10.7%, and the rest of none-matrix multiplication kernel sum up is 10%, so the biggest part is still ```matmul_shared```



# 5. Experiement and Conclusion

I learned tile matrix multiplication in Computer architecture for cache optimize and in Alogorithm to have $O(2^{2.7})$, here we implement in parallel programming and see how fast it calculate as fully using the potential of GPU. It's interesting.

And the lab record explain is very great to easier understand the concept of attention!


