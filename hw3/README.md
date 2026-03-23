---
title: Parallel Programming HW3
tags: [PP]

---

# Parallel Programming HW3 - All-Pairs Shortest Path

# 0. SPEC
* GOAL
This assignment helps you manage to solve the all-pairs shortest path problem with CPU threads and then further accelerate the program with CUDA accompanied by Blocked Floyd-Warshall algorithm. In this assignment, you will realize how powerful GPUs can be. Finally, we encourage you to optimize your program by exploring different optimizing strategies for performance points.
* REQUIREMENTS
You are asked to implement 3 versions of programs that solve the all-pairs shortest path problem.
  1. CPU version (hw3-1) 
  to use threading to parallelize the computation in your program. ( pthread, std::thread, OpenMP, Intel TBB, etc)
  2. Single-GPU version (hw3-2) 
  cuda
  3. Multi-GPU version (hw3-3) 
  Must use 2 GPUs. Single GPU version is not accepted and will get 0 for

# 1. Implementation

## 1-1 Basic:
* Background of Block Floyed Warshell Algorithm:
    - (1) BFW caluculating sequence:
it divide matrix into block (Block of FW, denoted **BFW**), what block should be calculated, the order is restricted by the algorithm. Thus, the algorithm factor of *round* and *phase* have dependency.
it's more clear to use 4*4 to see the sequence of block calc than 3 * 3 in spec.
"pivot block" are on diagonal line, decided by round.
order in single phase : pivot block -> block on pivot's horizontal and vertical (exclude itself) -> the rest of blocks
![image](../images/hw3_11.png)



    - (2) Calculate inside one BFW (at index $i,j$):
    First, treat the one BFW as vertex, so when calculating $d_{bk,bj}$ we need data in the block of $d_{bi,bk}$ and $d_{bk,bj}$ to compare, where $bi,bj$: block index of BFW, and $bk:$ round($=\frac{v}{size of BFW(dB)}$). 
    Then, cacluate $d_{i,j} = min(d_{i,j}, d_{i,k}+ d_{k,j})$, where $i,j$ is the actual each vertex inside one BFW in the global index coordinate. $k = [0, dB)$ 
* use ```cudaMallocHost``` to pin and speed up data transfer
* **hw3-2** is in 1-2, 
* **hw3-3**: as phase3 kernel is the longest calculation , it need to calculate $(round-1)^2$ of BFW, so use gpu0 and gpu1 to do it in parallel. gpu0 process upper half and gpu1 process lower half, so we can load data in half and calculating in half
* **hw3-1**: just add the omp parallel for the BFW algorithm 


## 1-2 Optimization implementation (Shared Memory)

from the spec below, we have
- Maximum number of threads per block = 1024
- shared memomory / per block = 49 KB (49152 B).



**1. How to deside the length size of BFW?**
**Goal**: to <font color=red> fully utilize the shared memory per threadblock(TB), which is 49KB</font>

- BFW is aligned with TB partition. (e.g partition to 2*2 BFW = 2 *2 TB). the BFW index ($b_i, b_j$) = (blockIdx.y, blockIdx.x) 
- for phase 2,3 the max data we need per BFW = two of BFW, because of getting BFW of $d_{bi,bk}$ and $d_{bk,bj}$ 
--> the length = ceil of$\sqrt{\frac{49152}{4(byte)*2(blocks)}}$ = 78
--> as it need to be multiple of 32
--> length of BFW = 64

**2. Inside TB, the threads Utilization** 
- as the max number threads/block = 1024
--> we set 32 * 32 threads / block
--> but our BFW is 64 * 64
--> <font color=red>so each thread inside one BFW need to do $4$ operations!</font> (e.g inside each BFW, same color stands for one thread, there are 4 threads to process 16 data, each processes 4 operations)
<img src="../images/hw3_12.png" width="300">

3. Finally, to achieve the goal that when calculating each vertex inside one BFW (step 1-1-(2)), we can fetch from SMEM rather than global memory to increase the speed.
4. the other optimization detail are in 3-3

# 2. Profiling Results
Provide the profiling results of following metrics on the biggest kernel of your program using NVIDIA profiling tools. NVIDIA Profiler Guide.
```
srun -p nvidia -N1 -n1 --gres=gpu:1 nvprof --metrics achieved_occupancy,sm_efficiency,shared_load_throughput,shared_store_throughput,gld_throughput,gst_throughput,inst_integer ./hw3-2 ./testcases/c20.1 ./c20.1.out
```
![image](../images/hw3_2.png)

* The biggest kernel is phase3, but I show the overall performance

1. occupancy: 
the ratio of active warps on an SM to the maximum number of active warps supported by the SM [link](<https://docs.nvidia.com/gameworks/content/developertools/desktop/analysis/report/cudaexperiments/kernellevel/achievedoccupancy.htm>)
2. sm efficiency: 
as we desing the SMEM usage to align with phase3 kernel and phase 3 kernel has the most BFW to calculate ($(round-1)^2$) of BFW's, we can see the phase3 kernel has **almost 100% usage**.
3. shared memory load/store throughput:
can see **the throughput is 16 times than global's**, so calculating at the SMEM level is very important.
4. global load/store throughput:
Load throughput 202GB/s compared to the 1080 memory bandwith (320GB/s) it's close to 1, which is ideal.



# 3. Experiemental Analysis

* Test case chosen: c20.1: n = 5000, m = 7594839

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

## 3-2 Block Factor (BFW and TB)
![image](../images/hw3_32.png)

* Data: 
(1)Global the Bandwidth using global load throughput (as load takes more cycle than stores)
(2)kernel use the phase3
* As in the code behavior, TB's length is half of BFW , **the chart's x-scale is BFW (block of FW)**, and TB is half of it accordingly. Since the TB max is 32*32, so the max of BFW is 64.
* Result: it turns out the 64 * 64 is the optimal choice of BFW, which aligned with what we calculate in 1-2 section.


## 3-3 Optimization

version 1: sequential
version 2: global memory access but with 
* CUDA 2D alignment --> transfered to 1D 
* Reduce communication: reduce the kernel launch to integrate into one ```phase 1, 2, 3``` big kernel launch, rather than each ```calc```


version 3: shared memory no block optimize
* Shared memory: detail in 1-2

version 4: shared memory with block optimize 
* Occupancy optimization: 
As in both hw3-2, hw3-3, padding the n to be multiple of the BFW size, and TB is half of BFW, set the TB = 32 * 32, as multiple of the warps -> **all warps (32 threads) are fully occupied** and the tasks of each threads are balanced.
* blocking factor Optimize: to maximize the occupancy

Result:
![image](../images/hw3_33-1.png)



others:
* Streaming: pipeline (tried)
![image](../images/hw3_33-2.png)
extract the first and last round to overlapping the memcpy and kernel execution time
-->as need to specify the block! but our global is in 1D so when transfering ```cudaMemcpy2D``` has some issue, need more time to fix(the code is commented out at the bottom)

## 3-4 Weak Scalibility in multi-GPU
![image](../images/hw3_34.png)

possible reason why it has weak scalibility
1. The GPUs need to transfer data from one GPU’s memory to another during each round via cudaMemcpyPeer. 
--> which is the major cost 
2. ```#pragma omp barrier``` This synchronization forces each GPU to wait until the other GPU completes its data transfer.

## 3-5 Time Distribution
use nsys report
![image](../images/hw3_35-1.png)

group them by category:
<img src="../images/hw3_35-2.png" width="500">


the ```cudaHostAlloc``` takes much time than i think..., and if successfully use the stream, can overlap part of cudaMemcpy with compute time

## 3-6 Others

* H2D and D2H can use stream to pipeline the kernel launch process, <font color=red>can we have similar stream pipeline mechanism in the SMEM and global memory transfer? </font>
Can use ```cp.async```, but it requires sm_80 up, (our env is sm_61)
[link](<https://docs.nvidia.com/cuda/parallel-thread-execution/>)
as when we write the code, notice a lot of transfer global between SMEM, in one Block of Floyed Warshell (Block of FW) 




# 4. Experiment on AMD GPU

All using the test data of c06.1 from hw3-3
a. Use the method we taught in lab3 to run your GPU version code on AMD GPU
```
$ hipify-clang hw3-2.cu #rename to hw3-2.hip
$ make hw3-2-amd
$ srun -p amd  --gres=gpu:1 ./hw3-2-amd ./c06.1 ./c06.1.out
Elapsed time: 14.876 seconds
````
b. Compare the difference(single GPU and multi GPU version) between Nvidia GPU and AMD GPU.
result
```
~/hw3-2$ srun -p amd  --gres=gpu:1 ./hw3-2-amd ./c06.1 ./c06.1.out
Elapsed time: 14.876 seconds
~/hw3-3$ srun -p amd  --gres=gpu:2 ./hw3-3-amd ./testcases/c06.1 ./c06.1.out
Elapsed time: 7.96008 seconds
```
c. Share your insight and reflection on the AMD GPU experiment.
![image](../images/hw3_4.png)

(not encountering issue for 2 gpu in AMD)

The AMD GPU is faster, as in our environment NVIDIA GTX 1080 vs. One AMD Instinct MI210. 

AMD's GPU hardware spec is better then NV's. 
- Has Higher memory bandwidth: AMD ~1.6 TB/s (HBM2e memory) > ~320 GB/s (GDDR5X memory).
- better shared memory/cache architecture: AMD has larger on-die cache and advanced memory hierarchy for HPC
- better compute capability: for FP32, ~45.3 TFLOPS > ~8.9 TFLOPS


# 5. Experiement and Conclusion

1. Maintain good coding style is critical if writing in 1D! as there are lots of index transfer,  between TB(threadblock), Block of FW, 2D to 1D to store in shared memory. 
--> Write an ```inline``` function to calculate index can definitely make debug process easier
As the person not good at sense of the direction/space, transfering the dimension index is hard. using ```cudaMalloc2D``` might be more intuitive, but need padding.
2. Unlike the other programming, cuda programmer should code align with the hardware capability! e.g our remote machine max threads/block = 1024 (32 * 32), that's why if we need to let single thread to do four operations of the BFW.

