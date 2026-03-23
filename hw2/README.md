---
title: Parallel Programming HW2
tags: [PP]

---

# Parallel Programming HW2 - Mandelbrot Set

## 0. SPEC
In this assignment, you are asked to parallelize the sequential Mandelbrot Set program, and learn the following skills:
* Get familiar with thread programming using Pthread and OpenMP.
* Combine process and thread to implement a hybrid parallelism solution .
* Understand the importance of load balance.


## 1. Implementation: partition and Optimization

### 1.1 Basic Partition in <font color="#96999A">Version_Benchmark</font>

In mandelbrot set, $Z_0=C=(x_0,y_0)$, is the mapped point from image plane(pixel as one unit) to complex plane, and through iteration to calculate ```repeat``` value in the complex plane, which used to plot the png file.

Each pixel in the image plane is independent so that we can parition to process each by width(column) or height(rows).

#### -hw2a pthread

**Threads** partition along the width, and each ```tid``` takes **stride** of n-th column = number of cores(```num_threads=48```)
```
e.g width = 817 (tid = 0~816), takes: n-th column
tid = 0, it takes  0, 48, 96, ..., 720, 768, 816 
tid = 1, it takes  1, 49, 97, ..., 721, 769
...
tid = 47,   takes 47, 50, 98, ..., 767, 815
```

* Note: ```num_threads = num_cpuCores```  to allow multiple threads within that single process to execute concurrently across multiple cores(used a shared memory of  ```image[]``` array, key difference from MPI )

#### -hw2a hybrid (openMP + MPI)

**Process** partition along the height, each process takes none-full-size (horizontal stripes) ```image_local[]``` data and need communication to gather to whole  ```image_global[]``` array. I also use the same approach similar the thread to partition, which is to take stride to allocated to the process-i.

In side each process, it use **Threads** to partition along the width (share memory of each of image_local[] array).

-> It's like cutting the image in grid, processes cut horozontally, threads cut vertically.

* Note: not using ```n+= num_thread```, just ```i++``` as OpenMP automatically divides the iterations of the for loop among the available threads(number of cores), ensuring that each thread gets a unique portion of the loop to process. 


### 1.2 Adding vectorization in <font color="#F7A004">Version_Optimization</font>.

use the max capacity of the vector <font color="#F00">__m512d</font>, each element is double = 64 bit, we can pack 8 elements of double in one vector. Element inside a vector will be process concurrently. Using packed vector is like using the special register to parallelize (SIMD programming). 

#### -hw2a pthread
**Threads** partition along the width, and each ```tid``` takes **stride** of n-th column = ```num_threads * 8= 384```

The element in the ( ) are packed in one vector, element in [] less than 8 not packed will use regular method as above.

```
e.g width = 817 (tid = 0~816), takes: n-th column, () pack in vec
tid = 0, it takes (0, 48, ..., 336), (384, , ..., 720), [768, 816] 
tid = 1, it takes (1, 49, ..., 337), (385, , ..., 721), [769] 
tid = 47,   takes(47, 95, ..., 383), (431, , ..., 767), [815]
```
* **The trickiest part**: is to perform the sequention code of ```while (repeats < iters && length_squared < 4)``` , as 8 of them is packed together, and each need to check with its iters and length_squared and update the ```repeats```

    - declare ```lock[8]``` outside of while loop to indicate if previous iteration is within condition and then ```repeat++;```. It equals to ```repeat++;``` at the end of while loop as it's checking the previuos iteration !
    - ***create ```mask``` to prevent following operations on the invalid element. (I thought operation on invalid ones won't affect the valid element, but it causes precision issue that cannot pass some of testcases with accuracy only around 98%. I guess it could because some of the invalid element's bit overflowed to the valid elements and affect the result)
    - Finally, collect the result of ```repeat[]``` in the 1D image array.



#### -hw2a hybrid (openMP + MPI)

Just combine what we had optimization using vectorization for openMP with MPI. Details of each part is illustrated above. 



## 2. Experiment & Analysis

### 2.1 Methodology
(a). System Spec:
* CPU = 2
* cores/ CPU = 48
```bash=
$sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
qct-cpu*     up       5:00      8   idle nthu-cn[01-08]
$scontrol show node=nthu-cn01
NodeName=nthu-cn01 Arch=x86_64 CoresPerSocket=48 
   CPUAlloc=48 CPUEfctv=96 CPUTot=96 CPULoad=5.51
   AvailableFeatures=(null)
   ActiveFeatures=(null)
   Gres=(null)
   NodeAddr=nthu-cn01 NodeHostName=nthu-cn01 Version=24.05.3
   OS=Linux 6.1.0-25-amd64 #1 SMP PREEMPT_DYNAMIC Debian 6.1.106-3 (2024-08-26) 
   RealMemory=510000 AllocMem=240000 FreeMem=415394 Sockets=2 Boards=1
   State=MIXED ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
   Partitions=qct-cpu 
   BootTime=2024-10-28T10:52:45 SlurmdStartTime=2024-10-28T18:07:57
   LastBusyTime=2024-11-01T16:10:22 ResumeAfterTime=None
   CfgTRES=cpu=96,mem=510000M,billing=96
   AllocTRES=cpu=48,mem=240000M
   CurrentWatts=0 AveWatts=0
```

(b). Performance Metrics: use nvtx ```nvtxRangePush(); and nvtxRangePop();``` to calculate different kinds of timing.



### 2.2 Experiment Results and Discussion

* Testcase choosen:
Use the strict31.txt
* Comparison: 
(1) version_benchmark v.s version_optimization
(2) version_optimization 3 Hybrid v.s 1 Pthreds
<font color="#FF0000">-Note: only consider Compute Time</font>, as the Communication time is relative very small and the behavior of I/O is the same in every cases (sequential write to png)
<img src="../images/hw2_22.png" width="600">



#### 2.2.1 -n1 benchmark v.s optimization 
<img src="../images/hw2_221-1.png" width="600">

With Benchmark and Optimization on the same condition of nproc and nthreads, the Speedup is shown.

Pthread: optimization with vectorization is about 3 times faster.
Hybrid: optimization with vectorization is about 3.3 times faster.

Using SIMD programming of the vector we take 8 element together to calculate is much faster. (can't have 8 faster, as iteration may not be divisible by 8 and need to use regular method)


#### 2.2.1 Scalibility and Speedup of Optimization 

From here, we only focus on the optimization version(with vectorization). 

As the maximum number of cores is 48, I want to observe the performance difference of distrubute of nproc and nthreads and has total same amound of CPU cores required. 
e.g The difference of ```-n1 -c4``` and ```-n4 -c1```

##### Strong scalibility of 3 Hybrid v.s 1 of Pthread 

<img src="../images/hw2_221-2.png" width="600">

(1) We with n=1, the pthread-n1 is worse than Hybrid-n1 version
(2) However, after the total cores required = 4, Hybrid version use MPI to parititon started to have better performance

Note: for the tail of the graph, we observe in the speedup, as it's very close

##### Speedup of 3 Hybrid v.s 1 of Pthread 

<img src="../images/hw2_221-3.png" width="600">


* We observe that <font color="#FF0000">-n8 -c6 better than -n1 -c48, why ?</font>
(1) Improved Cache Utilization: By splitting the rows across multiple MPI processes, the working set for each MPI process is smaller, which can lead to better cache utilization. Each MPI process works on a smaller chunk of data in memory, reducing cache misses.
(2) Reduced Thread Contention: Since each MPI process manages a smaller number of threads 6, there's less competion for core resources compared to a single process with 48 threads.
(3) Better Load Balancing: If some rows or partitions require different amounts of work, having 8 separate MPI processes can help balance the workload across cores more effectively than one large process.

#### 2.2.2 Load Balance of Optimization version

<img src="../images/hw2_222.png" width="600">

hybread version shows great load balance , so does the chart in the pthread's version.

As we use dynamic size = 1 and stride through the nthreads and nprocs, we allocate the job successfully!!


#### 2.2.3 General conclusion

When we focus on the compute time, the speedup is very good, which is very close to the linear ideal line and Load balance is good! This is due to great load balance.

With vectorization we can even speed up x3 !


# 4. Experiences 

I had difficulties for vectorization as what I stated in "the trickest part" seeing the speedup aligned with ideal line is very satified.

Further, it is cool to image how to cut the jobs in two kind of dimension using Hybrid and obersve the behavior.

** We can further optimize using process to call write_png function to parallelized write the png 
--> as write png takes time, it's very easy to implement and can improve performance efficiently!