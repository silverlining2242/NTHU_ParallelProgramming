---
title: Parallel Programming HW1
tags: [PP]

---

# Parallel Programming HW1 - Odd-Even Sort

112078502

## 0. SPEC
This assignment helps you get familiar with MPI by implementing a parallel odd-even sort algorithm. Experimental evaluations on your implementation are required to guide you analyze the performance and scalability of a parallel program. You are also encouraged to explore any performance optimization and parallel computing skills in order to receive a higher score.


## 1. Implementation

### 1.1 How to sort and handle an arbitrary number of input items and processes?
- Algorithm:
-> find the partner’s rank, skip the current phase if partner's rank is out of boundary.
-> holds both itself and partner's data and then take smaller half if rank < partners_rank, vice versa.
-> by altering even-odd phase to get the sorted array
- Observe where can be parallelized and where is the bottleneck
    - parallelizable: in the same phase, exchange data with partner to take bigger/ smaller half can be parallelized. 
    - Bottleneck: each phase need to be done then moving to the next 


* The MPI_Sendrecv acts **as an implicit barrier** in each phase. As each phase's partner rank is different, it will make sure perform sendrecv with the new parnter_rank in the new phase. Thus, all process will finish the same phase together before moving to the next without explicitly writing MPI_Wait() to synchronize.
* Handle arbitrary number
    - number of proc > number of tests: ```MPI_Finalize()``` the rank that is >= testcases.
    - number of proc <= number of tests
    -> two case : tests/ proc divisible or not (detail in 2.2 Load Balance) 

### 1.2 Efforts I made in <font color="#96999A">Version_benchmark</font>.

1. To ensure **Load Balance** and handle arbitrary number of inputs.
$n$: total number of input data, $procs$: number of processes 
$N$ or $N2$: number of data that the non-tail / tail process takes
The **strategy for partition** to handle when $\dfrac{n}{procs}$ not divisible: 
    - (1) all of the none-tail rank should take the same amount of data, to manage code simpler, as we only need to check if the tail rank is not divisible.
    - (2) the tail rank's number < non-tail rank
None-tail data: $N=\lfloor\dfrac{n}{procs}\rfloor$ 
Tail data: $N2=n-(procs-1)*\lfloor\dfrac{n}{procs}\rfloor$ 
    ->this will cause the tail rank job has much less job than the none-tailed -> will be fixed in version_optimization


2. Make sure the process's local array is always in order.
When distribute data to each process, sort the smaller size data, which still $O(nlog(n))$but n is smaller $\dfrac{n}{procs}$. As sorting array is costly, we need to **limit to sort only one time** before calling the function. Therefore, in each phase, make sure the process's data is always in order even during the merge process.

3. use **MPI_Sendrecv** rather than separately MPI_Send, MPI_Rec significantly reduce the communication time. As the MPI will optimize the send / receive process at the same time to significantly reduce the communication time.
For benchmark version with single 33.txt test, I observe the the MPI send and receive time is 31.14s, about 75% of the total time. After using```MPI_Sendrecv``` it takes only 2.77s for both send and receive, account for 19% . Speed up of communication is 11.24
before:
![image](../images/hw1_12-1.png)
after: 
![image](../images/hw1_12-2.png)

4. I/O read and write: each process directly use it's rank + offset to taking the corresponding data, saving the time to read the whole data and then partition. 
5. Use binary operation instead of %2 to identify even/ odd phase


## 2. Experiment & Analysis

### 2.1 Methodology
(a). System Spec:
* Number of nodes: 20 nodes for this course (apollo[31-50])
    1 head node: apollo31, 19 compute nodes: apollo[32-50]
* CPU: Intel X5670 2x6 cores @ 2.93GHz
    HyperThreading is enabled only on the head node
* RAM: 96GB RAM on each node
* QDR Infiniband (40 Gb/s)
* OS: Arch Linux (kernel 5.15.90)


(b). Performance Metrics: use nvtx ```nvtxRangePush(); and nvtxRangePop();``` to calculate different kinds of timing.
### 2.2 Further Optimization Strategie in <font color="#F7A004">Version_optimization</font>

after 5 major chnage , total judge time: <font color="#f00">**154 -> 100**</font>

1. use ```boost::sort::spreadsort::float_sort``` to speed up sorting, as it utilize the properties of float point single-precision's property(sign, exponent, fraction) to compare more efficient.
->total judge time: <font color="#f00">154 -> 134</font>

2. use **In-place merge** for taking smaller/bigger process, reduce the time of copy the data_take array to data. 
->total judge time: <font color="#f00">136 -> 126</font>
as max array size is about 536m, but the max $proc$ in the testcase is 24, each proc maximum could take about 22m at maximum. if not using in-place, we need to compare two array and copy from ```data_take``` to ```data``` array. It is $O(2n)$. With in-place merge, we can directly modify the ```data``` array during the comparison process without storing to another array and then copy to back to ```data```. It will be $O(n)$. When $n$ is large, it has larger impact.
    - How to implement: e.g When trying to take smaller half. Given both ```data```and```partner_data``` arrays are always in the order. Create a ```temp``` queue array. While scanning through arrays to compare, if ```data``` is not the smallest one, the element should be replaced. 
    How to replace: (1) push the ```data``` to the end of ```temp```queue. (2) Smaller one of either ```partner_data``` or the front of ```temp``` queue will substitude the data item and pop. As push pop are in order the queue is also in order, so always check the front of ```temp``` array to compare.

        <img src="../images/hw1_22.png" width="600">



5. Early Termination check.
->total judge time: <font color="#f00">126 -> 122</font>
I have tried to use ```MPI_Allreduce()``` to collect global view of each rank when none of them changing data with its partner then terminate early. However, it will decrease the degree of parallization and increase the communication cost in each phase, the outcome of performace is not better than below strategy.
(1) Before send receive full chunk of rank's data, I extract the front and tail of the data. Use it to compare, e.g if rank < partner_rank, and tail of rank < front of partner, meaning no exchange data required -> ```continue``` to the next phase. It increases the performance by avoiding sendrecv full chunk of rank data.
(2) The strategy has better performance, because **the maximum phase equals to number of procs** (e.g the worse case is bubble from the end to the front). After confirming in the testcases of this course, the number of procs is small, using this strategy has better performance than using ```MPI_Allreduce()```
4. Must use openmpi module than mpi module to compile (significant improve)
->total judge time: <font color="#f00">122 -> 105</font>

5. To improve **Load Balance** 
->total judge time: <font color="#f00">105 -> 100</font>
    - (2) when $\frac{N2-N}{procs} >= 1$, we need to distribute the tail-rank, to prevent the size of of tail-rank handles much larger than the others as we use floor when distributing the jobs. 
None-tail data: $N=\lfloor\dfrac{n}{procs}\rfloor + \lceil \frac{N2- N}{nprcs} \rceil$ 
Tail data: $N2=N2-(procs-1)*\lceil \frac{N2- N}{nprcs} \rceil$ 

    While I ran the report data, I found the critical load balance issuse. The above formula will distribute the tail-rank and also ensure the size of none-tail and tail rank's job is similar (e.g partition 15 into 4 group is 3 3 3 6 -> 4 4 4 3, which is better



### 2.3 Experiment Results and Discussion

* Testcase choosen:
Use the 33.txt as it runs all the phase. Thus, the speedup may be less than the others, but it's better to estimate the worst case.
* Comparison
(1) version_benchmark v.s version_optimization
(2) version_optimization Node=1 v.s Node=4


#### 2.3.1 Speedup Factor
* Benchmark v.s Optimization(Node = 1)
<img src="../images/hw1_231-1.png" width="300">

    - both line use the Benchmark's n=1 as the sequential run time(denominator), as the Opt one has optimized the sorting so the when x=1,2 it outperforms the ideal line
    - After implementing 3.2 Optimization Strategies, the Opt has better scalibility, due to better Load Balance, and better strategies to make good use of the parallel properties 
    - <font color="#f00">Why it is not linear</font>? because of the communication and I/O cannot improve linear along the nprocs. -> we will observe the bottleneck in the time profile,

* Optimization Node=1 v.s Node=4 and procs > 12 
![image](../images/hw1_231-2.png)
 
    - Use Opt N1 n1 as time of sequential(denominator), as it's optimized then the benchmark so overall speedup is less than previous, but it's better to observe the scalibility.
    - When obeserve that <font color="#f00">of the same total nproc, -N4 -n8 has better performance than -N1 -n8 ?</font> This is due to  
    (1)Dedicated Resources: Each node offers dedicated CPU cores, memory bandwidth, and cache, reducing contention for these resources within each node.
    (2) Reduced Contention: Spreading processes across multiple nodes minimizes intra-node contention, especially on shared resources like memory bandwidth and cache.
    (3) Parallel Network Paths: Distributed nodes often leverage network interconnects independently, allowing processes to communicate over separate network links, which reduces network contention.
    (4) Improved Cache Utilization: Processes on separate nodes avoid cache coherence traffic, maximizing cache efficiency compared to sharing resources on a single node.



#### 2.3.2. Time Profile

* Benchmark v.s Optimization(Node = 1)
![image](../images/hw1_232-1.png)

    - the proportion of the <font color="#1936C9">compute time</font> significantly reduced in the optimization version, corresponding to strong scalibility

* Optimization(Node=1) v.s Optimization(Node=4)
![image](../images/hw1_232-2.png)

- <FONT COLOR="#00AA00">Communication time</FONT> increase when nproc increases (observe Node = 4, higher nproc the communication time is increasing). As more cores we will need more time of communication ->it's hard to get the linear

#### 2.3.3. Strong Scalibility
<img src="../images/hw1_233.png" width="500">


Using the optimzation of -N1, and focus on the compute time we can see it has great scalibility!!


#### 2.3.4. Conclusion

![image](../images/hw1_234-1.png)
(details of -N1 -n12)
Note: the percentage in the chart need to *2  as I duplicate to calculate the Total Run Time
<img src="../images/hw1_234-2.png" width="600">

Besides all of unique overvation above, generally, after optimize the calculation time the biggest bottelneck is the I/O time (accounts almost 60 %, in the case of -N1, -n12). As when nproc increases the compute time can decrease with strong scalibility, the proportion of I/O time has very weak scalibility, so proportion relatively increase.

However, the second biggest porportion, the Compute time shows great scalibility(accounts for about 30%)

The communication time(accounts for about 10%) also has week scalibility but the porportion is very slow.

Further possible optimization: if we can improve the I/O process, we may increase performance significantly!!

## 3. Experiences 

(1) I suffered a lot when trying to implement ```MPI_Allreduce```, as there are ```continue``` in the for loop and I finalize the extra rank when nproc > tests.
To get global view, all processes must call MPI_Allreduce at the same point in the program, and with every time of iteration time !! As long as there is one process is not participating in the MPI_Allreduce call, the program will hang, waiting for all processes to join the collective communications!! 
Sadly, after implementation, the performance is not better, as it's the barrier of all the ranks, so I spend a lot of time but failed. It is a good practice though, and I think if need to implement that my code of structure should change to use this function better.

(2) Time profiling indead help the programming, as I see the nsys report and find some of the rank's is not balanced, it's because of the Load Balance Calculation not balance very well(I neglect some of some of the logic), so I fixed it and decrease almost %5 of run time !


