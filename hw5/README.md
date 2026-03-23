---
title: Parallel Programming HW5
tags: [PP]

---

# Parallel Programming HW5

Please include both brief and detailed answers.
The report should be based on the UCX code.
Describe the code using the 'permalink' from GitHub repository.


# 1. Overview

## 1-1 UCP Objects interacts through API
In conjunction with the UCP architecture mentioned in the lecture, please read ```UCX-lsalab/examples/ucp_hello_world.c```
Identify how UCP Objects (ucp_context, ucp_worker, ucp_ep) interact through the API, including at least the following functions:
1. **ucp_init**: one process initiated one ucp
``` c=
status = ucp_init(&ucp_params, config, &ucp_context);
```
<img src="../images/hw5_11-1.png" width="400">

(1)creates and initializes a UCP application context (The context is the top-level object and it defines the scope of all other UCX objects. It is possible to create multiple contexts in the same process to have a complete separation of hardware and memory resources.)
(2)checks API version compatibility, then discovers the available network interfaces
(3)initialization all information required for a particular application scope

2. **ucp_worker_create**: many worker(threads) inside one ucp(process), to do the operation for the process(e.g send and receive)
```c=
ucs_status_t ucp_worker_create(ucp_context_h context,const ucp_worker_params_t *params,ucp_worker_h *worker_p);
```
<img src="../images/hw5_11-2.png" width="300"><img src="../images/hw5_11-3.png" width="300">

(1) "worker_p": represents he UCP worker object, managing resources, communication progress, and threads.
(2) "address_p"a memory object holds worker itself's address. 
- <font color= red>need to compatible to any kinds of transportation layer</font>. (That's how we usually use, e.g TCP, RDMa)  
- For being connected, the address can be passed to remote instances of the UCP library in order for the endpoint to connect to this worker. For connecting others, use it to create an endpoint (ucp_ep), which links with remote's worker. 



3. **ucp_ep_create**: each worker can be attached with many endpoints. It's to communicate with many other processes. It closer relate to the "thread" mode

**out-of-band mechanism:** e.g when remote worker receive connection request, it gets requester's address address, and then create corresponding endpoint for it to connect.
<img src="../images/hw5_11-4.png" width="350">



## 1-2 UCX abstracts
UCX abstracts communication into three layers as below. Please provide a diagram illustrating the architectural design of UCX.
ucp_context
ucp_worker
ucp_ep
>Please provide detailed example information in the diagram corresponding to the execution of the command srun -N 2 ./send_recv.out or mpiucx --host HostA:1,HostB:1 ./send_recv.out
---
```
srun -N 2 ./send_recv.out
Process 0 sent message 'Hello from rank 0' to process 1
Process 1 received message 'Hello from rank 0' from process 0
```
It is inter-node communication, each process initializes its own ucp_context, creating ucp_worker and ucp_ep endpoints to communicate with the other process.
Workflow:
each process create context and worker -> Each worker establishes endpoints (ucp_ep_h) to connect with remote workers on ther other nodes -> Process 0  sends a message using an endpoint to Process 1 (on different node of P0) -> The transport layer (e.g., TCP, RDMA) is selected automatically based on UCX_TLS settings -> the endpoint uses the transport layer to transmit data (```ucp_rkey_h``` is for RDMA)

Lecture slide perfectly illustrates the UCX design:
![image](../images/hw5_12.png)


also some source link [link](<https://docs.nvidia.com/doca/archive/doca-v1.3/ucx-programming-guide/index.html>)

## 1-3 
Based on the description in HW5, where do you think the following information is loaded/created?

* UCX_TLS: 
UCX_TLS is a global configuration that defines which transport layers (TLs) are available, 
-> so it is called in ucp_context.c, as context is the top-level object in UCX and manages resources across all workers and endpoints. e.g initializes and manages global transport layer config.
* TLS selected by UCX: After context init, the worker needs to identify the destination of the endpoint, and then UCS based on the connection informaiton or UCX_TLS to select the most efficient transport layer for communication. Thus, I think it will be in the ucp_worker.c

## 2. Implementation

### 2-1 implementation the spec
* Goal: when execute print the TLS that selected in the console
```
$ mpiucx -np 1 ./mpi_hello.out
UCX_TLS=ud_verbs
0x55de560fbf90 self cfg#0 tag(ud_verbs/ibp3s0:1)
Hello world from processor apollo31, rank 0 out of 1 processors
```
1. Describe how you implemented the two special features of HW5.
2. Which files did you modify, and where did you choose to print Line 1 and Line 2?
3. How do the functions in these files call each other? 4. Why is it designed this way?
5. Observe when Line 1 and 2 are printed during the call of which UCP API?
6. Does it match your expectations for questions 1-3? Why?
7. In implementing the features, we see variables like lanes, tl_rsc, tl_name, tl_device, bitmap, iface, etc., used to store different Layer's protocol information. Please explain what information each of them stores.
---
* Implementation (Q: 1,2,3,4,5):
The ucx flow matched with my expections in 1-3, details:

line 1:
modify the file: ucp_worker.c, parser.c, type.h
1. Observe where the env config is read:
->As UCX_TLS is global information, I think it will get the information at the beginning, so trace from main.
-> observe the workflow in ```ucp_hello_world.c``` 
<img src="../images/hw5_21-1.png" width="300">
-> (1) from ```ucp_init``` -> ```ucp_init_version``` ->```ucp_config_read``` in ucp_context.c file, we found read config function
-> (2) from the worflow, we found ```ucp_config_print``` this function to print 
<img src="../images/hw5_21-2.png" width="300">
2. **The worker needs to identify the destination of the endpoint, and then UCS based on the connection informaiton or UCX_TLS to select the most efficient transport layer for communication**
-> so trace the ```ucp_worker.c```
-> there is ```ucp_worker_get_ep_config```, and inside it has ```ucp_ep_config_init```
-> we place read config, and print config it after the ```ucp_ep_config_init```
<img src="../images/hw5_21-3.png" width="300">

3. Read success but not printing, so trace ```ucp_config_print``` in ucp_context.c, 
-> ```ucs_config_parser_print_opts```
-> add to print UCX_TLS
<img src="../images/hw5_21-4.png" width="400">
-> add ```ucs_config_print_flags_t```in ```type.h```
<img src="../images/hw5_21-5.png" width="200">


line2:
modify the file: ucp_worker.c
1. observe the workflow
<font size =0.2>
```
mpiucx -x UCX_LOG_LEVEL=info -np 2 ./mpi_hello.out
[1734519359.562596] [apollo31:2393815:0]     ucp_context.c:2119 UCX  INFO  Version 1.15.0 (loaded from /home/pp24/pp24s096/ucx-pp/lib/libucp.so.0)
[1734519359.577874] [apollo31:2393815:0]          parser.c:2050 UCX  INFO  UCX_* env variables: UCX_LOG_LEVEL=info UCX_NET_DEVICES=ibp3s0:1 UCX_TLS=ud_verbs
[1734519359.582378] [apollo31:2393814:0]     ucp_context.c:2119 UCX  INFO  Version 1.15.0 (loaded from /home/pp24/pp24s096/ucx-pp/lib/libucp.so.0)
[1734519359.597332] [apollo31:2393814:0]          parser.c:2050 UCX  INFO  UCX_* env variables: UCX_LOG_LEVEL=info UCX_NET_DEVICES=ibp3s0:1 UCX_TLS=ud_verbs
[1734519359.598203] [apollo31:2393814:0]     ucp_context.c:2119 UCX  INFO  Version 1.15.0 (loaded from /home/pp24/pp24s096/ucx-pp/lib/libucp.so.0)
[1734519359.598327] [apollo31:2393815:0]     ucp_context.c:2119 UCX  INFO  Version 1.15.0 (loaded from /home/pp24/pp24s096/ucx-pp/lib/libucp.so.0)
[1734519359.602082] [apollo31:2393815:0]      ucp_worker.c:1855 UCX  INFO    0x5620508630f0 self cfg#0 tag(ud_verbs/ibp3s0:1)
[1734519359.602091] [apollo31:2393814:0]      ucp_worker.c:1855 UCX  INFO    0x55f6a86751a0 self cfg#0 tag(ud_verbs/ibp3s0:1)
[1734519359.610750] [apollo31:2393814:0]      ucp_worker.c:1855 UCX  INFO    0x55f6a86751a0 intra-node cfg#1 tag(ud_verbs/ibp3s0:1)
[1734519359.610750] [apollo31:2393815:0]      ucp_worker.c:1855 UCX  INFO    0x5620508630f0 intra-node cfg#1 tag(ud_verbs/ibp3s0:1)
Hello world from processor apollo31, rank 1 out of 2 processors
Hello world from processor apollo31, rank 0 out of 2 processors
```
</font>

2. trace ucp_worker.c, ```ucp_worker_get_ep_config``` -> ```ucp_worker_print_used_tls``` will print all the information of current TLS
-> add at the end 
<img src="../images/hw5_21-6.png" width="300">

* Q6:
**lanes**
Represents communication channels between workers. Each lane corresponds to a specific transport layer (e.g., shm, tcp, rdma). It stores configuration details like thresholds, priorities, and capabilities for data transfer.
**tl_rsc** (Transport Layer Resources)
Lists all available transport resources detected by UCX, such as shared memory or network interfaces. Each resource includes details like transport protocol (shm, tcp) and device name (mlx5_0, eth0). It is the foundation for transport selection.
**tl_name**
Stores the name of the transport protocol (e.g., tcp, rdma, shm). It identifies the transport used by a lane or resource. This helps UCX differentiate and prioritize protocols.
**tl_device**
Represents the hardware device associated with a transport resource (e.g., mlx5_0, eth0). It stores device-specific details like bandwidth and latency. This ensures optimal device selection during transport setup.
**bitmap**
A bitmask that tracks active transport resources or lanes. Each bit corresponds to a transport resource, indicating whether it is in use. This enables efficient resource management.
**iface**
Represents the transport interface used for communication (e.g., RDMA verbs or TCP sockets). It includes runtime handles for sending and receiving data. This is the low-level layer where data transfer occurs.


## 3. Optimize System

Below are the current configurations for OpenMPI and UCX in the system. Based on your learning, what methods can you use to optimize single-node performance by setting UCX environment variables?
```
-------------------------------------------------------------------
/opt/modulefiles/openmpi/ucx-pp:

module-whatis   {OpenMPI 4.1.6}
conflict        mpi
module          load ucx/1.15.0
prepend-path    PATH /opt/openmpi-4.1.6/bin
prepend-path    LD_LIBRARY_PATH /opt/openmpi-4.1.6/lib
prepend-path    MANPATH /opt/openmpi-4.1.6/share/man
prepend-path    CPATH /opt/openmpi-4.1.6/include
setenv          UCX_TLS ud_verbs
setenv          UCX_NET_DEVICES ibp3s0:1
-------------------------------------------------------------------
```

Please use the following commands to test different data sizes for latency and bandwidth, to verify your ideas:
```
module load openmpi/ucx-pp
mpiucx -n 2 $HOME/UCX-lsalab/test/mpi/osu/pt2pt/osu_latency
mpiucx -n 2 $HOME/UCX-lsalab/test/mpi/osu/pt2pt/osu_bw
```
Please create a chart to illustrate the impact of different parameter options on various data sizes and the effects of different testsuite.
Based on the chart, explain the impact of different TLS implementations and hypothesize the possible reasons (references required).

---
```bash=
$ ucx_info -d # to show all available TLS in your cluster.
#      Transport: ud_verbs
#         Device: ibp3s0:1
#           Type: network
#  System device: ibp3s0 (0)
#
#      capabilities:
#            bandwidth: 3438.60/ppn + 0.00 MB/sec
#              latency: 1330 nsec
#             overhead: 105 nsec
#             am_short: <= 172
#             am_bcopy: <= 4088
#             am_zcopy: <= 4088, up to 8 iov
#   am_opt_zcopy_align: <= 512
#         am_align_mtu: <= 4K
#            am header: <= 3992
#           connection: to ep, to iface
#      device priority: 0
#     device num paths: 1
#              max eps: inf
#       device address: 3 bytes
#        iface address: 3 bytes
#           ep address: 6 bytes
#       error handling: peer failure, ep_check
#
#
# Connection manager: rdmacm
#      max_conn_priv: 54 bytes
#
```

* Transport Layer (e.g.ud_verbs used for InfiniBand): protocol mechanisim of how communication is handled.
Network Device (e.g.ibp3s0:1, InfiniBand):the physical interface to execute that communication.



### 3-1 Overview Comparison
![image](../images/hw5_31.png)

We will separate into comparing inter-node (Network) and intra-node (in one node). In each combonation than compare the different combination of Transport Layer and Network Device that is availabe via run ```$ ucx_info -d``` as above shown.


### 3-2 Latency Comparison
Note: MPI Latency Test:     latency is the time taken to send a message from one process to another and receive a response back (round trip) --> lower is better

* Inter-node(Newtwork):
![image](../images/hw5_32-1.png)

    - infiniBand + rc_verbs: has lowest latency for all size of data. For smaller data, it use hardware offloading. For larger data, it use RDMA and rendezvous(Two sides exchange meta-data and use one-sided operations for bulk transfer) protocol for high throughput
    - infiniBand + ud_verbs: has great performance with data size smaller than $2^{18}$, but worse than all the others when data is bigger. As ud_verbs not support RDMA, and it could cause overhead for large data sizes (because "unreliable", large data are split and need resembly/ when data drop need additional cpu overhead/ sender, receive need coordinate to avoid buffer overflows )
<img src="../images/hw5_32-2.png" width="200">



* Intra-node:
![image](../images/hw5_32-3.png)
    - Ethernet + posix has lowest latency, because (1) as the hardware efficiently handles intra-node communication (2) POSIX API is typically lightweight and optimized for direct memory access and kernel-level communication. It minimizes overhead by using optimized system calls, 
    - lo + tcp has worst latency: (1) lo (Lookback) is not a hardware, but a software of using the operating system's network stack to simulate network communication within the same node. It may cause the OS burden and has negative effect (2) TCP, unlike sysv, posix, memory, cma are shared memory, it requires a three-way handshake, and it has additional algorithm for manageing congection which not needed by the intra-node or the time to ensure delivery reliabillity.



### 3-3 Bandwidth Comparison

* Inter-node(Network):
![image](../images/hw5_33-1.png)

    - InfiniBand + rc_verbs(reliable) has largest bandwidth usage among all data size, as it fully utilizes the bandwidth speed. Reason same as above that it supports RDMA, reliable, optimize for large scale...
    - As for bandwidth, all the others exhibit an inverse relationship of latency. Although they are different things, as "latency" is managed by the protocol, "bandwidth" is constrained by the hardware limitation, we can think of higher latency communication spends more time on communication related tasks which results in lower bandwidth.



* Intra-node
![image](../images/hw5_33-2.png)

    - From data, we see that overall of intra-node bandwith is larger than inter-node (network), which is aligned with what we have known.
    - Ethernet with sysv and posix has similar behavior on latency and bandwith. Sysv has slightly better bandwidth in large scale might due to it often avoids data copying between processes by directly mapping memory pages into multiple processes' address spaces.


* References:
[NV](<(https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17/transport+modes>) : explain ud/ rc ..transport mode
[CSDN](<https://blog.csdn.net/ssbandjl/article/details/133758302>) : : great overview, and where i know it rc + ud must used together to run...
[Stackoverflow](<https://stackoverflow.com/questions/4582968/system-v-ipc-vs-posix-ipc>) posix v.s sysv

### 3-4 Advanced Challenge: Multi-Node Testing

This challenge involves testing the performance across multiple nodes. You can accomplish this by utilizing the sbatch script provided below. The task includes creating tables and providing explanations based on your findings. Notably, Writing a comprehensive report on this exercise can earn you up to 5 additional points.

For information on sbatch, refer to the documentation at Slurm's sbatch page.
To conduct multi-node testing, use the following command:
```
cd ~/UCX-lsalab/test/
sbatch run.batch
```




## 4. Experience & Conclusion

* It's greate to look into the lower layer of how  communication works. As teacher keeps emphasizing "communication" is very important for HPC, not just the computing capability. Communication is also the bottleneck that are constrained by the bandwidth, that currently has lots of researches tring to mitigate.
* After running the test, with different combinaiton of the TL and device the latency difference can be quite large! I am thinking about when we did the hw1, communication accounts for large proportion. If we can select the ideal combination we can increase performance significantly !
* For tracing code, it's hard to understand the deeper layer from application layer we used to. Thus, a lots of behaviour are not familiar.