#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <cuda.h>
// #include <nvtx3/nvToolsExt.h> // Include NVTX
// #define TIME

/*
Dependency: the phase 1, 2, 3 must finish in sequence
Round: 1, 2, 3... also in sequence
Guide rule:
* note global: whole n*n matrix, local : defined by each threads inside Block of FW/ TB(threadblock)
0. BFW algorithm
- treat each Block of FW as a regular big vertex , and then compute thread actually inside each block
1. Index Rule
1-0. (i,j) = (row, col), but in CUDA of BlockIdx.x or threadIdx. x it is (y, x )
1-1. b_i, b_j: BFW index in the global
BFW index matched with BlockIdx, so use BlockIdx and r (each round need to process the diagonal line place) to calc
2-2. i, j: (1)local thread index inside BFW (2)can also be SMEM idex (apply dB to scale, and tB for the 4 element)
--> as TB(32*32) < BFW(64*64) --> each thread in TB need to process 4 element of BFW / per call of one BFW
e. if BFW = 4*4 (TB is half 2*2), the thread 0 process (0, 0), (0, 2), (2, 0), (2, 2)

*/
const int INF = 0x3f3f3f3f; // 1073741823
void input(char *inFileName);
void output(char *outFileName);
void block_FW();

// constexpr = const in __host__ __device (constant in both cpu and gpu)
// dB is can also be used in both host and device
constexpr int tB = 32;     // 32
constexpr int dB = 64;     // 64
constexpr int dBsq = 4096; // = 64 * 64 = 4096
constexpr int sf = 6;      // 2^6 = 64 = 6

int n, m, n_origin; // n m , n: # of vertex max 40000 for 1gpu, 60000 for 2gpu
int *h_Dist, *d_Dist;

__global__ void phase1(int r, int *d_Dist, int n);
__global__ void phase2(int r, int *d_Dist, int n);
__global__ void phase3(int r, int *d_Dist, int n);
inline __device__ int idx(int i, int j, int len) // (i, j) = (row, col), transfer 2D index to 1D
{
    return (i * len) + j;
}

int main(int argc, char *argv[])
{
    input(argv[1]);
#ifdef TIME
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
#endif
    block_FW();
#ifdef TIME
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "Elapsed time: " << ms / 1000.0 << " seconds" << std::endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif

    output(argv[2]);
    return 0;
}
void input(char *inFileName)
{
    FILE *file = fopen(inFileName, "rb");
    fread(&n, sizeof(int), 1, file);
    fread(&m, sizeof(int), 1, file);

    n_origin = n;
    // **padding n to the nearest multiple of dB // e.g n = 10, dB= 4 --> n = 10 + 2 = 12
    int remainder = n % dB;
    if (remainder != 0)
    {
        n += dB - remainder;
    }
    cudaMallocHost(&h_Dist, n * n * sizeof(int)); // pin the gpu
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            h_Dist[i * n + j] = (i == j && i < n_origin) ? 0 : INF;
        }
    }

    int pair[3];
    for (int i = 0; i < m; i++)
    {
        fread(pair, sizeof(int), 3, file);
        h_Dist[pair[0] * n + pair[1]] = pair[2];
    }
    fclose(file);
}

void output(char *outFileName)
{
    FILE *file = fopen(outFileName, "w");
    for (int i = 0; i < n_origin; i++)
    {
        fwrite(&h_Dist[i * n], sizeof(int), n_origin, file);
    }
    fclose(file);
    cudaFreeHost(h_Dist);
}

void block_FW()
{
    // put big matrix to the global memory
    cudaMalloc(&d_Dist, n * n * sizeof(int));
    cudaMemcpy(d_Dist, h_Dist, n * n * sizeof(int), cudaMemcpyHostToDevice);
    int round = n / dB;
    dim3 threadsPerBlock(tB, tB);
    for (int r = 0; r < round; r++) // r is big vertex
    {
        phase1<<<1, threadsPerBlock>>>(r, d_Dist, n);
        phase2<<<dim3(2, round - 1), threadsPerBlock>>>(r, d_Dist, n); // two stripe horizontal, vertical
        phase3<<<dim3(round - 1, round - 1), threadsPerBlock>>>(r, d_Dist, n);
    }
    cudaMemcpy(h_Dist, d_Dist, n * n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_Dist);
    // try -> not faster
    // memcpy and cudaFRee use pipeline (each row)
    // size_t rowSize = n * sizeof(int);  // Size of one row
    // // Create CUDA streams
    // cudaStream_t stream0, stream1;
    // cudaStreamCreate(&stream0);
    // cudaStreamCreate(&stream1);
    // cudaEvent_t event;
    // cudaEventCreate(&event);
    // for (int i = 0; i < n; ++i) {
    //     // Step 1: Copy the current row from device to host in stream0
    //     cudaMemcpyAsync(&h_Dist[i * n], &d_Dist[i * n], rowSize, cudaMemcpyDeviceToHost, stream0);
    //     // Step 2: Record an event in stream0 to signal when the copy is done
    //     cudaEventRecord(event, stream0);
    //     // Step 3: Wait for the event in stream1
    //     if (i > 0) {
    //         cudaStreamWaitEvent(stream1, event, 0);//waiting strea/ wait for what / default flag
    //         cudaFree(&d_Dist[i * n]);
    //     }
    // }
    // cudaStreamSynchronize(stream0);
    // cudaEventDestroy(event);
    // cudaStreamDestroy(stream0);
    // cudaStreamDestroy(stream1);
}

// phase 1: block on diagonal line (pivot block)
__global__ void phase1(int r, int *d_Dist, int n)
{
    /*Step1: Idx calc in global(Dist)/ SMEM: BFW idx/ thread idx */
    // BFW idx = Block Idx (self defined) as BFW is multiple of TB
    // (1) BFW index(via Block Idx & r) in global-> for fetch Dist, and (2) thread idx for SMEM index
    __shared__ int s[dB * dB];
    int b_i = r << sf, b_j = r << sf;
    int i = threadIdx.y, j = threadIdx.x;

    /*Step2: get current BFW data, from global to SMEM and sync*/
    // ** shared memory can only be 1D array
    // ** in diagonal block , no issue of D_ij = D_ik + D_kj, D_ik and D_kj are blocks on diagonal
    // each thread takes four element of one BFW
    s[idx(i, j, dB)] = d_Dist[idx(b_i + i, b_j + j, n)];                         // top left
    s[idx(i, j + tB, dB)] = d_Dist[idx(b_i + i, b_j + (tB + j), n)];             // top right
    s[idx(i + tB, j, dB)] = d_Dist[idx(b_i + (tB + i), b_j + j, n)];             // bottom left
    s[idx(i + tB, j + tB, dB)] = d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)]; // bottom right
    __syncthreads();
    // need to wait all thread in TB complete copy to SMEM, and opt on SMEM

    /*Step3: inside one BFW, each thread does the actual FW process */
#pragma unroll
    for (int k = 0; k < dB; k++)
    {
        s[idx(i, j, dB)] = min(s[idx(i, j, dB)], s[idx(i, k, dB)] + s[idx(k, j, dB)]);
        s[idx(i, j + tB, dB)] = min(s[idx(i, j + tB, dB)], s[idx(i, k, dB)] + s[idx(k, j + tB, dB)]);
        s[idx(i + tB, j, dB)] = min(s[idx(i + tB, j, dB)], s[idx(i + tB, k, dB)] + s[idx(k, j, dB)]);
        s[idx(i + tB, j + tB, dB)] = min(s[idx(i + tB, j + tB, dB)], s[idx(i + tB, k, dB)] + s[idx(k, j + tB, dB)]);
    }
    /*Step4: copy SMEM to global*/
    d_Dist[idx(b_i + i, b_j + j, n)] = s[idx(i, j, dB)];
    d_Dist[idx(b_i + i, b_j + (tB + j), n)] = s[idx(i, j + tB, dB)];
    d_Dist[idx(b_i + (tB + i), b_j + j, n)] = s[idx(i + tB, j, dB)];
    d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)] = s[idx(i + tB, j + tB, dB)];
}
// phase 2: block on horizontal and vertical of pivot block (exclude pivot block)
__global__ void phase2(int r, int *d_Dist, int n)
{
    /*Step1: Idx calc in global(Dist)/ SMEM: BFW idx/ thread idx */
    __shared__ int s[2 * dB * dB];
    // dim3(2, round - 1), think of two array of (round -1), x = 0/1 for vertical/ horozontal
    // (blockIdx.y >= r ) add one block to skip pivot block

    int b_i = (blockIdx.x * r + (!blockIdx.x) * (blockIdx.y + (blockIdx.y >= r))) << sf;
    int b_j = (blockIdx.x * (blockIdx.y + (blockIdx.y >= r)) + (!blockIdx.x) * r) << sf;
    int b_k = r << sf; // pivot block index
    int i = threadIdx.y, j = threadIdx.x;

    /*Step2: copy global to SMEM and sync*/
    int val0 = d_Dist[idx(b_i + i, b_j + j, n)];               // upper left
    int val1 = d_Dist[idx(b_i + i, b_j + (tB + j), n)];        // upper right
    int val2 = d_Dist[idx(b_i + (tB + i), b_j + j, n)];        // bottom left
    int val3 = d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)]; // bottom down

    // copy to shared memory
    // [1st dB block ; 2nd dB block] [d_ik; d_kj]
    s[idx(i, j, dB)] = d_Dist[idx(b_i + i, b_k + j, n)];
    s[idx(i, j + tB, dB)] = d_Dist[idx(b_i + i, b_k + (tB + j), n)];
    s[idx(i + tB, j, dB)] = d_Dist[idx(b_i + (tB + i), b_k + j, n)];
    s[idx(i + tB, j + tB, dB)] = d_Dist[idx(b_i + (tB + i), b_k + (tB + j), n)];

    s[dBsq + idx(i, j, dB)] = d_Dist[idx(b_k + i, b_j + j, n)];
    s[dBsq + idx(i, j + tB, dB)] = d_Dist[idx(b_k + i, b_j + (tB + j), n)];
    s[dBsq + idx(i + tB, j, dB)] = d_Dist[idx(b_k + (tB + i), b_j + j, n)];
    s[dBsq + idx(i + tB, j + tB, dB)] = d_Dist[idx(b_k + (tB + i), b_j + (tB + j), n)];

    __syncthreads();
#pragma unroll
    for (int k = 0; k < dB; k++)
    {
        val0 = min(val0, s[idx(i, k, dB)] + s[dBsq + idx(k, j, dB)]);
        val1 = min(val1, s[idx(i, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
        val2 = min(val2, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j, dB)]);
        val3 = min(val3, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
    }
    // d to h
    d_Dist[idx(b_i + i, b_j + j, n)] = val0;
    d_Dist[idx(b_i + i, b_j + (tB + j), n)] = val1;
    d_Dist[idx(b_i + (tB + i), b_j + j, n)] = val2;
    d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)] = val3;
}

__global__ void phase3(int r, int *d_Dist, int n)
{
    __shared__ int s[2 * dB * dB];
    int b_i = (blockIdx.x + (blockIdx.x >= r)) << sf, b_j = (blockIdx.y + (blockIdx.y >= r)) << sf, b_k = r << sf;
    int i = threadIdx.y, j = threadIdx.x;

    /*step2: get all value in current block (i,j) for d_ij*/
    int val0 = d_Dist[idx(b_i + i, b_j + j, n)];
    int val1 = d_Dist[idx(b_i + i, b_j + (tB + j), n)];
    int val2 = d_Dist[idx(b_i + (tB + i), b_j + j, n)];
    int val3 = d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)];
    /*step3: get all value in block (i,k) then (k,j) as d_ik + d_kj */
    s[idx(i, j, dB)] = d_Dist[idx(b_i + i, b_k + j, n)];
    s[idx(i, j + tB, dB)] = d_Dist[idx(b_i + i, b_k + (tB + j), n)];
    s[idx(i + tB, j, dB)] = d_Dist[idx(b_i + (tB + i), b_k + j, n)];
    s[idx(i + tB, j + tB, dB)] = d_Dist[idx(b_i + (tB + i), b_k + (tB + j), n)];

    s[dBsq + idx(i, j, dB)] = d_Dist[idx(b_k + i, b_j + j, n)];
    s[dBsq + idx(i, j + tB, dB)] = d_Dist[idx(b_k + i, b_j + (tB + j), n)];
    s[dBsq + idx(i + tB, j, dB)] = d_Dist[idx(b_k + (tB + i), b_j + j, n)];
    s[dBsq + idx(i + tB, j + tB, dB)] = d_Dist[idx(b_k + (tB + i), b_j + (tB + j), n)];

    __syncthreads();
#pragma unroll
    for (int k = 0; k < dB; k++)
    {
        val0 = min(val0, s[idx(i, k, dB)] + s[dBsq + idx(k, j, dB)]);
        val1 = min(val1, s[idx(i, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
        val2 = min(val2, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j, dB)]);
        val3 = min(val3, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
    }

    d_Dist[idx(b_i + i, b_j + j, n)] = val0;
    d_Dist[idx(b_i + i, b_j + (tB + j), n)] = val1;
    d_Dist[idx(b_i + (tB + i), b_j + j, n)] = val2;
    d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)] = val3;
}

// **2D malloc (h to d)
// // cudaMallocPitch(&devPtr, &devPitch, Ncols * sizeof(float), Nrows);
// using 2D
// size_t pitch;
// cudaMallocPitch(&d_Dist, &pitch, n * sizeof(int), n);
// cudaMemcpy2D(d_Dist, pitch, h_Dist, n * sizeof(int), n * sizeof(int), n, cudaMemcpyHostToDevice);
// **2D mallo (d to h)
// cudaMemcpy2D(h_Dist, n * sizeof(int), d_Dist, pitch, n * sizeof(int), n, cudaMemcpyDeviceToHost); // *this has problem
// cudaMemcpy2D(h_Dist, pitch, d_Dist, n * sizeof(int), n * sizeof(int), n, cudaMemcpyDeviceToHost);
// // cudaMemcpy2D(devPtr, devPitch, hostPtr, hostPitch, Ncols * sizeof(float), Nrows, cudaMemcpyHostToDevice)
// ** pipeline the round 0 (extract from round = 0)
// stream
// round 0
// cudaStream_t stream[2];
// cudaStreamCreate(&stream[0]);
// cudaStreamCreate(&stream[1]);
// cudaEvent_t e_p1;
// cudaEventCreate(&e_p1);
// cudaMemcpyAsync(d_Dist, h_Dist, dB * dB, cudaMemcpyHostToDevice, stream[0]);
// cudaEventRecord(e_p1, stream[0]);

// cudaMemcpyAsync(out, d_out, size, D2H, stream[1]);
// phase1<<<1, threadsPerBlock>>>(0, d_Dist, n);
// phase2<<<dim3(2, round - 1), threadsPerBlock>>>(0, d_Dist, n); // two stripe horizontal, vertical
// phase3<<<dim3(round - 1, round - 1), threadsPerBlock>>>(0, d_Dist, n);