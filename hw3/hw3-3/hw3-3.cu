#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <omp.h>
// #include <nvtx3/nvToolsExt.h> // Include NVTX
#include <iostream>
// #define TIME 0

const int INF = 1073741823;
void input(char *inFileName);
void output(char *outFileName);
void block_FW();
__global__ void phase1(int r, int *d_Dist, int n);
__global__ void phase2(int r, int *d_Dist, int n);
__global__ void phase3(int r, int *d_Dist, int n, int start);

// dB is can also be used in both host and device
constexpr int tB = 32;     // 32
constexpr int dB = 64;     // 64
constexpr int dBsq = 4096; // = dB * dB = 4096
constexpr int sf = 6;      // 2^6 = dB = 6

int n, m, n_origin;
int *h_Dist, *d_Dist[2];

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
    // **padding n to the nearest multiple of dB
    int remainder = n % dB;
    if (remainder != 0)
    {
        n += dB - remainder;
    }
    cudaMallocHost(&h_Dist, n * n * sizeof(int));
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
#pragma omp parallel num_threads(2) // use threads to parallel use two gpu
    {
        int id_gpu = omp_get_thread_num();
        int round = n / dB;
        int start = (id_gpu == 0) ? 0 : round / 2;
        int size = (id_gpu == 0) ? round / 2 : (round + 1) / 2; // gpu0 : first 7/2 = 3, gpu1: + rest = 4

        cudaSetDevice(id_gpu);
        cudaMalloc(&d_Dist[id_gpu], n * n * sizeof(int));
#pragma omp barrier
        cudaMemcpy(d_Dist[id_gpu] + (start * dB * n), h_Dist + (start * dB * n), size * dB * n * sizeof(int), cudaMemcpyHostToDevice);
        for (int r = 0; r < round; r++)
        {
            int own = (r >= start && r < start + size); // own the data, need to share to the other
            if (own)
                cudaMemcpyPeer(d_Dist[!id_gpu] + (r * dB * n), !id_gpu, d_Dist[id_gpu] + (r * dB * n), id_gpu, dB * n * sizeof(int));
#pragma omp barrier // must to wait to get from partner data
            phase1<<<1, dim3(tB, tB)>>>(r, d_Dist[id_gpu], n);
            phase2<<<dim3(2, round - 1), dim3(tB, tB)>>>(r, d_Dist[id_gpu], n);
            phase3<<<dim3(size, round - 1), dim3(tB, tB)>>>(r, d_Dist[id_gpu], n, start);
        }
        cudaMemcpy(h_Dist + (start * dB * n), d_Dist[id_gpu] + (start * dB * n), size * dB * n * sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(d_Dist[id_gpu]);
    }
}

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

__global__ void phase2(int r, int *d_Dist, int n)
{
    /*Step1: Idx calc in global(Dist)/ SMEM: BFW idx/ thread idx */
    __shared__ int s[2 * dB * dB];
    // dim3(2, round - 1), think of two array of (round -1), x = 0/1 for vertical/ horozontal
    // (blockIdx.y >= r ) add one block to skip pivot block
    int add1 = (blockIdx.y >= r) ? 1 : 0;
    int b_i = (blockIdx.x * r + (!blockIdx.x) * (blockIdx.y + add1)) << sf;
    int b_j = (blockIdx.x * (blockIdx.y + add1) + (!blockIdx.x) * r) << sf;
    int b_k = r << sf; // pivot block index
    int i = threadIdx.y, j = threadIdx.x;

    /*Step2: copy global to SMEM and sync*/
    int v0 = d_Dist[idx(b_i + i, b_j + j, n)];
    int v1 = d_Dist[idx(b_i + i, b_j + (tB + j), n)];
    int v2 = d_Dist[idx(b_i + (tB + i), b_j + j, n)];
    int v3 = d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)];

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
        v0 = min(v0, s[idx(i, k, dB)] + s[dBsq + idx(k, j, dB)]);
        v1 = min(v1, s[idx(i, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
        v2 = min(v2, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j, dB)]);
        v3 = min(v3, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
    }
    // d to h
    d_Dist[idx(b_i + i, b_j + j, n)] = v0;
    d_Dist[idx(b_i + i, b_j + (tB + j), n)] = v1;
    d_Dist[idx(b_i + (tB + i), b_j + j, n)] = v2;
    d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)] = v3;
}

__global__ void phase3(int r, int *d_Dist, int n, int start) // **add here
{
    __shared__ int s[2 * dB * dB]; 
    int add1 = (blockIdx.y >= r) ? 1 : 0;
    int b_i = (blockIdx.x + start) << sf; // **replace (blockIdx.x>=r) -> to start
    int b_j = (blockIdx.y + add1) << sf;
    int b_k = r << sf;
    int i = threadIdx.y, j = threadIdx.x;

    /*step2: get all value in current block (i,j) for d_ij*/
    int v0 = d_Dist[idx(b_i + i, b_j + j, n)];
    int v1 = d_Dist[idx(b_i + i, b_j + (tB + j), n)];
    int v2 = d_Dist[idx(b_i + (tB + i), b_j + j, n)];
    int v3 = d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)];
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
        v0 = min(v0, s[idx(i, k, dB)] + s[dBsq + idx(k, j, dB)]);
        v1 = min(v1, s[idx(i, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
        v2 = min(v2, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j, dB)]);
        v3 = min(v3, s[idx(i + tB, k, dB)] + s[dBsq + idx(k, j + tB, dB)]);
    }

    d_Dist[idx(b_i + i, b_j + j, n)] = v0;
    d_Dist[idx(b_i + i, b_j + (tB + j), n)] = v1;
    d_Dist[idx(b_i + (tB + i), b_j + j, n)] = v2;
    d_Dist[idx(b_i + (tB + i), b_j + (tB + j), n)] = v3;
}