#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <iostream>
#include <cuda_runtime.h>
#include <vector>

static int B, N, d; // batch size, seq length, embedding dim
static float *Q = nullptr;
static float *K = nullptr;
static float *V = nullptr;
static float *O = nullptr;

#define CHECK_CUDA_ERR()                                           \
    do                                                             \
    {                                                              \
        cudaError_t err = cudaGetLastError();                      \
        if (err != cudaSuccess)                                    \
        {                                                          \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl;     \
            exit(EXIT_FAILURE);                                    \
        }                                                          \
    } while (0)

/*Tiled matrix multiplication*/
// calc AB = M*N , where A = M*K, B = K*N  A, B, C is pointer to device
template <int TILE>
__global__ void matmul_shared(
    const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C,
    int M, int K, int N, float alpha, float beta)
{
    // (row,col) in the output C
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    // shared memory tiles
    __shared__ float Asub[TILE][TILE];
    __shared__ float Bsub[TILE][TILE];

    float val = 0.0f;
    int numTiles = (K + TILE - 1) / TILE; // ceil of K/TILE

    for (int t = 0; t < numTiles; t++)
    {
        // d_ ponter is 1D but share is 2D, and A, B is different dim
        // Asmem[ty][tx] = A[row, t*TILE+tx]
        // Bsmem[ty][tx] = B[t*TILE+ty, col]
        int A_row = row;
        int A_col = t * TILE + threadIdx.x;
        if (A_row < M && A_col < K) // check boundary as we put ceil to k/ TILE size
            Asub[threadIdx.y][threadIdx.x] = A[A_row * K + A_col];
        else
            Asub[threadIdx.y][threadIdx.x] = 0.f;

        int B_row = t * TILE + threadIdx.y;
        int B_col = col;
        if (B_row < K && B_col < N)
            Bsub[threadIdx.y][threadIdx.x] = B[B_row * N + B_col];
        else
            Bsub[threadIdx.y][threadIdx.x] = 0.f;

        __syncthreads();

        // multiply in SMEM
        for (int i = 0; i < TILE; i++)
        {
            val += Asub[threadIdx.y][i] * Bsub[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N)
    {
        // Combine with alpha/beta
        C[row * N + col] = alpha * val + beta * C[row * N + col];
    }
}

// 2-1: find max in each row
__global__ void kernel_rowmax(const float *S, float *rowMax, int N)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N)
    {
        float maxVal = -1e30f;
        for (int col = 0; col < N; col++)
        {
            float v = S[row * N + col];
            if (v > maxVal)
                maxVal = v;
        }
        rowMax[row] = maxVal;
    }
}

// 2-2: get exp S[row,col] = exp(S[row,col] - rowMax[row])
__global__ void kernel_rowexp(float *S, const float *rowMax, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N)
    {
        float val = S[row * N + col];
        val = expf(val - rowMax[row]);
        S[row * N + col] = val;
    }
}

// 2-3: row sum, each row of S, sum up columns => rowSum[row].
__global__ void kernel_rowsum(const float *S, float *rowSum, int N)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N)
    {
        float s = 0.f;
        for (int col = 0; col < N; col++)
        {
            s += S[row * N + col];
        }
        rowSum[row] = s;
    }
}

// 2-4: row norm, S[row,col] = S[row,col] / rowSum[row]
__global__ void kernel_rownorm(float *S, const float *rowSum, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N)
    {
        float val = S[row * N + col];
        float s = rowSum[row];
        if (s > 0.f)
            val /= s;
        else
            val = 0.f;
        S[row * N + col] = val;
    }
}
/*flashattention*/
// d_Q,K,V are all N * d
// it's like pipeline
void flash_attention_cuda(const float *d_Q, const float *d_K, const float *d_V, float *d_O, int N, int dmodel)
{
    /*step1:  S = QK^T / sqrt(d)*/
    // Q = N*D, K^T = D*N -> S = N*N , it's inner product of QK = K^T * Q = Q*K^T
    float *d_S = nullptr;
    cudaMalloc((void **)&d_S, N * N * sizeof(float));
    CHECK_CUDA_ERR();

    {
        const int TILE = 16; // TILE size
        dim3 block(TILE, TILE);
        dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

        float alpha = 1.f / sqrtf((float)dmodel);
        float beta = 0.f; // S init with 0
        // matmul_shared: C(MxN) = A(MxK) * B(KxN)
        // Here: A=Q(NxD), B=K^T(DxN)
        float *d_KT = nullptr;
        cudaMalloc((void **)&d_KT, N * dmodel * sizeof(float));

        {
            std::vector<float> h_KT(N * dmodel);
            // h_K is N*D, want h_KT is D*N, to match A = D*N
            // h_KT[ r * N + c ] = K[c * d + r ]
            // r in [0, d), c in [0, N)
            cudaMemcpy(h_KT.data(), d_K, N * dmodel * sizeof(float), cudaMemcpyDeviceToHost);
            CHECK_CUDA_ERR();
            // .data() get the first element of array address
            // do the transpose on the host and then copy back to device
            std::vector<float> h_KT_out(dmodel * N);
            for (int r = 0; r < dmodel; r++)
            {
                for (int c = 0; c < N; c++)
                {
                    h_KT_out[r * N + c] = h_KT[c * dmodel + r];
                }
            }
            // Copy h_KT_out => d_KT
            cudaMemcpy(d_KT, h_KT_out.data(), N * dmodel * sizeof(float), cudaMemcpyHostToDevice);
            CHECK_CUDA_ERR();
        }

        // matmul using tile algorithm
        matmul_shared<TILE><<<grid, block>>>(d_Q, d_KT, d_S, N, dmodel, N, alpha, beta);
        CHECK_CUDA_ERR();

        cudaFree(d_KT);
    }

    /*step2: row-wise on S(N*N )*/
    {
        // rowmax
        float *d_rowMax = nullptr;
        float *d_rowSum = nullptr;
        cudaMalloc((void **)&d_rowMax, N * sizeof(float));
        cudaMalloc((void **)&d_rowSum, N * sizeof(float));
        CHECK_CUDA_ERR();

        // 2-1: find row max
        {
            int blockSize = 128;
            int gridSize = (N + blockSize - 1) / blockSize;
            kernel_rowmax<<<gridSize, blockSize>>>(d_S, d_rowMax, N);
            CHECK_CUDA_ERR();
        }
        // 2-2: get exp
        {
            dim3 block2D(16, 16);
            dim3 grid2D((N + 15) / 16, (N + 15) / 16);
            kernel_rowexp<<<grid2D, block2D>>>(d_S, d_rowMax, N);
            CHECK_CUDA_ERR();
        }
        // 2-3: row sum
        {
            int blockSize = 128;
            int gridSize = (N + blockSize - 1) / blockSize;
            kernel_rowsum<<<gridSize, blockSize>>>(d_S, d_rowSum, N);
            CHECK_CUDA_ERR();
        }
        // 2-4: row norm
        {
            dim3 block2D(16, 16);
            dim3 grid2D((N + 15) / 16, (N + 15) / 16);
            kernel_rownorm<<<grid2D, block2D>>>(d_S, d_rowSum, N);
            CHECK_CUDA_ERR();
        }

        cudaFree(d_rowMax);
        cudaFree(d_rowSum);
    }

    /*step3: O = S x V*/
    // S is NxN, V is NxD -> O is NxD
    {
        const int TILE = 16;
        dim3 block(TILE, TILE);
        dim3 grid((dmodel + TILE - 1) / TILE, (N + TILE - 1) / TILE);

        float alpha = 1.f;
        float beta = 0.f;
        // standard matmul: O (N * D) = A(N*N) * B (N*D)
        matmul_shared<TILE><<<grid, block>>>(d_S, d_V, d_O, N, N, dmodel, alpha, beta);
        CHECK_CUDA_ERR();
    }

    cudaFree(d_S);
}

void input(const char *filename)
{
    FILE *fp = fopen(filename, "rb");

    fread(&B, sizeof(int), 1, fp);
    fread(&N, sizeof(int), 1, fp);
    fread(&d, sizeof(int), 1, fp);

    Q = (float *)malloc(B * N * d * sizeof(float)); // B's N*d*size of float, but we process one unit of n*d*size
    K = (float *)malloc(B * N * d * sizeof(float));
    V = (float *)malloc(B * N * d * sizeof(float));
    O = (float *)malloc(B * N * d * sizeof(float));

    for (int b = 0; b < B; b++)
    {
        fread(Q + (b * N * d), sizeof(float), N * d, fp);
        fread(K + (b * N * d), sizeof(float), N * d, fp);
        fread(V + (b * N * d), sizeof(float), N * d, fp);
    }

    memset(O, 0, B * N * d * sizeof(float));

    fclose(fp);
}

void output(const char *filename)
{
    FILE *fp = fopen(filename, "wb");
    fwrite(O, sizeof(float), B * N * d, fp);

    free(Q);
    free(K);
    free(V);
    free(O);
    fclose(fp);
}

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::cerr << "Usage: " << argv[0] << " <input.bin> <output.bin>\n";
        return 1;
    }

    input(argv[1]);
    std::cout << "(B,N,d) = (" << B << "," << N << "," << d << ")\n";

    double total_time = 0.0;
    for (int b = 0; b < B; b++)
    {
        // malloc single batch of Q, K, V, O = N*d and copy h to d
        float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
        cudaMalloc((void **)&d_Q, N * d * sizeof(float));
        cudaMalloc((void **)&d_K, N * d * sizeof(float));
        cudaMalloc((void **)&d_V, N * d * sizeof(float));
        cudaMalloc((void **)&d_O, N * d * sizeof(float));
        CHECK_CUDA_ERR();

        cudaMemcpy(d_Q, Q + b * N * d, N * d * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, K + b * N * d, N * d * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, V + b * N * d, N * d * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_O, 0, N * d * sizeof(float));
        CHECK_CUDA_ERR();

        // time
        cudaDeviceSynchronize();
        double start = static_cast<double>(clock()) / CLOCKS_PER_SEC;

        // execute
        flash_attention_cuda(d_Q, d_K, d_V, d_O, N, d);
        // time
        cudaDeviceSynchronize();
        double end = static_cast<double>(clock()) / CLOCKS_PER_SEC;
        total_time += (end - start);

        // copy final O to h and free pointer on d
        cudaMemcpy(O + b * N * d, d_O, N * d * sizeof(float), cudaMemcpyDeviceToHost);
        CHECK_CUDA_ERR();

        cudaFree(d_Q);
        cudaFree(d_K);
        cudaFree(d_V);
        cudaFree(d_O);
        CHECK_CUDA_ERR();
    }
    // time
    std::cout << "Total GPU time ~ " << total_time << " s\n";

    output(argv[2]);

    return 0;
}
