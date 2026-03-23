#include <iostream>

using namespace std;

#define w 9
#define h 6

// Kernel definition
/* as the grid size = MatAdd func(kernel) needed size [6][9]!
unlike seq code we look for(int i = 0; i < 6; i++) for (int j = 0; j<9; j++)
**use threadIdx (it's like iterator i, j) and it executed in 32's thread concurrently!!
each thread process only one of C[j][i] = A[j][i] + B[j][i];
1st warp : 0-31 threadIdx, 2nd warp: 32-63 threadIdx...
*/
__global__ void MatAdd(float A[h][w], float B[h][w], float C[h][w]) // CPU calls, GPU exe.
{
  // blockIdx(for the whole kernel) always start from 0 (it's logically)
  // how many block's we need depends on how large the kernal is!
  int i = blockIdx.x * blockDim.x + threadIdx.x; // Column index
  int j = blockIdx.y * blockDim.y + threadIdx.y; // Row index

  // print check
  printf("threadIdx: (%d, %d), i,j: (%d, %d)\n", threadIdx.x, threadIdx.y, i, j);
  if (i < w && j < h) // not necessary as we declare grid = kernel size

  {
    C[j][i] = A[j][i] + B[j][i]; // C[height][width] C[y][x]
  }
}

int main()
{
  // 1. Host memory allocation
  float A[h][w], B[h][w], C[h][w]; // 9 * 6 A[y][x]

  // 1-2. assign value to the CPU pointer
  for (int j = 0; j < h; j++)
  {
    for (int i = 0; i < w; i++)
    {
      A[j][i] = static_cast<float>(j * w + i); // Example: sequential numbers
      B[j][i] = static_cast<float>(i * h + j); // Example: transpose-like pattern
    }
  }

  // 2. Device memory allocation
  // __host__ __device__ cudaError_t cudaMalloc ( void** devPtr, size_t size )
  // use pointer to pointer to *( *devPtr) to change what *d_A to point to GPU address
  // e.g int *arr;
  // ->(1)arr: dtype int*(pointer) (2) *arr: derefence, dtype int (3) **arr: dtype int ** (ponter to pointer) = &arr (logically equal, despite &arr not actual pointer)
  float(*d_A)[w], (*d_B)[w], (*d_C)[w];
  cudaMalloc((void **)&d_A, h * w * sizeof(float));
  cudaMalloc((void **)&d_B, h * w * sizeof(float));
  cudaMalloc(&d_C, h * w * sizeof(float)); // casting to (void **) can obmit

  // 3. Copy data from host to device
  // __host__ cudaError_t cudaMemcpy (void* dst, const void* src, size_t count, cudaMemcpyKind kind )
  // both are using pointer data type void *dst, void *src !
  cudaMemcpy(d_A, A, h * w * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, h * w * sizeof(float), cudaMemcpyHostToDevice);

  // 4. Kernel launch,
  // 4-1 define size of block (1 block is made of # of threads in x/y -axis)
  dim3 threadsPerBlock(3, 3); // Each block is 3x3 threads usually it's (16,16)
  // 4-2 define size of grid(=size of kernal need)(1 grid is made of # of blocks in x/y -axis)
  dim3 blocksPerGrid((w + threadsPerBlock.x - 1) / threadsPerBlock.x,
                     (h + threadsPerBlock.y - 1) / threadsPerBlock.y);
  // the matrix n + (k -1) = ceiling of n/k
  MatAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C); // cpu calls
  // arg is (void *, ..) all pointer that value is GPU address
  //  cudaDeviceSynchronize(); //need?

  // 5. Copy result back to host
  cudaMemcpy(C, d_C, h * w * sizeof(float), cudaMemcpyDeviceToHost); // cpu calls

  // 6. Print result matrix
  std::cout << "Matrix C (Result):\n";
  for (int j = 0; j < h; j++)
  {
    for (int i = 0; i < w; i++)
    {
      std::cout << C[j][i] << " ";
    }
    std::cout << "\n";
  }

  // 7. Free device memory
  // __host__ __device__ cudaError_t cudaFree ( void* devPtr )
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  return 0;
}
