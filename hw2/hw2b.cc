/* without vectorization */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define PNG_NO_SETJMP
#include <assert.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <png.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

void write_png(const char *filename, const int iters, const int width, const int height, const int *buffer, const int size, const int chunksize_mpi);

int main(int argc, char **argv)
{
  /* initial MPI*/
  int rank, size;
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  /* argument parsing */
  assert(argc == 9);
  const char *filename = argv[1];
  const int iters = strtol(argv[2], 0, 10);
  const double left = strtod(argv[3], 0);
  const double right = strtod(argv[4], 0);
  const double lower = strtod(argv[5], 0);
  const double upper = strtod(argv[6], 0);
  const int width = strtol(argv[7], 0, 10);
  const int height = strtol(argv[8], 0, 10);

  /* handle arbitrary number of processes */
  MPI_Group WORLD_GROUP, USED_GROUP;
  MPI_Comm USED_COMM = MPI_COMM_WORLD;
  if (size > height) // # of procs > # of tests
  {
    MPI_Comm_group(MPI_COMM_WORLD, &WORLD_GROUP);
    int range[1][3] = {{0, height - 1, 1}}; // start, end, stride
    MPI_Group_range_incl(WORLD_GROUP, 1, range, &USED_GROUP);
    // ensure the rank >= height will excl. from USED_COMM
    MPI_Comm_create(MPI_COMM_WORLD, USED_GROUP, &USED_COMM);
    if (USED_COMM == MPI_COMM_NULL)
    {
      MPI_Finalize();
      return 0;
    }
    size = height;
  }

  /* mandelbrot set */
  // mpi: chunksize_mpi the row to different mpi process
  const int chunksize_mpi = ceil((double)height / size); //*must use double
  const double x_scaler = (right - left) / width;
  const double y_scaler = (upper - lower) / height;
  const int num_thread = omp_get_num_procs();
  int *image_local_mpi = (int *)malloc(chunksize_mpi * width * sizeof(int));
  int idx_row = 0;

  for (int j = height - 1 - rank; j >= 0; j -= size)
  {
    double y0 = j * y_scaler + lower;

#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < width; i += 8)
    {
      double x0_vals[8];
      for (int k = 0; k < 8; ++k)
      {
        int col_idx = i + k;
        if (col_idx < width)
          x0_vals[k] = col_idx * x_scaler + left;
      }

      __m512d v_x0 = _mm512_loadu_pd(x0_vals);
      __m512d v_x = _mm512_setzero_pd();
      __m512d v_y = _mm512_setzero_pd();
      __m512d v_y0 = _mm512_set1_pd(y0);
      __m512d v_length_squared = _mm512_setzero_pd();
      __m512d v_two = _mm512_set1_pd(2.0);
      __m512d v_four = _mm512_set1_pd(4.0);

      int repeats[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      int lock[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      __mmask8 active_mask = 0xFF;

      while (active_mask)
      {
        for (int k = 0; k < 8; ++k)
        {
          if (!lock[k])
          {
            double len_sq_val = ((double *)&v_length_squared)[k];
            if (repeats[k] < iters && len_sq_val < 4.0)
              ++repeats[k];
            else
              lock[k] = 1;
          }
        }
        active_mask = 0;
        for (int k = 0; k < 8; ++k)
        {
          if (!lock[k])
            active_mask |= (1 << k);
        }

        __m512d x_x = _mm512_mask_mul_pd(v_x, active_mask, v_x, v_x);
        __m512d y_y = _mm512_mask_mul_pd(v_y, active_mask, v_y, v_y);
        __m512d temp = _mm512_mask_add_pd(_mm512_sub_pd(x_x, y_y), active_mask, _mm512_sub_pd(x_x, y_y), v_x0);

        v_y = _mm512_mask_add_pd(v_y, active_mask, _mm512_mul_pd(_mm512_mul_pd(v_x, v_y), v_two), v_y0);
        v_x = temp;
        v_length_squared = _mm512_mask_add_pd(v_length_squared, active_mask, _mm512_mul_pd(v_x, v_x), _mm512_mul_pd(v_y, v_y));
      }

      for (int k = 0; k < 8; ++k)
      {
        int col_idx = i + k;
        if (col_idx < width)
        {
          image_local_mpi[idx_row * width + col_idx] = repeats[k];
        }
      }
    }
    ++idx_row;
  }

  /* allocate memory for image */
  int *image_global_mpi = (int *)malloc(size * chunksize_mpi * width * sizeof(int));
  MPI_Gather(image_local_mpi, chunksize_mpi * width, MPI_INT, image_global_mpi, chunksize_mpi * width, MPI_INT, 0, USED_COMM);
  // MPI_Gather collect in rank's order 0, 1, 2.., so don't specify rank as offet.

  /* draw and cleanup */
  if (rank == 0)
    write_png(filename, iters, width, height, image_global_mpi, size, chunksize_mpi);
  free(image_local_mpi);
  free(image_global_mpi);
  MPI_Finalize();
  return 0;
}

void write_png(const char *filename, const int iters, const int width, const int height, const int *buffer, const int size, const int chunksize_mpi) // buffer = image_global_mpi
{
  FILE *fp = fopen(filename, "wb");
  png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  png_infop info_ptr = png_create_info_struct(png_ptr);
  png_init_io(png_ptr, fp);
  png_set_IHDR(png_ptr, info_ptr, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_set_filter(png_ptr, 0, PNG_NO_FILTERS);
  png_write_info(png_ptr, info_ptr);
  png_set_compression_level(png_ptr, 1);
  size_t row_size = 3 * width * sizeof(png_byte);
  png_bytep row = (png_bytep)malloc(row_size);
  int y = 0;
  for (int k = 0; k < height; ++k)
  {
    memset(row, 0, row_size);
    for (int x = 0; x < width; ++x)
    {
      int p = buffer[y * width + x]; // e.g size =5 , y = 0, 5, 10...
      png_bytep color = row + x * 3;
      if (p != iters)
      {
        if (p & 16)
        {
          color[0] = 240;
          color[1] = color[2] = (p & 15) << 4; // p%16 = p & 15
        }
        else
          color[0] = (p & 15) << 4;
      }
    }
    png_write_row(png_ptr, row);
    // we need to write according to the rank
    y += chunksize_mpi;            // e.g 18(0~17) test, size = 5 , y= 0, 5, 10, 15
    if (y >= chunksize_mpi * size) // y = 20 >= 4*5(20) -> mod= 0
      y = y % chunksize_mpi + 1;   // loop from the start 0+1 = 1.
  }
  free(row);
  png_write_end(png_ptr, NULL);
  png_destroy_write_struct(&png_ptr, &info_ptr);
  fclose(fp);
}