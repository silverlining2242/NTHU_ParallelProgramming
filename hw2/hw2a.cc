/* with vectorization */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define PNG_NO_SETJMP
#include <assert.h>
#include <emmintrin.h>
#include <png.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#define pack 8

int num_thread, width, height, *image, *image_check;
double left, right, lower, upper;
double iters;

void *cal(void *threadid)
{
  const int tid = *((int *)threadid);
  const double x_scaler = (right - left) / width;
  const double y_scaler = (upper - lower) / height;
  __m512d v_two = _mm512_set1_pd(2.0);
  __m512d v_four = _mm512_set1_pd(4.0);

  for (int j = 0; j < height; ++j)
  {
    double y0 = j * y_scaler + lower;
    __m512d v_y0 = _mm512_set1_pd(y0);
    int full_packs = (width - tid + num_thread - 1) / num_thread / 8;
    int max_idx = tid + full_packs * num_thread * 8;

    for (int i = tid; i < max_idx; i += num_thread * 8)
    {
      double x0_vals[8];
      for (int k = 0; k < 8; ++k)
      {
        int col_idx = i + k * num_thread;
        if (col_idx < width) 
          x0_vals[k] = col_idx * x_scaler + left;
      }

      __m512d v_x0 = _mm512_loadu_pd(x0_vals);
      __m512d v_x = _mm512_setzero_pd();
      __m512d v_y = _mm512_setzero_pd();
      __m512d v_length_squared = _mm512_setzero_pd();

      int repeats[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      int lock[8] = {0, 0, 0, 0, 0, 0, 0, 0};

      __mmask8 active_mask = 0xFF; // Start with all 8 elements active

      while (active_mask)
      {
        // check prev iter in lock array (= put it at the last section of while loop)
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
        // use mask to determine which element is valid on prev lock array
        active_mask = 0;
        for (int k = 0; k < 8; ++k)
        {
          if (!lock[k])
            active_mask |= (1 << k); // set bit for active elements
        }

        // must use mask to only operate on valid element (otherwise WA)
        __m512d x_x = _mm512_mask_mul_pd(v_x, active_mask, v_x, v_x);
        __m512d y_y = _mm512_mask_mul_pd(v_y, active_mask, v_y, v_y);
        __m512d temp = _mm512_mask_add_pd(_mm512_sub_pd(x_x, y_y), active_mask, _mm512_sub_pd(x_x, y_y), v_x0);

        v_y = _mm512_mask_add_pd(v_y, active_mask, _mm512_mul_pd(_mm512_mul_pd(v_x, v_y), v_two), v_y0);
        v_x = temp;
        v_length_squared = _mm512_mask_add_pd(v_length_squared, active_mask, _mm512_mul_pd(v_x, v_x), _mm512_mul_pd(v_y, v_y));
      }

      for (int k = 0; k < 8; ++k)
      {
        int index = j * width + i + k * num_thread;
        if (index < width * height)
          image[index] = repeats[k];
      }
    }
    // rest
    for (int i = max_idx; i < width; i += num_thread)
    {
      double x0 = i * x_scaler + left;
      double x = 0;
      double y = 0;
      double length_squared = 0;
      int repeats = 0;

      while (repeats < iters && length_squared < 4)
      {
        double temp = x * x - y * y + x0;
        y = 2 * x * y + y0;
        x = temp;
        length_squared = x * x + y * y;
        ++repeats;
      }
      image[j * width + i] = repeats;
    }
  }
  pthread_exit(NULL);
}

void write_png(const char *filename, const int *buffer)
{
  FILE *fp = fopen(filename, "wb");
  assert(fp);
  png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  assert(png_ptr);
  png_infop info_ptr = png_create_info_struct(png_ptr);
  assert(info_ptr);
  png_init_io(png_ptr, fp);
  png_set_IHDR(png_ptr, info_ptr, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_set_filter(png_ptr, 0, PNG_NO_FILTERS);
  png_write_info(png_ptr, info_ptr);
  png_set_compression_level(png_ptr, 1);
  size_t row_size = 3 * width * sizeof(png_byte);
  png_bytep row = (png_bytep)malloc(row_size);
  for (int y = 0; y < height; ++y)
  {
    memset(row, 0, row_size);
    for (int x = 0; x < width; ++x)
    {
      int p = buffer[(height - 1 - y) * width + x];
      png_bytep color = row + x * 3;
      if (p != iters)
      {
        if (p & 16)
        {
          color[0] = 240;
          color[1] = color[2] = (p & 15) << 4;
        }
        else
          color[0] = (p & 15) << 4;
      }
    }
    png_write_row(png_ptr, row);
  }
  free(row);
  png_write_end(png_ptr, NULL);
  png_destroy_write_struct(&png_ptr, &info_ptr);
  fclose(fp);
}

int main(int argc, char **argv)
{
  /* detect how many CPUs are available */
  cpu_set_t cpu_set;
  sched_getaffinity(0, sizeof(cpu_set), &cpu_set);
  num_thread = CPU_COUNT(&cpu_set);
  int tid[num_thread];
  pthread_t thread[num_thread];

  /* argument parsing */
  assert(argc == 9);
  const char *filename = argv[1];
  iters = strtol(argv[2], 0, 10);
  left = strtod(argv[3], 0);
  right = strtod(argv[4], 0);
  lower = strtod(argv[5], 0);
  upper = strtod(argv[6], 0);
  width = strtol(argv[7], 0, 10);
  height = strtol(argv[8], 0, 10);

  /* allocate memory for image */
  image = (int *)malloc(width * height * sizeof(int));
  image_check = (int *)malloc(width * height * sizeof(int));
  assert(image);

  /* mandelbrot set */
  for (int i = 0; i < num_thread; ++i)
  {
    tid[i] = i;
    pthread_create(&thread[i], NULL, cal, (void *)&tid[i]);
  }
  for (int i = 0; i < num_thread; ++i)
    pthread_join(thread[i], NULL);

  for (int j = 50; j < 60; j++) // print first 10 rows as a test
  {
    for (int i = 400; i < 410; i++) // print first 10 columns
      printf("%d ", image[j * width + i]);
    printf("\n");
  }

  /* draw and cleanup */
  write_png(filename, image);
  free(image);
  pthread_exit(NULL);
  return 0;
}
