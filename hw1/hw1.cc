#include <iostream>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <queue>
#include <omp.h>
#include <mpi.h>
#include <boost/sort/spreadsort/float_sort.hpp>
#include <nvtx3/nvToolsExt.h> // Include NVTX
#define TIMECALC 0
/*v5_final version with time profile - fix load balance */
using namespace std;

/* the number of data elements in each process */
int N = 0;
int N2 = 0;
bool edgecheck = false; // if it's tail rank
bool earlycheck = true; // when Number is <2, can't early check
float send_buffer[2];
float partner_temp[2];

void print_check(float *arr, int rank, int size);

void parallel_sort(float *data, int rank, int size)
{
    // for each phase
    for (int phase = 0; phase < size; phase++)
    {
#ifdef TIMECALC
        nvtxRangePush("Compute-iteration, decide partner");
#endif
        /*1. decide partner */
        int partner_rank;
        if (!(phase & 1))
            partner_rank = (!(rank & 1)) ? rank + 1 : rank - 1;
        else
            partner_rank = (!(rank & 1)) ? rank - 1 : rank + 1;
            // int ischange = 0;
#ifdef TIMECALC
        nvtxRangePop();
#endif
        // if partner rank is not valid, move on next phase
        if (partner_rank < 0 || partner_rank >= size)
            continue;
            /*2. early check: send and receive only tail and front to avoid large chunnk exchange*/
#ifdef TIMECALC
        nvtxRangePush("Compute-iteration, early check1");
#endif
        int n = (edgecheck && rank == size - 1) ? N2 : N;         // itself data length
        int m = (edgecheck && partner_rank == size - 1) ? N2 : N; // partner data length
        float *partner_data = new float[m];

        if (earlycheck)
        {
            send_buffer[0] = data[0];
            send_buffer[1] = data[n - 1];

#ifdef TIMECALC
            nvtxRangePop();
            nvtxRangePush("Communication Time-forearly check");
#endif
            MPI_Sendrecv(
                send_buffer, 2, MPI_FLOAT, partner_rank, 0,
                partner_temp, 2, MPI_FLOAT, partner_rank, 0,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);
#ifdef TIMECALC
            nvtxRangePop();
            nvtxRangePush("Compute-iteration, early check2");
#endif
            if (rank < partner_rank)
            {
                if (send_buffer[1] < partner_temp[0])
                {
                    delete[] partner_data;
                    continue;
                }
            }
            else
            {
                if (send_buffer[0] > partner_temp[1])
                {
                    delete[] partner_data;
                    continue;
                }
            }
        }
#ifdef TIMECALC
        nvtxRangePop();
        nvtxRangePush("Communication Time-all chunk");
#endif
        /*3. rec whole chunk of partner data, and send whole chunk of itself*/
        // use Sendrecv -> speed up about x3
        MPI_Sendrecv(
            data, n, MPI_FLOAT, partner_rank, 0,         // Send
            partner_data, m, MPI_FLOAT, partner_rank, 0, // Receive
            MPI_COMM_WORLD, MPI_STATUS_IGNORE            // Communicator and status
        );
#ifdef TIMECALC
        nvtxRangePop();
        nvtxRangePush("Compute-iteration. in-place merge");
#endif

        // printf("bef (%d, %d, %d)(phase, itself, partn) get: \n", phase, rank, partner_rank);
        // print_check(partner_data, partner_rank, size);

        /*4. Use in-place merge to take smaller or bigger without copy, after holding both itself data and partner's data */

        queue<float> temp;
        if (rank < partner_rank) // take smaller one
        {
            int idx_mine = 0;
            int idx_partner = 0;
            while (idx_mine < n)
            {
                if (temp.empty())
                {
                    if (idx_partner >= m) // no temp and no partner_Data
                        idx_mine++;
                    else
                    { // no temp and has parnter, compare with parnter
                        if (data[idx_mine] <= partner_data[idx_partner])
                            idx_mine++;
                        else
                        {
                            temp.push(data[idx_mine]);
                            data[idx_mine++] = partner_data[idx_partner++];
                        }
                    }
                }
                else
                {
                    float front = temp.front();
                    if (idx_partner >= m) // no partner left, data vs temp
                    {
                        if (data[idx_mine] <= front)
                            idx_mine++;
                        else
                        {
                            temp.push(data[idx_mine]); //** */
                            data[idx_mine++] = front;
                            temp.pop();
                        }
                    }
                    else // need to compare data vs parnter vs temp
                    {
                        if (data[idx_mine] <= partner_data[idx_partner] && data[idx_mine] <= front)
                            idx_mine++;
                        else
                        {
                            temp.push(data[idx_mine]); //** */
                            if (partner_data[idx_partner] < front)
                            {
                                data[idx_mine++] = partner_data[idx_partner++];
                            }
                            else if (front <= partner_data[idx_partner])
                            {
                                data[idx_mine++] = front;
                                temp.pop();
                            }
                        }
                    }
                }
            }
        }
        else // take bigger ones (rank > partner)
        {
            int idx_mine = n - 1;
            int idx_partner = m - 1;

            while (idx_mine >= 0)
            {
                if (temp.empty())
                {
                    if (idx_partner < 0) // no temp and partner_Data
                        idx_mine--;
                    else
                    { // no temp and has parnter, compare with parnter
                        if (data[idx_mine] >= partner_data[idx_partner])
                            idx_mine--;
                        else
                        {
                            temp.push(data[idx_mine]);
                            data[idx_mine--] = partner_data[idx_partner--];
                        }
                    }
                }
                else
                {
                    float front = temp.front();
                    if (idx_partner < 0) // no partner left, data vs temp
                    {
                        if (data[idx_mine] >= front)
                            idx_mine--;
                        else
                        {
                            temp.push(data[idx_mine]); //** */
                            data[idx_mine--] = front;
                            temp.pop();
                        }
                    }
                    else
                    {
                        if (data[idx_mine] >= partner_data[idx_partner] && data[idx_mine] >= front)
                            idx_mine--;
                        else
                        {
                            temp.push(data[idx_mine]); //**
                            if (partner_data[idx_partner] > front)
                            {
                                data[idx_mine--] = partner_data[idx_partner--];
                            }
                            else if (front >= partner_data[idx_partner])
                            {
                                data[idx_mine--] = front;
                                temp.pop();
                            }
                        }
                    }
                }
            }
        }

        // printf("aft (%d, %d, %d)(phase, itself, partn) get: ", phase, rank, partner_rank);
        // print_check(data, rank, size);

        // memory
        delete[] partner_data;
        // not use AllReduce(need to wait, performance not good)
        // int global_change = 0; // it's slower
        // MPI_Allreduce(&ischange, &global_change, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        // if (global_change == 0)
        //     break;
        // printf("this is phase: %d\n",phase);
#ifdef TIMECALC
        nvtxRangePop();
#endif
    }
}

int main(int argc, char **argv)
{
    /* init MPI */
    MPI_Init(&argc, &argv);
#ifdef TIMECALC
    nvtxRangePush("Total Run time");
#endif
    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

#ifdef TIMECALC
    nvtxRangePush("Compute- bft IO read");
#endif

    /*MPI- IO*/
    MPI_File inputFile, outputFile; // file handler (pointer)
    int num_tests = atoi(argv[1]);
    /*handle arbitrary number for load balancing*/
    if (rank >= num_tests) // # of proc > # of tests
    {
        MPI_Finalize(); // no works to do
        return 0;       //** exit the whole program !! otherwise error
    }
    if (num_tests % size && num_tests >= size) //**must num_tests> size(solve bug)
    {
        edgecheck = true; // not fully mod
        N = num_tests / size;
        N2 = num_tests - N * (size - 1);
        if (N2 > N)
        {
            // + (size - 1) for ceiling to ensure no remaining
            int extra = (N2 - N + size - 1) / size;
            if (extra >= 1)
            {
                N += extra;
                N2 -= extra * (size - 1);
            }
        }
    }
    else if (size > num_tests) // # of proc > # of test
    {
        N = 1;
        size = num_tests;
    }
    else
        N = num_tests / size; // normal if divisible
    // printf("size: %d, N: %d, N2: %d\n", size, N, N2);
    if (N < 2 || N2 < 2)
        earlycheck = false;
    float *data;
    int len = (edgecheck && (rank == size - 1)) ? N2 : N;
    data = new float[len];
#ifdef TIMECALC
    nvtxRangePop();
#endif
    /* read data from inputfile */
    if (rank <= num_tests) //**key solve bug
    {
#ifdef TIMECALC
        nvtxRangePush("I/O- Read");
#endif
        MPI_File_open(MPI_COMM_SELF, argv[2], MPI_MODE_RDONLY, MPI_INFO_NULL, &inputFile);
        MPI_File_read_at(inputFile, sizeof(float) * rank * N, data, len, MPI_FLOAT, MPI_STATUS_IGNORE);
        MPI_File_close(&inputFile);
#ifdef TIMECALC
        nvtxRangePop();
#endif
    }

    // printf("process %d  input is done : ", rank);
    // print_check(data, rank, size);
    /* do the parallel odd/even sort */
    /*sort rank's bucket data at beginning */ //**adjust len
#ifdef TIMECALC
    nvtxRangePush("Compute- bft func sort");
#endif

    boost::sort::spreadsort::float_sort(data, data + len);
#ifdef TIMECALC
    nvtxRangePop();
#endif

    parallel_sort(data, rank, size);

    /* write data to outputfile */
    if (rank <= num_tests)
    {
#ifdef TIMECALC
        nvtxRangePush("I/O- Write");
#endif
        MPI_File_open(MPI_COMM_SELF, argv[3], MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &outputFile);
        MPI_File_write_at(outputFile, sizeof(float) * rank * N, data, len, MPI_FLOAT, MPI_STATUS_IGNORE);
        MPI_File_close(&outputFile);
#ifdef TIMECALC
        nvtxRangePop();
#endif
    }

    delete data;
#ifdef TIMECALC
    nvtxRangePop();
#endif
    MPI_Finalize();

    // double time_com_e = MPI_WTime();
    // double time_total = time_com_e - time_com_s;

    return 0;
}

void print_check(float *arr, int rank, int size)
{
    int len = 0;
    if (edgecheck && rank == size - 1)
        len = N2;
    else
        len = N;
    for (int i = 0; i < len; i++)
        printf("%.f ", arr[i]);
    printf("\n");
}