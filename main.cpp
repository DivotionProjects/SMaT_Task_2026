#include "functions.h"
#include "profile.h"
#ifdef USE_MPI
#include <mpi.h>
#endif
#include <iostream>
#include <utility>

double timings[STAGE_COUNT] = {};

int main(int argc, char **argv)
{
#ifdef PROFILE
    auto start = std::chrono::steady_clock::now();
#endif
    Timer timer;
    int rank = 0, size = 1;

#ifdef USE_MPI
#ifdef _OPENMP
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if(provided < MPI_THREAD_FUNNELED)
    {
        std::cerr << "Error. MPI_THREAD_FUNNELED is required." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#else
    MPI_Init(&argc, &argv);
#endif

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif

    GridParams params = parse_args(argc, argv, rank, size);

    if (rank == 0 && params.ht * params.ht * (1 / (params.hx * params.hx) + 1 / (params.hy * params.hy) + 1 / (params.hz * params.hz)) > 1) 
    {
        std::cerr << "Warning. Unstable time step. Decrease --T or increase --K." << std::endl;
    }

    timer.add(TIME_INIT);
#ifdef USE_CUDA
    RunResults results = run_cuda_task(params);
#else
    RunResults results;
    {
        Grid grid = make_grid(params);
        results = run_task(params, grid);
        timer.reset();
    }
    timer.add(TIME_FINISH);
#endif

#ifdef USE_MPI
#ifdef PROFILE
    MPI_Allreduce(MPI_IN_PLACE, timings, STAGE_COUNT, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    timer.reset();
    MPI_Finalize();
    timer.add(TIME_FINISH);
#endif

    if (rank == 0) 
    {
        std::cout << "Max error: " << results.error.error << std::endl;
        std::cout << "Execution time: " << results.execution_time << "s" << std::endl;
#ifdef PROFILE
        double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "Total time: " << total << "s" << std::endl;
        for(int i = 0; i < STAGE_COUNT; ++i)
        {
            std::cout << stage_name(i) << ": " << timings[i] << "s" << std::endl;
        }
#endif
    }

    return 0;
}
