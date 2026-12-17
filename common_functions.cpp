#include "functions.h"
#include "profile.h"
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <math.h>
#include <algorithm>
#include <chrono>
#ifdef USE_MPI
#include <mpi.h>
#endif

GridParams parse_args(int argc, char **argv, int rank, int size)
{
    int N = 100, K = 20;
    double Lx = 1, Ly = 1, Lz = 1, T = 20;

    for (int i = 1; i < argc; i += 2)
    {
        if(strcmp(argv[i], "--Lx") == 0) Lx = atof(argv[i + 1]);
        else if(strcmp(argv[i], "--Ly") == 0) Ly = atof(argv[i + 1]);
        else if(strcmp(argv[i], "--Lz") == 0) Lz = atof(argv[i + 1]);
        else if(strcmp(argv[i], "--T") == 0) T = atof(argv[i + 1]);
        else if(strcmp(argv[i], "--N") == 0) N = atoi(argv[i + 1]);
        else if(strcmp(argv[i], "--K") == 0) K = atoi(argv[i + 1]);
        else std::cerr << "Warning. Unrecognized argument: " << argv[i] << std::endl;
    }

    if(N < 1 || K < 1 || Lx <= 0 || Ly <= 0 || Lz <= 0 || T <= 0)
    {
        std::cerr << "Error. Grid parameters must be positive." << std::endl;
        exit(1);
    }

    return GridParams(N, K, Lx, Ly, Lz, T, rank, size);
}

double get_time_factor(double t, const GridParams& params)
{
    double at = M_PI * sqrt(4 / (params.Lx * params.Lx) + 4 / (params.Ly * params.Ly) + 1 / (params.Lz * params.Lz));
    return cos(at * t + M_PI);
}

double u_analytical(double x, double y, double z, double t, GridParams params)
{
    return get_space_factor(x, y, z, params) * get_time_factor(t, params);
}

#ifndef USE_CUDA
RunResults run_task(GridParams params, const Grid& grid)
{
#ifdef USE_MPI
    Timer timer;
    MPI_Barrier(MPI_COMM_WORLD);
    timer.add(TIME_COMMUNICATION);
#endif
    auto start = std::chrono::steady_clock::now();

    std::pair<State, State> prev_states = get_initial_states(params, grid);

    ErrorInfo max_error = get_max_error(params, grid, prev_states.first, 0);
    ErrorInfo error = get_max_error(params, grid, prev_states.second, 1);
    if(error > max_error) max_error = error;

    for(int n = 2; n <= params.K; ++n)
    {
        State next_state = get_next_state(params, grid, prev_states, n, error);
        if(error > max_error) max_error = error;
        prev_states.first = std::move(prev_states.second);
        prev_states.second = std::move(next_state);
    }

    auto end = std::chrono::steady_clock::now();
    double duration = std::chrono::duration<double>(end - start).count();
#ifdef USE_MPI
    timer.reset();
    MPI_Allreduce(MPI_IN_PLACE, &duration, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    timer.add(TIME_COMMUNICATION);
#endif

    return {duration, max_error};
}

RunResults benchmark_task(GridParams params, const Grid& grid, int n_runs=100, int drop=10)
{
    std::vector<double> time_results(n_runs);
    ErrorInfo max_error;
    RunResults run_info;

    for(int i = 0; i < n_runs; ++i)
    {
        run_info = run_task(params, grid);
        if(run_info.error > max_error) max_error = run_info.error;
        time_results[i] = run_info.execution_time;
    }

    std::sort(time_results.begin(), time_results.end());
    double mean_duration = 0.0;
    for(int i = drop; i < n_runs - drop; ++i)
    {
        mean_duration += time_results[i];
    }
    mean_duration /= n_runs - drop * 2;

    return {mean_duration, max_error};
}
#endif
