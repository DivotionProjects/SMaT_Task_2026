#pragma once

#include "types.h"
#include <math.h>
#include <utility>

GridParams parse_args(int argc, char **argv, int rank = 0, int size = 1);
double u_analytical(double x, double y, double z, double t, GridParams params);
double get_time_factor(double t, const GridParams& params);
RunResults run_task(GridParams params, const Grid& grid);
RunResults benchmark_task(GridParams params, const Grid& grid, int n_runs, int drop);
RunResults run_cuda_task(GridParams params);

#ifdef __CUDACC__
__host__ __device__
#endif
inline double get_space_factor(double x, double y, double z, const GridParams& params)
{
    return sin(2 * M_PI * x / params.Lx + 3 * M_PI)
         * sin(2 * M_PI * y / params.Ly + 2 * M_PI)
         * sin(M_PI * z / params.Lz);
}

Grid make_grid(GridParams params);
std::pair<State, State> get_initial_states(GridParams params, const Grid& grid);
ErrorInfo get_max_error(GridParams params, const Grid& grid, const State& state, unsigned n);
State get_next_state(GridParams params, const Grid& grid, const std::pair<State, State>& prev_states, unsigned n, ErrorInfo& max_error);
