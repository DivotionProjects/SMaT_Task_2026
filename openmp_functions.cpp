#include "functions.h"
#include "profile.h"
#include <math.h>

Grid make_grid(GridParams params)
{
    Grid grid;
    double xi, yj, zk, tn;

    grid.wh.resize(params.N + 1);
    grid.wt.resize(params.K + 1);

    Timer timer;
    #pragma omp parallel for private(xi, yj, zk) schedule(static)
    for(int i = 0; i <= params.N; ++i)
    {
        std::vector<std::vector<std::vector<double>>> whi;

        xi = i != params.N ? i * params.hx : params.Lx;
        for(int j = 0; j <= params.N; ++j)
        {
            std::vector<std::vector<double>> whij;

            yj = j != params.N ? j * params.hy : params.Ly;
            for(int k = 0; k <= params.N; ++k)
            {
                zk = k != params.N ? k * params.hz : params.Lz;

                whij.emplace_back(std::vector<double>{xi, yj, zk});
            }
            whi.emplace_back(whij);
        }
        grid.wh[i] = std::move(whi);
    }
    timer.add(TIME_GRID_SPACE);

    #pragma omp parallel for private(tn) schedule(static)
    for(int n = 0; n <= params.K; ++n)
    {
        tn = n != params.K ? n * params.ht : params.T;
        grid.wt[n] = tn;
    }
    timer.add(TIME_GRID_TIME);

    return grid;
}

double get_delta_u(GridParams params, const State& state, unsigned i, unsigned j, unsigned k)
{
    unsigned i_prev = i == 0 ? params.N - 1 : i - 1;
    unsigned i_next = i == params.N - 1 ? 0 : i + 1;
    unsigned j_prev = j == 0 ? params.N - 1 : j - 1;
    unsigned j_next = j == params.N - 1 ? 0 : j + 1;

    return (state.u[i_prev][j][k] - 2 * state.u[i][j][k] + state.u[i_next][j][k]) / (params.hx * params.hx)
         + (state.u[i][j_prev][k] - 2 * state.u[i][j][k] + state.u[i][j_next][k]) / (params.hy * params.hy)
         + (state.u[i][j][k - 1] - 2 * state.u[i][j][k] + state.u[i][j][k + 1]) / (params.hz * params.hz);
}

void set_periodic_boundaries(State& state)
{
    Timer timer;
    #pragma omp parallel for collapse(2) schedule(static)
    for(int j = 0; j < state.N; ++j)
    for(int k = 0; k <= state.N; ++k)
    {
        state.u[state.N][j][k] = state.u[0][j][k];
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for(int i = 0; i <= state.N; ++i)
    for(int k = 0; k <= state.N; ++k)
    {
        state.u[i][state.N][k] = state.u[i][0][k];
    }
    timer.add(TIME_BOUNDARIES);
}

std::pair<State, State> get_initial_states(GridParams params, const Grid& grid)
{
    State u0(params.N), u1(params.N);
    double x, y, z;
    Timer timer;
    
    #pragma omp parallel for collapse(3) private(x, y, z) schedule(static)
    for(int i = 0; i < params.N; ++i)
    for(int j = 0; j < params.N; ++j)
    for(int k = 1; k < params.N; ++k)
    {
        x = grid.wh[i][j][k][0], y = grid.wh[i][j][k][1], z = grid.wh[i][j][k][2];
        u0.u[i][j][k] = u_analytical(x, y, z, 0, params);
    }

    timer.add(TIME_INITIAL_U0);
    set_periodic_boundaries(u0);
    timer.reset();

    #pragma omp parallel for collapse(3) schedule(static)
    for(int i = 0; i < params.N; ++i)
    for(int j = 0; j < params.N; ++j)
    for(int k = 1; k < params.N; ++k)
    {
        u1.u[i][j][k] = u0.u[i][j][k] + params.ht * params.ht / 2 * get_delta_u(params, u0, i, j, k);
    }

    timer.add(TIME_INITIAL_U1);
    set_periodic_boundaries(u1);

    return {u0, u1};
}

ErrorInfo get_max_error(GridParams params, const Grid& grid, const State& state, unsigned n)
{
    Timer timer;
    ErrorInfo max_error;

    #pragma omp parallel
    {
        ErrorInfo local_max_error, error;
        double x, y, z;

        #pragma omp for collapse(3) schedule(static)
        for(int i = 0; i <= params.N; ++i)
        for(int j = 0; j <= params.N; ++j)
        for(int k = 0; k <= params.N; ++k)
        {
            x = grid.wh[i][j][k][0], y = grid.wh[i][j][k][1], z = grid.wh[i][j][k][2];
            error = {fabs(state.u[i][j][k] - u_analytical(x, y, z, grid.wt[n], params)), {i, j, k}};
            if(error > local_max_error) local_max_error = error;
        }

        #pragma omp critical
        {
            if(local_max_error > max_error)
            {
                max_error = local_max_error;
            }
        }
    }

    timer.add(TIME_MAX_ERROR);
    return max_error;
}

State get_next_state(GridParams params, const Grid& grid, const std::pair<State, State>& prev_states, unsigned n, ErrorInfo& max_error)
{
    const State& u0 = prev_states.first;
    const State& u1 = prev_states.second;
    State u2(params.N);
    max_error = ErrorInfo();
    Timer timer;

    #pragma omp parallel
    {
        ErrorInfo local_max_error, error;
        double delta_u, x, y, z;

        #pragma omp for collapse(3) schedule(static)
        for(int i = 0; i <= params.N; ++i)
        for(int j = 0; j <= params.N; ++j)
        for(int k = 0; k <= params.N; ++k)
        {
            if(k > 0 && k < params.N)
            {
                unsigned ii = i == params.N ? 0 : i;
                unsigned jj = j == params.N ? 0 : j;
                delta_u = get_delta_u(params, u1, ii, jj, k);
                u2.u[i][j][k] = 2 * u1.u[ii][jj][k] - u0.u[ii][jj][k] + params.ht * params.ht * delta_u;
            }

            x = grid.wh[i][j][k][0], y = grid.wh[i][j][k][1], z = grid.wh[i][j][k][2];
            error = {fabs(u2.u[i][j][k] - u_analytical(x, y, z, grid.wt[n], params)), {i, j, k}};
            if(error > local_max_error) local_max_error = error;
        }

        #pragma omp critical
        {
            if(local_max_error > max_error)
            {
                max_error = local_max_error;
            }
        }
    }

    timer.add(TIME_NEXT_STATE);
    return u2;
}
