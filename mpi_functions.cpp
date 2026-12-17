#include "functions.h"
#include "profile.h"
#include <math.h>
#include <mpi.h>

Grid make_grid(GridParams params)
{
    Grid grid;
    double xi, yj, zk, tn;

    grid.wh.resize(params.i_final - params.i_start + 1);
    grid.wt.resize(params.K + 1);

    Timer timer;
    for(int i = params.i_start; i <= params.i_final; ++i)
    {
        std::vector<std::vector<std::vector<double>>> whi;

        xi = i != params.N ? i * params.hx : params.Lx;
        for(int j = params.j_start; j <= params.j_final; ++j)
        {
            std::vector<std::vector<double>> whij;

            yj = j != params.N ? j * params.hy : params.Ly;
            for(int k = params.k_start; k <= params.k_final; ++k)
            {
                zk = k != params.N ? k * params.hz : params.Lz;

                whij.emplace_back(std::vector<double>{xi, yj, zk});
            }
            whi.emplace_back(whij);
        }
        grid.wh[i - params.i_start] = std::move(whi);
    }
    timer.add(TIME_GRID_SPACE);

    for(int n = 0; n <= params.K; ++n)
    {
        tn = n != params.K ? n * params.ht : params.T;
        grid.wt[n] = tn;
    }
    timer.add(TIME_GRID_TIME);

    return grid;
}

double get_delta_u(GridParams params, const State& state, int i, int j, int k)
{
    return (state.get_value(i - 1, j, k) - 2 * state.get_value(i, j, k) + state.get_value(i + 1, j, k)) / (params.hx * params.hx)
         + (state.get_value(i, j - 1, k) - 2 * state.get_value(i, j, k) + state.get_value(i, j + 1, k)) / (params.hy * params.hy)
         + (state.get_value(i, j, k - 1) - 2 * state.get_value(i, j, k) + state.get_value(i, j, k + 1)) / (params.hz * params.hz);
}

void exchange_blocks(State& state)
{
    const GridParams& params = state.params;
    int step[3] = {params.parts[1] * params.parts[2], params.parts[2], 1};

    int left, right;
    std::vector<double> send_left, send_right;

    for(int axis = 0; axis < 3; ++axis)
    {
        for(int periodic = 0; periodic <= (axis < 2 ? 1 : 0); ++periodic)
        {
            if (periodic == 0) {
                left = params.coord[axis] > 0 ? params.rank - step[axis] : MPI_PROC_NULL;
                right = params.coord[axis] + 1 < params.parts[axis] ? params.rank + step[axis] : MPI_PROC_NULL;
            } else {
                left = params.coord[axis] == 0 ? params.rank + (params.parts[axis] - 1) * step[axis] : MPI_PROC_NULL;
                right = params.coord[axis] + 1 == params.parts[axis] ? params.rank - (params.parts[axis] - 1) * step[axis] : MPI_PROC_NULL;
            }

            if(left == MPI_PROC_NULL && right == MPI_PROC_NULL) continue;

            Timer timer;
            send_left.clear();
            send_right.clear();

            if (axis == 0) {
                for(int j = state.j_start; j <= state.j_final; ++j)
                for(int k = state.k_start; k <= state.k_final; ++k)
                {
                    send_left.emplace_back(state.get_value(state.i_start + periodic, j, k));
                    send_right.emplace_back(state.get_value(state.i_final - periodic, j, k));
                }
            } else if (axis == 1) {
                for(int i = state.i_start; i <= state.i_final; ++i)
                for(int k = state.k_start; k <= state.k_final; ++k)
                {
                    send_left.emplace_back(state.get_value(i, state.j_start + periodic, k));
                    send_right.emplace_back(state.get_value(i, state.j_final - periodic, k));
                }
            } else {
                for(int i = state.i_start; i <= state.i_final; ++i)
                for(int j = state.j_start; j <= state.j_final; ++j)
                {
                    send_left.emplace_back(state.get_value(i, j, state.k_start));
                    send_right.emplace_back(state.get_value(i, j, state.k_final));
                }
            }

            int count = send_left.size();
            state.left[axis].resize(count, 0);
            state.right[axis].resize(count, 0);
            timer.add(TIME_BOUNDARIES);

            MPI_Sendrecv(
                send_left.data(), count, MPI_DOUBLE, left, 2 * axis,
                state.right[axis].data(), count, MPI_DOUBLE, right, 2 * axis,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );
            MPI_Sendrecv(
                send_right.data(), count, MPI_DOUBLE, right, 2 * axis + 1,
                state.left[axis].data(), count, MPI_DOUBLE, left, 2 * axis + 1,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );
            timer.add(TIME_COMMUNICATION);
        }
    }
}

std::pair<State, State> get_initial_states(GridParams params, const Grid& grid)
{
    State u0(params), u1(params);
    double x, y, z;
    Timer timer;

    for(int i = params.i_start; i <= params.i_final; ++i)
    for(int j = params.j_start; j <= params.j_final; ++j)
    for(int k = std::max(1, params.k_start); k <= std::min(params.k_final, params.N - 1); ++k)
    {
        const std::vector<double>& xyz = grid.wh[i - params.i_start][j - params.j_start][k - params.k_start];
        x = i == params.N ? 0 : xyz[0], y = j == params.N ? 0 : xyz[1], z = xyz[2];
        u0.u[i - params.i_start][j - params.j_start][k - params.k_start] = u_analytical(x, y, z, 0, params);
    }

    timer.add(TIME_INITIAL_U0);
    exchange_blocks(u0);
    timer.reset();

    for(int i = params.i_start; i <= params.i_final; ++i)
    for(int j = params.j_start; j <= params.j_final; ++j)
    for(int k = std::max(1, params.k_start); k <= std::min(params.k_final, params.N - 1); ++k)
    {
        u1.u[i - params.i_start][j - params.j_start][k - params.k_start] = u0.get_value(i, j, k) + params.ht * params.ht / 2 * get_delta_u(params, u0, i, j, k);
    }

    timer.add(TIME_INITIAL_U1);
    exchange_blocks(u1);

    return {u0, u1};
}

ErrorInfo reduce_max_error(GridParams params, ErrorInfo max_error)
{
    int width = params.N + 1;
    struct
    {
        double error;
        int index;
    } local, global;

    local.error = max_error.error;
    local.index = (max_error.coords[0] * width + max_error.coords[1]) * width + max_error.coords[2];
    Timer timer;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    timer.add(TIME_COMMUNICATION);

    return {global.error, {global.index / (width * width), (global.index / width) % width, global.index % width}};
}

ErrorInfo get_max_error(GridParams params, const Grid& grid, const State& state, unsigned n)
{
    Timer timer;
    ErrorInfo max_error, error;
    double x, y, z;

    for(int i = params.i_start; i <= params.i_final; ++i)
    for(int j = params.j_start; j <= params.j_final; ++j)
    for(int k = params.k_start; k <= params.k_final; ++k)
    {
        const std::vector<double>& xyz = grid.wh[i - params.i_start][j - params.j_start][k - params.k_start];
        x = xyz[0], y = xyz[1], z = xyz[2];
        error = {fabs(state.get_value(i, j, k) - u_analytical(x, y, z, grid.wt[n], params)), {i, j, k}};
        if(error > max_error) max_error = error;
    }

    timer.add(TIME_MAX_ERROR);
    return reduce_max_error(params, max_error);
}

State get_next_state(GridParams params, const Grid& grid, const std::pair<State, State>& prev_states, unsigned n, ErrorInfo& max_error)
{
    const State& u0 = prev_states.first;
    const State& u1 = prev_states.second;
    State u2(params);
    ErrorInfo error;
    double delta_u, x, y, z;
    max_error = ErrorInfo();
    Timer timer;

    for(int i = params.i_start; i <= params.i_final; ++i)
    for(int j = params.j_start; j <= params.j_final; ++j)
    for(int k = params.k_start; k <= params.k_final; ++k)
    {
        if(k > 0 && k < params.N)
        {
            delta_u = get_delta_u(params, u1, i, j, k);
            u2.u[i - params.i_start][j - params.j_start][k - params.k_start] = 2 * u1.get_value(i, j, k) - u0.get_value(i, j, k) + params.ht * params.ht * delta_u;
        }

        const std::vector<double>& xyz = grid.wh[i - params.i_start][j - params.j_start][k - params.k_start];
        x = xyz[0], y = xyz[1], z = xyz[2];
        error = {fabs(u2.get_value(i, j, k) - u_analytical(x, y, z, grid.wt[n], params)), {i, j, k}};
        if(error > max_error) max_error = error;
    }

    timer.add(TIME_NEXT_STATE);
    exchange_blocks(u2);
    max_error = reduce_max_error(params, max_error);

    return u2;
}
