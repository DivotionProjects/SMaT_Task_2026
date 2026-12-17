#include "functions.h"
#include "profile.h"
#include <cuda_runtime.h>
#include <mpi.h>
#include <iostream>

void check_cuda(cudaError_t status)
{
    if(status != cudaSuccess)
    {
        std::cerr << "CUDA error: " << cudaGetErrorString(status) << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

struct ColumnError
{
    double error;
    int index;
};

__global__ void get_next_state(
    GridParams params, 
    const double* current, 
    double* next,
    double* space, 
    ColumnError* errors, 
    unsigned n, 
    double time_factor
)
{
    int width = params.N + 1;
    int plane = width * width;
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    if(column >= plane) return;

    int j = column / width, k = column % width;
    int j_prev = j == 0 ? params.N - 1 : j - 1;
    int j_next = j == params.N ? 1 : j + 1;
    ColumnError max_error = {0, 0};
    if(n > 0) max_error = errors[column];

    for(int i = params.i_start; i <= params.i_final; ++i)
    {
        int index = (i - params.i_start + 1) * plane + column;
        double value = 0;
        if(n == 0)
        {
            double x = i == params.N ? params.Lx : i * params.hx;
            double y = j == params.N ? params.Ly : j * params.hy;
            double z = k == params.N ? params.Lz : k * params.hz;
            space[index] = get_space_factor(x, y, z, params);
            if(k > 0 && k < params.N)
            {
                value = -space[index];
                if(i == params.N || j == params.N)
                    value = -get_space_factor(i == params.N ? 0 : x, j == params.N ? 0 : y, z, params);
            }
        }
        else if(k > 0 && k < params.N)
        {
            int left = index - plane, right = index + plane;
            if(params.size == 1 && i == 0) left = index + (params.N - 1) * plane;
            if(params.size == 1 && i == params.N) right = index - (params.N - 1) * plane;

            double u = current[index];
            double delta_u = (current[left] - 2 * u + current[right]) / (params.hx * params.hx)
                           + (current[index + (j_prev - j) * width] - 2 * u + current[index + (j_next - j) * width]) / (params.hy * params.hy)
                           + (current[index - 1] - 2 * u + current[index + 1]) / (params.hz * params.hz);

            if(n == 1) value = u + params.ht * params.ht / 2 * delta_u;
            else value = 2 * u - next[index] + params.ht * params.ht * delta_u;
        }
        next[index] = value;

        double error = fabs(value - space[index] * time_factor);
        if(error > max_error.error)
        {
            max_error.error = error;
            max_error.index = i * plane + column;
        }
    }
    errors[column] = max_error;
}

void exchange_blocks(GridParams params, double* state, std::vector<double>& buffer)
{
    int ni = params.i_final - params.i_start + 1;
    int plane = buffer.size();
    int neighbour = 1 - params.rank;
    for(int periodic = 0; periodic <= 1; ++periodic)
    {
        int send = params.rank == 0 ? ni : 1;
        int recv = params.rank == 0 ? ni + 1 : 0;
        if(periodic)
        {
            send = params.rank == 0 ? 2 : ni - 1;
            recv = params.rank == 0 ? 0 : ni + 1;
        }

        Timer timer;
        check_cuda(cudaMemcpy(buffer.data(), state + send * plane, plane * sizeof(double), cudaMemcpyDeviceToHost));
        timer.add(TIME_DEVICE_TO_HOST);
        MPI_Sendrecv_replace(buffer.data(), plane, MPI_DOUBLE, neighbour, periodic, neighbour, periodic, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        timer.add(TIME_COMMUNICATION);
        check_cuda(cudaMemcpy(state + recv * plane, buffer.data(), plane * sizeof(double), cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
        timer.add(TIME_HOST_TO_DEVICE);
    }
}

RunResults run_cuda_task(GridParams params)
{
    Timer timer;
    int devices;
    check_cuda(cudaGetDeviceCount(&devices));
    if(params.size > 2 || devices == 0)
    {
        if(params.rank == 0) std::cerr << "Use 1 or 2 MPI processes with a GPU on each." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    check_cuda(cudaSetDevice(devices == 1 ? 0 : params.rank));

    int width = params.N + 1, plane = width * width;
    int ni = params.i_final - params.i_start + 1;
    size_t bytes = (ni + 2) * plane * sizeof(double);
    double *current, *next, *space;
    ColumnError* errors;
    check_cuda(cudaMalloc(&current, bytes));
    check_cuda(cudaMalloc(&next, bytes));
    check_cuda(cudaMalloc(&space, bytes));
    check_cuda(cudaMalloc(&errors, plane * sizeof(ColumnError)));
    std::vector<ColumnError> columns(plane);
    std::vector<double> buffer(params.size == 2 ? plane : 0);
    timer.add(TIME_INIT);

    MPI_Barrier(MPI_COMM_WORLD);
    timer.add(TIME_COMMUNICATION);
    double start = MPI_Wtime();
    for(unsigned n = 0; n <= params.K; ++n)
    {
        double t = n == params.K ? params.T : n * params.ht;
        timer.reset();
        get_next_state<<<(plane + 255) / 256, 256>>>(params, current, next, space, errors, n, get_time_factor(t, params));
        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());
        timer.add(n == 0 ? TIME_INITIAL_U0 : n == 1 ? TIME_INITIAL_U1 : TIME_NEXT_STATE);

        if(params.size == 2 && n < params.K) exchange_blocks(params, next, buffer);
        std::swap(current, next);
    }

    timer.reset();
    check_cuda(cudaMemcpy(columns.data(), errors, plane * sizeof(ColumnError), cudaMemcpyDeviceToHost));
    timer.add(TIME_DEVICE_TO_HOST);
    ColumnError local = {0, 0}, global;
    for(const ColumnError& column : columns)
    {
        if(column.error > local.error || (column.error == local.error && column.index < local.index))
            local = column;
    }
    timer.add(TIME_MAX_ERROR);
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    double duration = MPI_Wtime() - start;
    MPI_Allreduce(MPI_IN_PLACE, &duration, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    timer.add(TIME_COMMUNICATION);

    check_cuda(cudaFree(errors));
    check_cuda(cudaFree(space));
    check_cuda(cudaFree(next));
    check_cuda(cudaFree(current));
    timer.add(TIME_FINISH);
    return {duration, {global.error, {global.index / plane, global.index / width % width, global.index % width}}};
}
