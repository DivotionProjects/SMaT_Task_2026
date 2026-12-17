#pragma once

#include <vector>
#include <algorithm>

struct GridParams
{
    int N;
    unsigned K;
    double Lx, Ly, Lz, T;
    double hx, hy, hz, ht;
    int i_start, i_final;
    int j_start, j_final;
    int k_start, k_final;
    int rank, size;
    int parts[3], coord[3];

    GridParams(
        int N = 100,
        unsigned K = 20,
        double Lx = 1,
        double Ly = 1,
        double Lz = 1,
        double T = 20,
        int rank = 0,
        int size = 1
    ): N(N), K(K), Lx(Lx), Ly(Ly), Lz(Lz), T(T), rank(rank), size(size)
    {
        hx = Lx / N, hy = Ly / N, hz = Lz / N, ht = T / K;
        
        parts[0] = parts[1] = parts[2] = 1;

        int remaining = size;
        for(int factor = 2; factor <= remaining; ++factor)
        {
            while(remaining % factor == 0)
            {
                int axis = 0;
                for(int d = 1; d < 3; ++d)
                {
                    if(parts[d] < parts[axis]) axis = d;
                }
                parts[axis] *= factor;
                remaining /= factor;
            }
        }

        coord[0] = rank / (parts[1] * parts[2]);
        coord[1] = (rank / parts[2]) % parts[1];
        coord[2] = rank % parts[2];

        int start[3], final[3];

        for (int axis = 0; axis < 3; ++axis) 
        {
            const int base = (N + 1) / parts[axis];
            const int remainder = (N + 1) % parts[axis];

            start[axis] = coord[axis] * base + std::min(coord[axis], remainder);
            final[axis] = start[axis] + base + (coord[axis] < remainder ? 1 : 0) - 1;
        }
       
        i_start = start[0], i_final = final[0];
        j_start = start[1], j_final = final[1];
        k_start = start[2], k_final = final[2];
    }
};

struct Grid
{
    std::vector<std::vector<std::vector<std::vector<double>>>> wh;
    std::vector<double> wt;
};

struct State
{
    int N;
    GridParams params;
    std::vector<std::vector<std::vector<double>>> u;
    
    std::vector<double> left[3], right[3];
    int i_start, i_final;
    int j_start, j_final;
    int k_start, k_final;

    State(GridParams params): N(params.N), params(params)
    {
        i_start = params.i_start, i_final = params.i_final;
        j_start = params.j_start, j_final = params.j_final;
        k_start = params.k_start, k_final = params.k_final;

        u.clear();
        for(int i = i_start; i <= i_final; ++i)
        {
            std::vector<std::vector<double>> ui;
            for(int j = j_start; j <= j_final; ++j)
            {
                std::vector<double> uij;
                for(int k = k_start; k <= k_final; ++k)
                {
                    uij.emplace_back(0);
                }
                ui.emplace_back(uij);
            }
            u.emplace_back(ui);
        }
    }

    double get_value(int i, int j, int k) const
    {
        i -= i_start, j -= j_start, k -= k_start;
        int ni = i_final - i_start + 1;
        int nj = j_final - j_start + 1;
        int nk = k_final - k_start + 1;

        if(i < 0) return left[0][j * nk + k];
        if(i >= ni) return right[0][j * nk + k];
        if(j < 0) return left[1][i * nk + k];
        if(j >= nj) return right[1][i * nk + k];
        if(k < 0) return left[2][i * nj + j];
        if(k >= nk) return right[2][i * nj + j];
        return u[i][j][k];
    }
};

struct ErrorInfo
{
    double error;
    std::vector<int> coords;

    ErrorInfo(): error(0.0), coords(std::vector<int>(3)) {}
    ErrorInfo(double error, std::vector<int> coords): error(error), coords(coords) {}

    bool operator > (const ErrorInfo& other) { return this->error > other.error; }
    bool operator < (const ErrorInfo& other) { return this->error < other.error; }
};

struct RunResults
{
    double execution_time;
    ErrorInfo error;

    RunResults(){}
    RunResults(double execution_time, ErrorInfo error): execution_time(execution_time), error(error) {}
};
