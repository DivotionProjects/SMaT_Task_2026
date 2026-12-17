# Задание 2. Вариант 7

Численное решение трёхмерного волнового уравнения. По $x$ и $y$ заданы периодические граничные условия, по $z$ — нулевые условия первого рода.

В примерах `N` — число разбиений по каждой оси, `K` — число шагов по времени, `T` — конечное время. Длины сторон `--Lx`, `--Ly`, `--Lz` по умолчанию равны 1.

## [Serial](https://github.com/DivotionProjects/SMaT_Task_2026/tree/serial)

**Compilation**

```bash
make main_serial
```

**Run**

```bash
./main_serial --N 128 --K 20 --T 0.01
```

## [OpenMP](https://github.com/DivotionProjects/SMaT_Task_2026/tree/openmp)

**Compilation**

```bash
make main_omp
```

**Run**

```bash
OMP_NUM_THREADS=4 ./main_omp --N 128 --K 20 --T 0.01
```

## [MPI](https://github.com/DivotionProjects/SMaT_Task_2026/tree/mpi)

**Compilation**

```bash
make main_mpi
```

**Run**

```bash
mpirun -np 4 ./main_mpi --N 128 --K 20 --T 0.01
```

## [MPI + OpenMP](https://github.com/DivotionProjects/SMaT_Task_2026/tree/mpi-openmp)

**Compilation**

```bash
make main_mpi_openmp
```

**Run**

```bash
OMP_NUM_THREADS=4 mpirun --bind-to none -np 4 ./main_mpi_openmp --N 128 --K 20 --T 0.01
```

## [MPI + CUDA](https://github.com/DivotionProjects/SMaT_Task_2026/tree/mpi-cuda)

**Compilation**

```bash
make main_cuda ARCH=sm_60 HOST_COMP=mpicc
```

**Run** (один или два GPU, по одному процессу MPI на каждый GPU)

```bash
mpiexec -np 1 ./main_cuda --N 128 --K 20 --T 0.01
mpiexec -np 2 ./main_cuda --N 128 --K 20 --T 0.01
```
