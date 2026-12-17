export OMPI_CC = gcc
export OMPI_CXX = g++

FLAGS = -O2 -std=c++11 -DPROFILE
COMMON = main.cpp common_functions.cpp
HEADERS = functions.h types.h profile.h

main_mpi_openmp: $(COMMON) mpi_openmp_functions.cpp $(HEADERS) Makefile
	mpicxx $(FLAGS) -DUSE_MPI -fopenmp $(COMMON) mpi_openmp_functions.cpp -o $@
