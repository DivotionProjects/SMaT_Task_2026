export OMPI_CC = gcc
export OMPI_CXX = g++

FLAGS = -O2 -std=c++11 -DPROFILE
COMMON = main.cpp common_functions.cpp
HEADERS = functions.h types.h profile.h

main_mpi: $(COMMON) mpi_functions.cpp $(HEADERS) Makefile
	mpicxx $(FLAGS) -DUSE_MPI $(COMMON) mpi_functions.cpp -o $@
