ARCH = sm_60
HOST_COMP = mpicc

export OMPI_CC = gcc
export OMPI_CXX = g++

FLAGS = -O2 -std=c++11 -DPROFILE
COMMON = main.cpp common_functions.cpp
HEADERS = functions.h types.h profile.h

main_cuda: $(COMMON) cuda_functions.cu $(HEADERS) Makefile
	nvcc -arch=$(ARCH) -ccbin $(HOST_COMP) $(FLAGS) -DUSE_MPI -DUSE_CUDA -DOMPI_SKIP_MPICXX \
		$(COMMON) cuda_functions.cu -o $@ -lstdc++ -lm
