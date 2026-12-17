FLAGS = -O2 -std=c++11 -DPROFILE
COMMON = main.cpp common_functions.cpp
HEADERS = functions.h types.h profile.h

main_omp: $(COMMON) openmp_functions.cpp $(HEADERS) Makefile
	g++ $(FLAGS) -fopenmp $(COMMON) openmp_functions.cpp -o $@
