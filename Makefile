FLAGS = -O2 -std=c++11 -DPROFILE
COMMON = main.cpp common_functions.cpp
HEADERS = functions.h types.h profile.h

main_serial: $(COMMON) serial_functions.cpp $(HEADERS) Makefile
	g++ $(FLAGS) $(COMMON) serial_functions.cpp -o $@
