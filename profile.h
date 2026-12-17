#pragma once

#include <chrono>

enum ProfileStage
{
    TIME_INIT, TIME_GRID_SPACE, TIME_GRID_TIME, TIME_INITIAL_U0, TIME_INITIAL_U1,
    TIME_BOUNDARIES, TIME_MAX_ERROR, TIME_NEXT_STATE, TIME_COMMUNICATION,
    TIME_HOST_TO_DEVICE, TIME_DEVICE_TO_HOST, TIME_FINISH, STAGE_COUNT
};

extern double timings[STAGE_COUNT];

inline const char* stage_name(int stage)
{
    static const char* names[STAGE_COUNT] = {
        "Initialization", "Spatial grid", "Time grid", "Initial u0", "Initial u1",
        "Boundaries", "Separate error calculation", "Next states and error", "MPI communication",
        "Host to device", "Device to host", "Finalization"
    };
    return names[stage];
}

struct Timer
{
#ifdef PROFILE
    std::chrono::steady_clock::time_point start;

    Timer() { reset(); }

    void reset() { start = std::chrono::steady_clock::now(); }

    void add(ProfileStage stage)
    {
        auto end = std::chrono::steady_clock::now();
        timings[stage] += std::chrono::duration<double>(end - start).count();
        start = end;
    }
#else
    void reset() {}
    void add(ProfileStage) {}
#endif
};
