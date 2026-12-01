#include "run_helper.h"
#include <utility>

void create_Event(streamEventStruct &event) {
    event.destroy_noexcept();
    api::eventCreate(event.calc);
    api::eventCreate(event.copy);
    api::eventCreate(event.print);
}

void destroy_Event(streamEventStruct &event) {
    CUevent c1 = std::exchange(event.calc,  nullptr);
    CUevent c2 = std::exchange(event.copy,  nullptr);
    CUevent c3 = std::exchange(event.print, nullptr);
    if (c1) api::eventDestroy(c1);
    if (c2) api::eventDestroy(c2);
    if (c3) api::eventDestroy(c3);
}

void create_Event(streamEventStruct * a, const unsigned int step) {
    for (unsigned int i = 0; i < step; ++i) {
        create_Event(a[i]);
    }
}

void destroy_Event(streamEventStruct * a, const unsigned int step) {
    for (unsigned int i = 0; i < step; ++i) {
        destroy_Event(a[i]);
    }
}
