#ifndef PIC_RUN_HELPER
#define PIC_RUN_HELPER

#include "run_struct.h"


template <typename T1> void init_buffer(Buffer<T1> & buf, const std::vector<T1> & vec);
template <typename T1> void free_buffer(Buffer<T1> & buf);

template <typename T1> void init_const_dev_with_vec(CUdeviceptr &d_edge, const std::vector<T1>& edge);

void create_Event(streamEventStruct * a, const unsigned int step);
void destroy_Event(streamEventStruct * a, const unsigned int step);
void create_Event(streamEventStruct &a);
void destroy_Event(streamEventStruct &a);



#endif
