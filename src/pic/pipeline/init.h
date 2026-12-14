#ifndef PIC_PIPELINE_INIT_H
#define PIC_PIPELINE_INIT_H

#include <filesystem>
#include <string>
#include "api/api.h"

#include "pic_args.h"


namespace pic {

template <typename T1>
void build_a_pipeline(args<T1> &a, unsigned int idx = 1);

template <typename T1>
void build_a_print_pipeline(args<T1> &a);

} // namespace pic

#endif // PIC_PIPELINE_INIT_H
