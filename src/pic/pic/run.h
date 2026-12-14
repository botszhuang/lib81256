#ifndef PIC_RUN_H
#define PIC_RUN_H

#include <filesystem>
#include <string>
#include "api/api.h"
#include "pic/class.h"
#include "pic/class/func.h"
#include "codegen/accelerate/init.h"
#include "codegen/leapfrog/init.h"
#include "codegen/boundary/init.h"
#include "codegen/weight/codegen.h"
#include "codegen/fem/fem.h"
#include "hash_table/spatial_virtual_grid.h"
#include "hash_table/csr_class_gpu.h"

#include "pic_args.h"
#include "helper/helper.h"
#include "helper/stream.h"
#include "pic/variables/variable.h"
#include "weight/init.h"
#include "weight/launch.h"
#include "weight/free.h"
#include "periodic_sum/periodic_sum.h"
#include "fem/helper/fem.h"
#include "boundary/init.h"
#include "boundary/launch.h"
#include "boundary/free.h"
#include "leapfrog/helper_leapfrog.h"
#include "acc/helper_accelerate.h"
#include "subtract_Q0/init.h"
#include "queue.h"
#include "pic/pipeline/init.h"

namespace pic {

template <typename T1>
std::string codegen(
    doggo_pipi<T1> &g0,
    spatial_virtual_grid::vGridConfig<T1> &config,
    bool is_probe = false
);

template <typename T1>
void run(doggo_pipi<T1> &g0, spatial_virtual_grid::vGridConfig<T1> &config, std::string ptxCode);

namespace acc {
    template <typename T1>
    void codegen_const_q_mass(
        llvm::Module &m,
        doggo_pipi<T1> &g0,
        const spatial_virtual_grid::vGridConfig<T1> &config
    );
} // namespace acc

namespace leapfrog {
    template <typename T1, typename configClass>
    void codegen(llvm::Module &m, const configClass &g0, unsigned int unroll_N);
} // namespace leapfrog

namespace subtract_Q0 {
    template <typename T1, typename configClass>
    void codegen(llvm::Module &m, const configClass &g0, unsigned int unroll_N);
} // namespace subtract_Q0

} // namespace pic

#endif // PIC_RUN_H
