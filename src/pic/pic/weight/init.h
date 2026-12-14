#ifndef PIC_WEIGHT_INIT_H
#define PIC_WEIGHT_INIT_H

#include "helper/helper.h"
#include "codegen/weight/codegen.h"

namespace pic::weight::init {

    template <typename T1>
    inline void func(pic::args<T1> &a) {
        a.weight->f = ::codegen::weight::func(a.m, true);
    }

    template <typename T1>
    inline void memory(pic::args<T1> &a) {
        api::eventCreate(a.weight->done);
    }

    template <typename T1>
    inline void args(pic::args<T1> &a) {
        weight_struct &w       = *a.weight;
        unsigned int num_steps = a.step;
        w.args.resize(num_steps);

        auto &X               = a.p->X;
        CUdeviceptr &d_charge = a.p->d_charge;
        auto &cell_hash       = *a.d_triangle_cell_hash;
        CUdeviceptr &d_cells  = *a.d_triangle_nodes_id;
        CUdeviceptr &d_nodes  = *a.d_nodes;
        CUdeviceptr &d_rho    = a.rho->d;

        for (unsigned int s = 0; s < num_steps; ++s) {
            w.args[s].set(
                X[s].d,
                d_charge,
                cell_hash.index,
                cell_hash.table,
                d_cells,
                d_nodes,
                d_rho
            );
        }
    }

    template <typename T1>
    inline void setup(pic::args<T1> &a) {
        a.weight.emplace();
        memory(a);
        func(a);
    }

} // namespace pic::weight::init

#endif // PIC_WEIGHT_INIT_H
