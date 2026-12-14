#ifndef PIC_VARIABLES_CELL_E_H
#define PIC_VARIABLES_CELL_E_H

#include "helper/helper.h"

namespace pic::variable::init {

    template <typename T1>
    inline void cell_E_vec(args<T1> &a) {
        const auto &c0       = a.c0;
        size_t cell_N        = c0.triangle_nodes.size() / 3;
        unsigned int steps   = a.step;
        CUstream stream_calc = *a.stream_Calc;

        a.cell_E.emplace();
        a.d_cell_E.emplace(steps, 0);

        auto &cell_E_vec = *a.cell_E;
        auto &d_cell_E   = *a.d_cell_E;

        init_buffer_vec<T1>(cell_E_vec, cell_N * c0.dimension, steps, c0.PRINT_cell_E);

        for (unsigned int s = 0; s < steps; ++s) {
            api::memsetZero(cell_E_vec[s].d, cell_E_vec[s].bytes, stream_calc);
            d_cell_E[s] = cell_E_vec[s].d;
            record_buffer_events(cell_E_vec[s], a);
        }
    }

} // namespace pic::variable::init

namespace pic::variable::free {

    template <typename T1>
    inline void cell_E_vec(args<T1> &a) {
        for (auto &v : *a.cell_E) { free_buffer(v); }
        a.cell_E->clear();
        a.cell_E.reset();

        a.d_cell_E->clear();
        a.d_cell_E.reset();
    }

} // namespace pic::variable::free

#endif // PIC_VARIABLES_CELL_E_H
