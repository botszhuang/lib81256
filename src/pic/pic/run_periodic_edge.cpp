#include "run_periodic_edge.h"
#include <algorithm>
#include <type_traits>

namespace periodic_edge {

template <typename T1, typename FieldGetter, typename ColorGetter>
arg<T1, FieldGetter, ColorGetter>::arg(
    CUmodule& m,
    const Pic<T1>& g0,
    std::size_t num_steps,
    FieldGetter& d_field_in,
    ColorGetter& d_color_in
)
    : count(static_cast<unsigned int>(std::min({
          g0.periodic_node_color.size(),
          g0.periodic_node_color_blocks.size(),
          g0.periodic_node_color_threads.size(),
          d_color_in.size()
      })))
    , f{}
    , args(num_steps)
    , threads(&g0.periodic_node_color_threads)
    , blocks(&g0.periodic_node_color_blocks) {
    if (count == 0) {
        return;
    }
    init_common(m, g0, num_steps, d_field_in, d_color_in);
}

template <typename T1, typename FieldGetter, typename ColorGetter>
void arg<T1, FieldGetter, ColorGetter>::apply(unsigned int i, CUstream stream_Calc) {
    if (count == 0) return;
    for (unsigned int c = count; c-- > 0;) {
        if (!f[c].enable()) continue;
        api::launch_kernel(f[c], (*blocks)[c], (*threads)[c], 0, stream_Calc, args[i][c].args);
    }
}

template <typename T1, typename FieldGetter, typename ColorGetter>
void arg<T1, FieldGetter, ColorGetter>::free() {
    if (count == 0) { return; }
    f.clear();
    args.clear();
    count = 0;
}

template <typename T1, typename FieldGetter, typename ColorGetter>
template <typename TField>
CUdeviceptr& arg<T1, FieldGetter, ColorGetter>::select_field(TField& field, std::size_t s) {
    if constexpr (std::is_same_v<std::decay_t<TField>, CUdeviceptr>) {
        (void)s;
        return field;
    } else {
        return field[s];
    }
}

template <typename T1, typename FieldGetter, typename ColorGetter>
template <typename TField, typename TColor>
void arg<T1, FieldGetter, ColorGetter>::init_common(
    CUmodule& m,
    const Pic<T1>& g0,
    std::size_t num_steps,
    TField& field_buf,
    TColor& color_buf
) {
    if (count == 0) { return; }

    f.clear();
    f.reserve(count);
    args.assign(num_steps, std::vector<codegen::weight::periodic::arg>(count));

    const bool has_periodic = !g0.periodic_edge_node_list.empty();

    for (unsigned int c = 0; c < count; ++c) {
        const auto& col       = g0.periodic_node_color[c];
        const auto group_size = col.element_size;
        const auto num_groups = (group_size > 0) ? (col.index_list.size() / group_size) : 0u;
        const bool en         = has_periodic && (num_groups > 0);

        f.emplace_back(c, m, en);
        for (std::size_t s = 0; s < num_steps; ++s) {
            args[s][c].set(select_field(field_buf, s), color_buf[c], f[c]);
        }
    }
}

template struct arg<float,  CUdeviceptr*, std::vector<CUdeviceptr>>;
template struct arg<double, CUdeviceptr*, std::vector<CUdeviceptr>>;
template struct arg<float,  CUdeviceptr,  std::vector<CUdeviceptr>>;
template struct arg<double, CUdeviceptr,  std::vector<CUdeviceptr>>;

} // namespace periodic_edge
