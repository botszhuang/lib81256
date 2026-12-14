#include "class.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

template <typename T1>
inline bool check_compute_Q0( const std::vector<T1>& charge ) {
    bool has_pos = false;
    bool has_neg = false;

    for (const auto& q : charge) {
        if (q > T1(0)) {
            has_pos = true;
        } else if (q < T1(0)) {
            has_neg = true;
        }
        // 若同時存在正負電荷物種，系統可自行中和，不需人工背景 Q0
        if (has_pos && has_neg) {
            return false;
        }
    }

    // 只有「單一電性」（全正或全負）時才回傳 true；空陣列或全中性回傳 false
    return ( has_pos != has_neg) ;
}

template <typename T1>
bool doggo_pipi<T1>::do_compute_Q0() {

    if (node_number == 0 || triangle_nodes.empty() || charge.empty()) {
        return false;
    }

    bool has_background_Q0 = check_compute_Q0( charge );

    if (!has_background_Q0) { return false; }

    Q_0.assign(node_number, static_cast<T1>(0));


    // 1. 計算粒子總電荷 Q_total
    double Q_total = 0.0;
    const size_t n_q = std::min(particle_number, charge.size());
    for (size_t i = 0; i < n_q; ++i) {
        Q_total += static_cast<double>(charge[i]);
    }

    // 2. 三角形迴圈：取得頂點座標 -> 計算面積 S_c -> 累加至三個頂點與總面積 A_total
    double A_total = 0.0;
    const size_t cell_N = triangle_nodes.size() / 3;

    for (size_t c = 0; c < cell_N; ++c) {
        const size_t n0 = triangle_nodes[c * 3];
        const size_t n1 = triangle_nodes[c * 3 + 1];
        const size_t n2 = triangle_nodes[c * 3 + 2];

        const double x0 = static_cast<double>(node[n0 * dimension]);
        const double y0 = static_cast<double>(node[n0 * dimension + 1]);
        const double x1 = static_cast<double>(node[n1 * dimension]);
        const double y1 = static_cast<double>(node[n1 * dimension + 1]);
        const double x2 = static_cast<double>(node[n2 * dimension]);
        const double y2 = static_cast<double>(node[n2 * dimension + 1]);

        const double S_c = 0.5 * std::abs((x0 - x1) * (y0 - y2) - (y0 - y1) * (x0 - x2));
        A_total += S_c;

        const T1 A_val = static_cast<T1>(S_c);
        Q_0[n0] += A_val;
        Q_0[n1] += A_val;
        Q_0[n2] += A_val;
    }
 
    // 3. 統一乘上 (Q_total / A_total) / 3
    const T1 scale = static_cast<T1>(Q_total / (3.0 * A_total));
    for (size_t i = 0; i < node_number; ++i) {
        Q_0[i] *= scale;
    }

    
    return true;
}

template bool doggo_pipi<double>::do_compute_Q0();
template bool doggo_pipi<float>::do_compute_Q0();