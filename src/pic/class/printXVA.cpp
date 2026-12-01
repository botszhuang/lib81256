#include "class.h"
#include "func.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>

namespace pic_func {

inline void print_size_t(const auto N, const auto dim, const size_t *X, FILE *F_out) {
    for (auto i = 0; i < N; i++) {
        for (unsigned int d = 0; d < dim; ++d) {
            std::fprintf(F_out, "%zu\t", X[i * dim + d]);
        }
        std::fprintf(F_out, "\n");
    }
}

template <typename T1>
inline bool print_func(const size_t N, const unsigned int dim, const T1 *X, FILE *F_out) noexcept {
    for (size_t i = 0; i < N; i++) {
        for (unsigned int d = 0; d < dim; ++d) {
            int rc = 0;
            if constexpr (std::is_integral_v<T1>) {
                rc = std::fprintf(F_out, "%zu\t", static_cast<size_t>(X[i * dim + d]));
            } else {
                rc = std::fprintf(F_out, "%.6e\t", static_cast<double>(X[i * dim + d]));
            }
            if (rc < 0) {
                return false;
            }
        }
        if (std::fputc('\n', F_out) == EOF) {
            return false;
        }
    }
    return true;
}

template <typename T1>
inline bool print_to_file(
    const T1 *X_array,
    const char *f_name,
    size_t count,
    unsigned int dim,
    std::string &err_out
) noexcept {
    errno = 0;
    FILE *F_out = std::fopen(f_name, "w");
    if (!F_out) {
        const int e = errno;
        err_out = std::string("fopen() failed: ") + (e != 0 ? std::strerror(e) : "cannot open file");
        return false;
    }

    errno = 0;
    const bool write_ok = print_func(count, dim, X_array, F_out);
    const int write_errno = errno;

    errno = 0;
    const int close_rc = std::fclose(F_out);
    const int close_errno = errno;

    if (!write_ok) {
        err_out = std::string("fprintf() write error: ") +
                  (write_errno != 0 ? std::strerror(write_errno) : "stream write failed (disk full?)");
        return false;
    }
    if (close_rc != 0) {
        err_out = std::string("fclose() flush error: ") +
                  (close_errno != 0 ? std::strerror(close_errno) : "failed to flush/close file");
        return false;
    }
    return true;
}

template <typename T1>
void printInput(Pic<T1> &g0) {
    auto func_lf = [](auto X_size, auto dim, auto X_data) {
        auto X_num = static_cast<size_t>(X_size / dim);
        std::printf("--- X: %zu ---\n", X_num);
        (void)print_func(X_num, dim, X_data, stdout);
    };

    func_lf(g0.X.size(), g0.dimension, g0.X.data());
    func_lf(g0.V.size(), g0.dimension, g0.V.data());
    func_lf(g0.A.size(), g0.dimension, g0.A.data());

    auto func_size_t = [](auto X_size, auto dim, auto X_data) {
        auto X_num = static_cast<size_t>(X_size / dim);
        std::printf("--- X: %zu ---\n", X_num);
        print_size_t(X_num, dim, X_data, stdout);
    };
    func_size_t(g0.periodic_edge_index_pairs.size(), g0.dimension, g0.periodic_edge_index_pairs.data());
}

template void printInput(Pic<float> &g0);
template void printInput(Pic<double> &g0);

template <typename T1>
void CUDA_CB print_host_func(void* userData) noexcept {
    std::unique_ptr<Payload<T1>> p(static_cast<Payload<T1>*>(userData));
    if (!p || !p->g0) {
        return;
    }

    // 若先前已有其他檔案寫入失敗，直接略過後續寫檔以節省 I/O
    if (p->io_status && p->io_status->has_error.load(std::memory_order_relaxed)) {
        return;
    }

    try {
        const size_t actual_N = (p->count > 0) ? p->count : p->g0->particle_number;
        const unsigned int actual_dim = (p->dim > 0) ? p->dim : p->g0->dimension;
        const std::string f_name =
            p->g0->output_dir + "/" + p->tag + "_" + std::to_string(p->index) + ".txt";

        if (!p->data && actual_N > 0 && actual_dim > 0) {
            if (p->io_status) {
                p->io_status->record_error(f_name, p->tag, p->index, "Host buffer pointer `data` is null.");
            }
            return;
        }

        std::string err_reason;
        if (!print_to_file(p->data, f_name.c_str(), actual_N, actual_dim, err_reason)) {
            if (p->io_status) {
                p->io_status->record_error(f_name, p->tag, p->index, std::move(err_reason));
            } else {
                std::fprintf(stderr, "[Async File I/O Error] %s: %s\n", f_name.c_str(), err_reason.c_str());
            }
        }
    } catch (const std::exception &e) {
        if (p->io_status) {
            p->io_status->record_error(p->g0->output_dir, p->tag, p->index, e.what());
        }
    } catch (...) {
        if (p->io_status) {
            p->io_status->record_error(p->g0->output_dir, p->tag, p->index, "Unhandled exception inside print_host_func.");
        }
    }
}

template void CUDA_CB print_host_func<float>(void* userData) noexcept;
template void CUDA_CB print_host_func<double>(void* userData) noexcept;


template bool print_to_file<float>(const float*, const char*, size_t, unsigned int, std::string&) noexcept;
template bool print_to_file<double>(const double*, const char*, size_t, unsigned int, std::string&) noexcept;
template bool print_to_file<size_t>(const size_t*, const char*, size_t, unsigned int, std::string&) noexcept;

} // namespace pic_func
