#include "class.h"
#include "func.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace pic_func {

namespace {

template <typename ElemT>
bool write_rows_to_stream(std::size_t count, unsigned int dim, const ElemT* data, std::FILE* out_stream) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        for (unsigned int d = 0; d < dim; ++d) {
            int rc = 0;
            if constexpr (std::is_integral_v<ElemT>) {
                rc = std::fprintf(out_stream, "%zu\t", static_cast<std::size_t>(data[i * dim + d]));
            } else {
                rc = std::fprintf(out_stream, "%.6e\t", static_cast<double>(data[i * dim + d]));
            }
            if (rc < 0) {
                return false;
            }
        }
        if (std::fputc('\n', out_stream) == EOF) {
            return false;
        }
    }
    return true;
}

template <typename T1>
void report_host_error(Payload<T1>& payload, const std::string& file_path, std::string reason) noexcept {
    if (payload.io_status) {
        payload.io_status->record_error(file_path, payload.tag, payload.index, std::move(reason));
    } else {
        std::fprintf(stderr, "[Async File I/O Error] %s: %s\n", file_path.c_str(), reason.c_str());
    }
}

} // namespace

template <typename T1>
bool print_to_file(
    const T1* data,
    const char* file_path,
    std::size_t count,
    unsigned int dim,
    std::string& err_out
) noexcept {
    errno = 0;
    std::FILE* out_file = std::fopen(file_path, "w");
    if (!out_file) {
        const int err = errno;
        err_out = std::string("fopen() failed: ") + (err != 0 ? std::strerror(err) : "cannot open file");
        return false;
    }

    errno = 0;
    const bool write_ok = write_rows_to_stream(count, dim, data, out_file);
    const int write_errno = errno;

    errno = 0;
    const int close_rc = std::fclose(out_file);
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
void printInput(doggo_pipi<T1>& g0) {
    auto dump_series = [](std::size_t flat_size, unsigned int dim, const auto* ptr) {
        const auto count = flat_size / dim;
        std::printf("--- X: %zu ---\n", count);
        (void)write_rows_to_stream(count, dim, ptr, stdout);
    };

    dump_series(g0.X.size(), g0.dimension, g0.X.data());
    dump_series(g0.V.size(), g0.dimension, g0.V.data());
    dump_series(g0.A.size(), g0.dimension, g0.A.data());
    dump_series(g0.periodic_edge_index_pairs.size(), g0.dimension, g0.periodic_edge_index_pairs.data());
}

template <typename T1>
void CUDA_CB print_host_func(void* user_data) noexcept {
    std::unique_ptr<Payload<T1>> payload(static_cast<Payload<T1>*>(user_data));
    if (!payload || !payload->g0) {
        return;
    }

    if (payload->io_status && payload->io_status->has_error.load(std::memory_order_relaxed)) {
        return;
    }

    try {
        const std::size_t actual_n = (payload->count > 0) ? payload->count : payload->g0->particle_number;
        const unsigned int actual_dim = (payload->dim > 0) ? payload->dim : payload->g0->dimension;
        const std::string file_path =
            payload->g0->output_dir + "/" + payload->tag + "_" + std::to_string(payload->index) + ".txt";

        if (!payload->data && actual_n > 0 && actual_dim > 0) {
            report_host_error(*payload, file_path, "Host buffer pointer `data` is null.");
            return;
        }

        std::string err_reason;
        if (!print_to_file(payload->data, file_path.c_str(), actual_n, actual_dim, err_reason)) {
            report_host_error(*payload, file_path, std::move(err_reason));
        }
    } catch (const std::exception& e) {
        report_host_error(*payload, payload->g0->output_dir, e.what());
    } catch (...) {
        report_host_error(*payload, payload->g0->output_dir, "Unhandled exception inside print_host_func.");
    }
}

template void printInput(doggo_pipi<float>& g0);
template void printInput(doggo_pipi<double>& g0);
template void CUDA_CB print_host_func<float>(void* user_data) noexcept;
template void CUDA_CB print_host_func<double>(void* user_data) noexcept;
template bool print_to_file<float>(const float*, const char*, std::size_t, unsigned int, std::string&) noexcept;
template bool print_to_file<double>(const double*, const char*, std::size_t, unsigned int, std::string&) noexcept;
template bool print_to_file<std::size_t>(const std::size_t*, const char*, std::size_t, unsigned int, std::string&) noexcept;

} // namespace pic_func
