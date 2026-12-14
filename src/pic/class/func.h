#ifndef PIC_FUNC_H
#define PIC_FUNC_H

#include <atomic>
#include <cstddef>
#include <cuda.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include "tool/tool.h"

template <typename T1>
class doggo_pipi;

namespace pic_func {

struct AsyncPrintStatus {
    std::atomic<bool> has_error{false};
    std::mutex mtx;
    std::string file_path;
    std::string tag;
    std::size_t step_index = 0;
    std::string reason;

    void record_error(
        std::string path,
        std::string field_tag,
        std::size_t step_idx,
        std::string err_reason
    ) noexcept {
        bool expected = false;
        if (has_error.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            try {
                std::lock_guard<std::mutex> lock(mtx);
                file_path  = std::move(path);
                tag        = std::move(field_tag);
                step_index = step_idx;
                reason     = std::move(err_reason);
            } catch (...) {
            }
        }
    }

    void rethrow_if_error() {
        if (!has_error.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        throw std::runtime_error(
            "Async File I/O Error [" + tag + " step " + std::to_string(step_index) +
            " -> " + (file_path.empty() ? "<unknown>" : file_path) + "]: " +
            (reason.empty() ? "Unknown I/O error" : reason)
        );
    }
};

template <typename T1>
bool print_to_file(
    const T1* data,
    const char* file_path,
    std::size_t count,
    unsigned int dim,
    std::string& err_out
) noexcept;

template <typename T1>
void printInput(doggo_pipi<T1>& g0);

template <typename T1>
struct Payload {
    doggo_pipi<T1>* g0;
    T1* data;
    std::string tag;
    const std::size_t index;
    std::size_t count = 0;
    unsigned int dim = 0;
    AsyncPrintStatus* io_status = nullptr;
};

template <typename T1>
void CUDA_CB print_host_func(void* user_data) noexcept;

} // namespace pic_func

#endif // PIC_FUNC_H
