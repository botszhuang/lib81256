#ifndef NV_HELPER_H
#define NV_HELPER_H

#include <stdexcept>
#include <string>
#include <cuda.h>
#include <cuda_runtime.h>
#include <llvm/Target/TargetOptions.h>
#include "llvm_ir.h"

typedef struct {
    std::string cpu;
    std::string features;
    llvm::TargetOptions options;
} generate_ptx_parameter_Struct;

inline void link_libdevice_internalize(llvm::Module &module);
inline void remove_useless_lib(llvm::Module &module);
void link_libdevice(llvm::Module &module, std::string libdevice_path);
void init_ptx_generator();
std::string ptx_generator(llvm::Module &module, const generate_ptx_parameter_Struct &targetMachineParams);
void nv_metadata(llvm::Module &module, std::string funcName, unsigned int max_tx = 0, unsigned int max_ty = 1, unsigned int max_tz = 1);
void Run_NV_JIT_Compiler(CUmodule &module, std::string ptxCode);

inline void check_cuda_drv(CUresult res, const char* expr, const char* file, int line, const std::string& ctx = {}) {
    if (res != CUDA_SUCCESS) {
        const char* errName = nullptr;
        const char* errStr  = nullptr;
        cuGetErrorName(res, &errName);
        cuGetErrorString(res, &errStr);
        std::string msg = std::string("CUDA Driver Error at ") + file + ":" + std::to_string(line) +
                          " in " + expr + " -> " + (errName ? errName : "UNKNOWN") +
                          " (" + std::to_string(static_cast<int>(res)) + "): " +
                          (errStr ? errStr : "Unknown error");
        if (!ctx.empty()) {
            msg += " [" + ctx + "]";
        }
        throw std::runtime_error(msg);
    }
}

inline void check_cuda_rt(cudaError_t res, const char* expr, const char* file, int line) {
    if (res != cudaSuccess) {
        std::string msg = std::string("CUDA Runtime Error at ") + file + ":" + std::to_string(line) +
                          " in " + expr + " -> " + cudaGetErrorName(res) +
                          " (" + std::to_string(static_cast<int>(res)) + "): " +
                          cudaGetErrorString(res);
        throw std::runtime_error(msg);
    }
}

#define CHECK_CUDA(res)              check_cuda_drv((res), #res, __FILE__, __LINE__)
#define CHECK_CUDA_CTX(res, ctx_str) check_cuda_drv((res), #res, __FILE__, __LINE__, (ctx_str))
#define CHECK_CUDA_RT(res)           check_cuda_rt((res), #res, __FILE__, __LINE__)

#endif
