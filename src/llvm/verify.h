#ifndef LLVM_VERIFY_H
#define LLVM_VERIFY_H

#include <stdexcept>
#include <string>
#include "llvm_ir.h"

inline void verify_module(llvm::Module &module) {
    std::string err_msg;
    llvm::raw_string_ostream err_os(err_msg);
    if (llvm::verifyModule(module, &err_os)) {
        err_os.flush();
        throw std::runtime_error("LLVM IR verification failed:\n" + err_msg);
    }
}

inline void print_module(llvm::Module &module) {
    std::cout << "--- Print LLVM IR ---\n";
    module.print(llvm::outs(), nullptr);
}

#endif
