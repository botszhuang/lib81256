#include "nv_helper.h"
#include <filesystem>
#include <stdexcept>
#include <llvm/ADT/SmallString.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Linker/Linker.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/TargetParser/Host.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>

inline void link_libdevice_internalize(llvm::Module &module) {
    std::cout << "** (Internalize) libdevice 函式庫中...\n";
    for (auto &F : module.functions()) {
        if (F.isDeclaration()) { continue; }
        if (F.getCallingConv() == llvm::CallingConv::PTX_Kernel || F.getName().ends_with("_func")) { continue; }
        F.setLinkage(llvm::GlobalValue::InternalLinkage);
    }
    for (auto &GV : module.globals()) {
        if (!GV.isDeclaration()) {
            GV.setLinkage(llvm::GlobalValue::InternalLinkage);
        }
    }
}

inline void remove_useless_lib(llvm::Module &module) {
    std::cout << "** 執行 GlobalDCE 移除無用 libdevice 程式碼...\n";
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder pb;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    
    //llvm::ModulePassManager mpm;
    //mpm.addPass(llvm::GlobalDCEPass());

    // 啟用完整 O3 管線（含 Inliner、InstCombine、GVN、LICM 與 GlobalDCE）
    llvm::ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);

    mpm.run(module, mam);
}

void link_libdevice(llvm::Module &module, std::string libdevice_path) {
    llvm::LLVMContext &ctx = module.getContext();

    const char* candidates[] = {
        "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
        "/usr/local/cuda-12.8/nvvm/libdevice/libdevice.10.bc",
        "/usr/local/cuda-12.3/nvvm/libdevice/libdevice.10.bc",
        "/usr/local/cuda-12.2/nvvm/libdevice/libdevice.10.bc",
        "/usr/local/cuda-12.1/nvvm/libdevice/libdevice.10.bc",
        "/usr/local/cuda-12.0/nvvm/libdevice/libdevice.10.bc",
        "/usr/lib/nvidia-cuda-toolkit/libdevice/libdevice.10.bc"
    };

    std::string resolved_path = libdevice_path;
    if (resolved_path.empty() || !std::filesystem::exists(resolved_path)) {
        for (const char* path : candidates) {
            if (std::filesystem::exists(path)) {
                resolved_path = path;
                std::cout << "** 自動偵測到 libdevice.10.bc 於: " << resolved_path << "\n";
                break;
            }
        }
    }

    if (resolved_path.empty() || !std::filesystem::exists(resolved_path)) {
        throw std::runtime_error("Could not find libdevice.10.bc (configured: '" + libdevice_path + "').");
    }

    llvm::SMDiagnostic err;
    std::unique_ptr<llvm::Module> libdeviceModule = llvm::parseIRFile(resolved_path, err, ctx);
    if (!libdeviceModule) {
        throw std::runtime_error(
            "Failed to parse libdevice.10.bc (" + resolved_path + "): " + err.getMessage().str()
        );
    }

    std::cout << "**成功載入 libdevice.10.bc Module...\n";
    if (llvm::Linker::linkModules(module, std::move(libdeviceModule))) {
        throw std::runtime_error("Failed to link libdevice.10.bc into LLVM module.");
    }
    link_libdevice_internalize(module);
    remove_useless_lib(module);
}

void init_ptx_generator() {
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
}

std::string ptx_generator(llvm::Module &module, const generate_ptx_parameter_Struct &targetMachineParams) {
    llvm::Triple targetTriple(module.getTargetTriple());
    if (targetTriple.empty()) {
        targetTriple = llvm::Triple(llvm::sys::getDefaultTargetTriple());
        module.setTargetTriple(targetTriple);
    }

    std::string error;
    const llvm::Target *target = llvm::TargetRegistry::lookupTarget(targetTriple, error);
    if (!target) {
        throw std::runtime_error("TargetRegistry::lookupTarget failed: " + error);
    }

    if (targetMachineParams.cpu.empty()) {
        throw std::runtime_error("Target GPU SM_version (cpu) is empty.");
    }

    std::unique_ptr<llvm::TargetMachine> targetMachine(
        target->createTargetMachine(
            targetTriple,
            targetMachineParams.cpu,
            targetMachineParams.features,
            targetMachineParams.options,
            llvm::Reloc::Static,
            llvm::CodeModel::Small,
            llvm::CodeGenOptLevel::Aggressive
        )
    );
    if (!targetMachine) {
        throw std::runtime_error("Failed to create LLVM TargetMachine for " + targetMachineParams.cpu);
    }
    module.setDataLayout(targetMachine->createDataLayout());

    llvm::SmallString<4096> ptxBuffer;
    llvm::raw_svector_ostream os(ptxBuffer);
    llvm::legacy::PassManager pm;

    if (targetMachine->addPassesToEmitFile(pm, os, nullptr, llvm::CodeGenFileType::AssemblyFile)) {
        throw std::runtime_error("TargetMachine cannot emit PTX AssemblyFile.");
    }
    pm.run(module);
    return std::string(ptxBuffer.str());
}
