#include "nv_helper.h"

void nv_metadata(
    llvm::Module &m,
    std::string funcName,
    unsigned int max_tx,
    unsigned int max_ty,
    unsigned int max_tz
) {
    llvm::Function *Func = m.getFunction(funcName);
    if (!Func) {
        std::cerr << "[警告] nv_metadata: 找不到函式 '" << funcName << "'，無法加入 Kernel 標記。\n";
        return;
    }

    llvm::LLVMContext &ctx = m.getContext();
    llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
    llvm::NamedMDNode *md = m.getOrInsertNamedMetadata("nvvm.annotations");

    auto add_int_md = [&](const char *tag, unsigned int val) {
        llvm::Metadata *vals[] = {
            llvm::ValueAsMetadata::get(Func),
            llvm::MDString::get(ctx, tag),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32Ty, val))
        };
        md->addOperand(llvm::MDNode::get(ctx, vals));
    };

    add_int_md("kernel", 1);

    if (max_tx > 0) {
        add_int_md("maxntidx", max_tx);
        add_int_md("maxntidy", max_ty > 0 ? max_ty : 1u);
        add_int_md("maxntidz", max_tz > 0 ? max_tz : 1u);
    }
}
