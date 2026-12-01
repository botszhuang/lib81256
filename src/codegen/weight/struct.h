#ifndef CODEGEN_WEIGHT_STRUCT_H
#define CODEGEN_WEIGHT_STRUCT_H

#include <vector>

namespace codegen::weight::periodic {
    struct color {
        size_t element_size;
        std::vector<size_t> index_list;
    };
    // element_size：該類別中每個群組包含的節點數（例如 2 代表兩點一組、4 代表四角四點一組）。   
    // index_list：該類別在攤平節點陣列。
} // namespace codegen::weight::periodic

#endif // CODEGEN_WEIGHT_STRUCT_H
