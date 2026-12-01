#ifndef HASH_TABLE_CSR_GENERICS_H
#define HASH_TABLE_CSR_GENERICS_H
#include <cstddef>
#include <functional>
#include <vector>
#include <tuple>
#include <algorithm>

namespace CSR {

    // ==============================================================
    // 1. 泛型 CSR 雜湊表建構器 
    // CSR: Compressed Sparse Row
    // ==============================================================
    inline auto generics( const auto config, std::function<void(std::vector<std::vector<size_t>>&)>  histogram_func ) {
        
        const size_t total_cells = config.num_cells_x * config.num_cells_y;
        
        std::vector<std::vector<size_t>> grid_data(total_cells);
        
        // histogram function to populate the grid data
         histogram_func( grid_data );
    
        // 3：多配置一個空間作為 Sentinel (守衛值)，大小設為 total_cells + 1
        // hash_index[i] 表示第 i 個網格在一維 hash_table 中的起始位置
        // hash_index[0] = 0
        // data count in the 0th grid = hash_index[1] - hash_index[0]
        // data count in the 1sd grid = hash_index[2] - hash_index[1]
        // ......
        // data count in the i-th grid = hash_index[i+1] - hash_index[i]
        // data count in the last grid = hash_index[total_cells] - hash_index[total_cells - 1]
        // hash_index[total_cells] 表示一維 hash_table 的總大小

        // 0, 1, 2, ..., total_cells - 1, total_cells (sentinel)
        std::vector<size_t> hash_index(total_cells + 1, 0);

        // 2. Deduplicate
        #pragma omp parallel for schedule(static) if(total_cells >= 256)
        for (size_t i = 0; i < total_cells; ++i) {
            auto& vec = grid_data[i];
            std::sort(vec.begin(), vec.end()); 
            auto new_end = std::unique(vec.begin(), vec.end());
            vec.erase(new_end, vec.end());
        }

        // 3. Prefix Sum 
        hash_index[0] = 0;
        for (auto i = 0; i < total_cells; ++i) {
            // 3. Prefix sum for hash_index
            auto j = i +1 ;
            hash_index[j] = hash_index[i] + grid_data[i].size();
        }


        // 4. 建立一維 Flat Hash Table
        std::vector<size_t> hash_table ;
        hash_table.reserve(hash_index[total_cells]);
        for (const auto& p : grid_data) {            
            hash_table.insert(hash_table.end(), p.begin(), p.end());
        }
        

        return std::make_tuple(hash_index, hash_table);   
    }
 
    inline auto read_hash_table(const std::vector<size_t>& hash_index, const std::vector<size_t>& hash_table, size_t idx) {
        size_t start = hash_index[idx];
        size_t end = hash_index[idx + 1];
        return std::vector<size_t>(hash_table.begin() + start, hash_table.begin() + end);
    }
}


#endif // HASH_TABLE_CSR_GENERICS_H