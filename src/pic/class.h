#ifndef PIC_CLASS_H 
#define PIC_CLASS_H 

// C Standard Library 
#include <cstddef> 
#include <cstdio> 
#include <cstdlib> 
#include <cstdint> 
#include <cstring> 

// C++ Standard Library 
#include <algorithm> 
#include <array> 
#include <string> 
#include <typeinfo> 
#include <utility> 
#include <vector> 
#include <cassert> 

// System / OS Headers 
#include <sys/types.h> 

// Project / Local Headers 
#include <castxml_bypass.h> 
#ifndef CASTXML_BYPASS
    #include <iostream> 
    #include "type_macro.h" 
    #include <hash_table/csr_class.h>
    #include <codegen/weight/struct.h>
#endif

template <typename T1> 
class Pic { 
    private: 

        #ifndef CASTXML_BYPASS
            void init_periodic_node_color(
                const std::vector<size_t>& edge_node_list,
                std::vector<size_t>& node_pairs,
                size_t num_total_nodes
            );
            void init_periodic_edge_node_list_and_shift_vectors();
            void init_rebounce_edge_node_list();
            void move_fixed_nodes_to_end( );
            void validate_mesh_nodes(
                size_t node_number,
                uint32_t dimension,
                const std::vector<T1>& node,
                const std::vector<size_t>& triangle_nodes,
                const std::vector<size_t>& global_edge
            );
            void check_core_and_grid_size();
            void check_boundary_edges();
            void check_particle_profile();
            void set_jacobi_parameters();
            void init_solver_and_launch_defaults();
            void check_hash_table(const spatial_virtual_grid::vGridConfig<T1>& config);
        #endif
    public: 

        #ifndef CASTXML_BYPASS
            std::vector<T1> periodic_edge_shift_vectors; 
            std::vector<size_t> periodic_edge_node_list;
            std::vector<size_t> periodic_node_pairs;
            csr_hash_class periodic_edge_hash; 

            std::vector<size_t> rebounce_edge_node_list ; 
            csr_hash_class rebounce_edge_hash; 

            csr_hash_class triangle_cell_hash; 

            std::vector<codegen::weight::periodic::color> periodic_node_color ;
            std::vector<std::array<unsigned int, 3>> periodic_node_color_threads;
            std::vector<std::array<unsigned int, 3>> periodic_node_color_blocks;

            std::array<unsigned int, 3> threads_per_block_fem_cell_N;
            std::array<unsigned int, 3> blocks_per_grid_fem_cell_N;

            std::array<unsigned int, 3> threads_per_block_node_N;
            std::array<unsigned int, 3> blocks_per_grid_node_N;

            size_t free_node_number = 0;
            size_t fixed_node_number = 0;

            std::vector<T1> q_m; 
              
        #endif

        unsigned int WARP_N = 32;
        unsigned int max_threads_z = 32;
        unsigned int max_threads_per_block = 1024 ; // threads per block

        std::string SM_version ;
        std::string libdevice_path ;
        std::string output_dir ;
        std::array<unsigned int, 3> threads; 
        std::array<unsigned int, 3> blocks;
        
        std::array<unsigned int, 3> periodic_boundary_threads; 
        std::array<unsigned int, 3> periodic_boundary_blocks;

        std::array<unsigned int, 3> rebounce_boundary_threads; 
        std::array<unsigned int, 3> rebounce_boundary_blocks;   

        std::array<unsigned int, 3> weight_threads; 
        std::array<unsigned int, 3> weight_blocks; 
        std::vector<uint32_t> virtual_grid_size;
        uint32_t loop_N = 0;
        uint32_t print_interval = 5;
        uint32_t dimension = 2;
        T1 dt = static_cast<T1>(0.1);
        size_t particle_number = 0;
        
        // ----- particle -----
        std::vector<T1> X ; // ( x0,y0,x1,y1,... )
        std::vector<T1> V ; // ( vx0,vy0,vx1,vy1,... )
        std::vector<T1> A ; // ( ax0,ay0,ax1,ay1,... )
        std::vector<T1> charge;
        std::vector<T1> mass ;

        // ----- cell/node -----
        size_t node_number = 0; // node_number = rho.size() / dimension
        std::vector<T1> rho; // [ density0 @ node0, density1 @ node1, ... ]
        //size_t global_edge_number ; // = node_number / 2
        std::vector<T1> node;  // ( x0,y0,x1,y1,... )
        std::vector<size_t> global_edge; // [( node0,node1 ), ( node2,node3 ), ... ]
        std::vector<size_t> triangle_nodes; // [( node0,node1,node2 ), ( node3,node4,node5 ), ... ]

        std::vector<size_t> fixed_boudary_node_list;
        std::vector<T1> phi; // 對應 fixed_boudary_node_list 順序之固定邊界電位
        
        // ----- edge -----
        std::vector<size_t> periodic_edge_index_pairs ; // [( edge0,edge1 ), ( edge2,edge3 ), ... ]
        std::vector<size_t> rebounce_edge_index_list ; // [ edge0, edge1, ... ]
        

        T1 virtual_box_padding_ratio = static_cast<T1>(0.1);
        T1 boundary_padding_ratio = static_cast<T1>(1.0); // 週期與反射邊界雜湊表外擴比例
        T1 in_cell_eps; // 三角形重心座標面積判定相對容許誤差
        T1 jacobi_rtol = static_cast<T1>(0); // Jacobi 相對收斂門檻 (0 代表於 run() 自動預設)
        T1 jacobi_atol = static_cast<T1>(0); // Jacobi 絕對收斂門檻 (0 代表於 run() 自動預設)
        int32_t max_jacobi_iter = 0;         // Jacobi 最大迭代次數 (0 代表於 run() 自動預設)
        int32_t jacobi_check_interval = 0;   // Jacobi 收斂檢查間隔 (0 代表於 run() 預設為 5)
        std::string accelerate_type ;
        
        Pic();
        ~Pic();
        void run();
    
};

// This creates a concrete version of the class that castxml CAN see. 
typedef Pic<double> Pic_double; 
typedef Pic<float> Pic_float; 
inline void __dummy_force_castxml(Pic_double dummy) {} 
inline void __dummy_force_castxml(Pic_float dummy) {} 

#endif // PIC_CLASS_H
