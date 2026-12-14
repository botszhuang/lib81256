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
class doggo_pipi {
    private:
        #ifndef CASTXML_BYPASS
            void init_threads_and_block();
            void set_jacobi_parameters();
            bool do_compute_Q0();
        #endif

    public:
        #ifndef CASTXML_BYPASS
            std::vector<T1> periodic_edge_shift_vectors;
            std::vector<size_t> periodic_edge_node_list;
            std::vector<size_t> periodic_node_pairs;
            csr_hash_class periodic_edge_hash;

            std::vector<size_t> rebounce_edge_node_list;
            csr_hash_class rebounce_edge_hash;

            csr_hash_class triangle_cell_hash;

            // --- Periodic Sum (各顏色群組獨立 threads & blocks) ---
            std::vector<codegen::weight::periodic::color> periodic_node_color;
            std::vector<threadTy> periodic_node_color_threads;
            std::vector<threadTy> periodic_node_color_blocks;

            // --- Leapfrog (X / V / V0 共用) ---
            threadTy threads_per_block_leapfrog;
            threadTy blocks_per_grid_leapfrog;

            // --- Accelerate (由 const_q_mass 或 A_f 寫入) ---
            threadTy threads_per_block_acc;
            threadTy blocks_per_grid_acc;

            // --- Weight ---
            threadTy weight_threads;
            threadTy weight_blocks;

            // --- Periodic Boundary (BP0 / BP1 各自獨立) ---
            threadTy periodic_boundary0_threads;
            threadTy periodic_boundary0_blocks;

            threadTy periodic_boundary1_threads;
            threadTy periodic_boundary1_blocks;

            // --- Rebounce Wall Boundary (BW0 / BW1 各自獨立) ---
            threadTy rebounce_boundary0_threads;
            threadTy rebounce_boundary0_blocks;

            threadTy rebounce_boundary1_threads;
            threadTy rebounce_boundary1_blocks;

            // --- Subtract Q0 ---
            threadTy threads_per_block_Q0;
            threadTy blocks_per_grid_Q0;

            // --- FEM Kernels (每支 Kernel 各自擁有獨立的 threads & blocks) ---
            threadTy threads_per_block_fem_lsm;
            threadTy blocks_per_grid_fem_lsm;

            threadTy threads_per_block_fem_diag;
            threadTy blocks_per_grid_fem_diag;

            threadTy threads_per_block_fem_v01v02;
            threadTy blocks_per_grid_fem_v01v02;

            threadTy threads_per_block_fem_E;
            threadTy blocks_per_grid_fem_E;

            threadTy threads_per_block_fem_jacobi_res;
            threadTy blocks_per_grid_fem_jacobi_res;

            threadTy threads_per_block_fem_jacobi_step;
            threadTy blocks_per_grid_fem_jacobi_step;

            threadTy threads_per_block_fem_jacobi_check;
            threadTy blocks_per_grid_fem_jacobi_check;

            size_t free_node_number = 0;
            size_t fixed_node_number = 0;

            std::vector<T1> q_m;
            std::vector<T1> Q_0;

            bool has_background_Q0 = false;
        #endif

        unsigned int WARP_N = 32;
        unsigned int max_threads_z = 32;
        unsigned int max_threads_per_block = 1024;

        std::string SM_version;
        std::string libdevice_path;
        std::string output_dir;

        std::vector<uint32_t> virtual_grid_size;
        uint32_t loop_N = 0;
        uint32_t print_interval = 5;
        uint32_t dimension = 2;
        T1 dt = static_cast<T1>(0.1);
        size_t particle_number = 0;

        // ----- particle -----
        std::vector<T1> X;
        std::vector<T1> V;
        std::vector<T1> A;
        std::vector<T1> charge;
        std::vector<T1> mass;

        // ----- cell/node -----
        size_t node_number = 0;
        std::vector<T1> rho;
        std::vector<T1> node;
        std::vector<size_t> global_edge;
        std::vector<size_t> triangle_nodes;

        std::vector<size_t> fixed_boudary_node_list;
        std::vector<T1> phi;

        // ----- edge -----
        std::vector<size_t> periodic_edge_index_pairs;
        std::vector<size_t> rebounce_edge_index_list;

        T1 virtual_box_padding_ratio = static_cast<T1>(0.1);
        T1 boundary_padding_ratio = static_cast<T1>(1.1);
        T1 in_cell_eps;
        T1 jacobi_max_res = static_cast<T1>(0);
        T1 jacobi_omega = static_cast<T1>(0.8);
        int32_t max_jacobi_iter = 0;
        int32_t jacobi_check_interval = 0;
        std::string accelerate_type;

        bool PRINT_Particle_X = false;
        bool PRINT_Particle_A = false;
        bool PRINT_Particle_V = false;

        bool PRINT_PHI = false;
        bool PRINT_RHO = false;
        bool PRINT_cell_E = false;

        bool PRINT_LLVM_IR = false;

        doggo_pipi();
        ~doggo_pipi();
        void doggo_pipi_run();
};

typedef doggo_pipi<double> Pic_double;
typedef doggo_pipi<float> Pic_float;
inline void __dummy_force_castxml(Pic_double dummy) { (void)dummy; }
inline void __dummy_force_castxml(Pic_float dummy) { (void)dummy; }

#endif // PIC_CLASS_H
