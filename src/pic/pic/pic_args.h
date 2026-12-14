#ifndef PIC_ARGS_H
#define PIC_ARGS_H

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>
#include "api/api.h"
#include "pic/class.h"
#include "pic/class/func.h"
#include "hash_table/csr_class_gpu.h"
#include "codegen/accelerate/init.h"
#include "codegen/leapfrog/init.h"
#include "codegen/boundary/init.h"
#include "codegen/weight/weight.h"
#include "codegen/fem/fem.h"
#include "codegen/subtract_Q0/init.h"
#include "type_macro.h"

namespace pic {

    template <typename T1>
    struct buffer {
        CUdeviceptr d           = 0;
        T1 *        h           = nullptr;
        size_t      bytes       = 0;
        bool        pinned      = false;

        CUevent     copy_event  = nullptr;
        CUevent     print_event = nullptr;
        CUevent     calc_event  = nullptr;
    };

    // ---------- 粒子資料結構 ----------
    template <typename T1>
    struct particle_struct {
        std::vector<buffer<T1>> X;
        std::vector<buffer<T1>> V;
        std::vector<buffer<T1>> A;

        std::vector<CUdeviceptr> d_X;
        std::vector<CUdeviceptr> d_V;
        std::vector<CUdeviceptr> d_A;

        CUdeviceptr d_mass   = 0;
        CUdeviceptr d_charge = 0;
        CUdeviceptr d_q_m    = 0;
    };

    // ---------- FEM Poisson Solver (Jacobi) & 電場梯度 ----------
    template <typename T1>
    struct fem_struct {
        CUdeviceptr d_LSM     = 0;
        CUdeviceptr d_V01V02  = 0;
        CUdeviceptr d_diag    = 0;
        CUdeviceptr d_res     = 0;

        CUdeviceptr d_check     = 0;
        int *       h_check     = nullptr;
        size_t      check_bytes = sizeof(int);
        size_t      res_zero_bytes = 0;

        codegen::fem::local_stiffness_matrix::func LSM_f{nullptr, false};
        codegen::fem::local_stiffness_matrix::arg  LSM_args{};

        codegen::fem::diag::func diag_f{nullptr, false};
        codegen::fem::diag::arg  diag_args{};
        CUevent diag_done = nullptr;

        codegen::fem::V01V02::func V01V02_f{nullptr, false};
        codegen::fem::V01V02::arg  V01V02_args{};

        codegen::fem::jacobi::residual::func jacobi_res_f{nullptr, false};
        codegen::fem::jacobi::residual::arg  jacobi_res_args{};
        CUevent jacobi_res_done = nullptr;

        codegen::fem::jacobi::update_phi::step::func  jacobi_step_f{nullptr, false};
        codegen::fem::jacobi::update_phi::check::func jacobi_check_f{nullptr, false};
        codegen::fem::jacobi::update_phi::step::arg   jacobi_step_args{};
        codegen::fem::jacobi::update_phi::check::arg  jacobi_check_args{};

        codegen::fem::E::func             E_f{nullptr, false};
        std::vector<codegen::fem::E::arg> E_args;

        // 每支 FEM Kernel 各自獨立的啟動參數
        threadTy lsm_threads{32, 1, 1};
        threadTy lsm_blocks{1, 1, 1};

        threadTy diag_threads{32, 1, 1};
        threadTy diag_blocks{1, 1, 1};

        threadTy v01v02_threads{32, 1, 1};
        threadTy v01v02_blocks{1, 1, 1};

        threadTy E_threads{32, 1, 1};
        threadTy E_blocks{1, 1, 1};

        threadTy jacobi_res_threads{32, 1, 1};
        threadTy jacobi_res_blocks{1, 1, 1};

        threadTy jacobi_step_threads{32, 1, 1};
        threadTy jacobi_step_blocks{1, 1, 1};

        threadTy jacobi_check_threads{32, 1, 1};
        threadTy jacobi_check_blocks{1, 1, 1};
    };

    // ---------- Leapfrog 粒子推進 ----------
    struct leapfrog_struct {
        codegen::leapfrog::X::V0_func V0_f{nullptr, false};
        codegen::leapfrog::X::func    V_f{nullptr, false};
        codegen::leapfrog::X::func    X_f{nullptr, false};

        std::vector<codegen::leapfrog::X::arg> V0_args;
        std::vector<codegen::leapfrog::X::arg> V_args;
        std::vector<codegen::leapfrog::X::arg> X_args;
    };

    // ---------- 邊界處理 (Periodic BP0/BP1 & Rebounce BW0/BW1) ----------
    struct boundary_periodic_struct {
        codegen::boundary::periodic::func f0{nullptr, false};
        codegen::boundary::periodic::func f1{nullptr, false};

        std::string BP0_name = "boundary_periodic_0";
        std::string BP1_name = "boundary_periodic_1";

        std::vector<codegen::boundary::periodic::arg> args;
    };

    struct boundary_rebounce_struct {
        codegen::boundary::rebounce::func f0{nullptr, false};
        codegen::boundary::rebounce::func f1{nullptr, false};

        std::string BW0_name = "boundary_rebounce_0";
        std::string BW1_name = "boundary_rebounce_1";

        std::vector<codegen::boundary::rebounce::arg> args;
    };

    struct boundary_struct {
        std::vector<CUdeviceptr> d_P_is_cross;
        std::vector<size_t>      P_is_cross_bytes;

        boundary_periodic_struct boundary_periodic;
        boundary_rebounce_struct boundary_rebounce;
    };

    // ---------- 電荷權重分配 (Particle-to-Grid Weighting) ----------
    struct weight_struct {
        codegen::weight::func             f{nullptr};
        std::vector<codegen::weight::arg> args;
        CUevent done = nullptr;
    };

    // ---------- 週期邊界權重合併 ----------
    struct periodic_edge_struct {
        std::vector<codegen::weight::periodic::func> f;
        std::vector<codegen::weight::periodic::arg>  args;
        std::vector<threadTy>                        threads;
        std::vector<threadTy>                        blocks;
        std::vector<CUevent>                         events;
        CUevent *                                    fork = nullptr;
        std::vector<CUstream>                        streams;
    };

    // ---------- Subtract Q0 ----------
    struct subtract_Q0_struct {
        codegen::subtract_Q0::func             f{nullptr, false};
        std::vector<codegen::subtract_Q0::arg> args;
        CUdeviceptr                            d_Q0 = 0;
        CUevent                                done = nullptr;
    };

    // ---------- PIC 主參數總表 ----------
    template <typename T1>
    struct args {
        CUmodule  m   = nullptr;
        CUdevice  dev = 0;
        CUcontext ctx = nullptr;

        doggo_pipi<T1> &c0;
        std::string &ptxCode;
        spatial_virtual_grid::vGridConfig<T1> &config;

        args(
            doggo_pipi<T1> &c0_in,
            std::string &ptxCode_in,
            spatial_virtual_grid::vGridConfig<T1> &config_in
        ) noexcept
            : c0(c0_in)
            , ptxCode(ptxCode_in)
            , config(config_in)
            {}

        std::optional<CUstream> stream_Calc;
        std::optional<CUstream> stream_copy;
        std::optional<CUstream> stream_print;

        unsigned int step = 2;

        using pipeline_func       = void (*)(args<T1> &, unsigned int);
        using print_pipeline_func = void (*)(args<T1> &, unsigned int, size_t, ::pic_func::AsyncPrintStatus &);

        std::vector<pipeline_func>       pipeline;
        std::vector<print_pipeline_func> print_pipeline;

        std::optional<size_t> cell_N;
        std::optional<size_t> free_node_number;

        std::optional<CUdeviceptr> d_nodes;
        std::optional<CUdeviceptr> d_triangle_nodes_id;

        std::optional<CUdeviceptr> d_periodic_edges;
        std::optional<CUdeviceptr> d_periodic_node_list;
        std::optional<CUdeviceptr> d_periodic_shift_table;
        std::optional<CUdeviceptr> d_rebounce_element_node_list;

        std::optional<csr_hash_class_gpu> d_triangle_cell_hash;
        std::optional<csr_hash_class_gpu> d_triangle_edge_hash;
        std::optional<csr_hash_class_gpu> d_periodic_edge_hash;

        std::optional<std::vector<CUdeviceptr>> d_color_indices;

        std::optional<particle_struct<T1>>      p;
        std::optional<buffer<T1>>               phi;
        std::optional<std::vector<buffer<T1>>>  cell_E;
        std::optional<std::vector<CUdeviceptr>> d_cell_E;
        std::optional<buffer<T1>>               rho;
        std::optional<fem_struct<T1>>           fem;

        std::optional<leapfrog_struct>      leapfrog;
        std::optional<accelerate::acc>      A_f;
        std::optional<weight_struct>        weight;
        std::optional<boundary_struct>      boundary;
        std::optional<periodic_edge_struct> rho_periodic_edge;
        std::optional<periodic_edge_struct> res_periodic_edge;
        std::optional<periodic_edge_struct> diag_periodic_edge;
        std::optional<subtract_Q0_struct>   subtract_Q0;
    };

} // namespace pic

#endif // PIC_ARGS_H
