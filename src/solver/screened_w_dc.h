#pragma once

#include "../matrix_types.h"
#include <complex>
#include <string>
#include <vector>

namespace DMFT
{
  namespace screened_w_dc
  {
    struct ScreenedWTensor
    {
      int dim = 0;          // Orbital dimension M (from magic header "W<M>v1")
      int header_site = -1; // Optional site index in 9-token headers (-1 if omitted)
      std::string magic;
      std::string axes;
      double u_sr_eV = 0.0; // Shell-averaged short-range direct interaction U_sr (eV)
      double j_sr_eV = 0.0; // Shell-averaged short-range exchange interaction J_sr (eV)
      double alpha = 0.0;   // Hybrid short-range Fock mixing fraction in [0, 1]
      // 4-index tensor W(m, a, b, p) in chemist's notation (ma|bp), stored at (((m*M + a)*M + b)*M + p) in eV
      std::vector<std::complex<double>> tensor_eV;
      // Reference projected gKS single-particle occupation matrix per spin (M x M)
      DFT_plus_DMFT::Matrix n_archive;
    };

    struct ScreenedWResult
    {
      DFT_plus_DMFT::Matrix fock_k_eV;   // K_{mp} = sum_{a,b} W_{mabp} n_{ab} (eV)
      DFT_plus_DMFT::Matrix raw_add_eV;  // Full M x M DC addition before symmetry/diagonal projection (eV)
      DFT_plus_DMFT::Matrix used_add_eV; // Diagonal-bath DC addition after crystal-field symmetry (eV)
      double energy_eV = 0.0;
      double g_eV = 0.0;                 // alpha * (U_sr - J_sr) (eV)
      double archive_n_diff = 0.0;       // max_{a,b} |n_{ab} - n_archive_{ab}|
      double offdiag_fro_eV = 0.0;       // Frobenius norm of off-diagonal raw_add_eV (eV)
      double herm_err_eV = 0.0;          // max_{m,p} |raw_add_{mp} - conj(raw_add_{pm})| (eV)
    };

    bool has_per_impurity_w_file(const std::string& base_path, int ineq, int iatom);

    std::string resolve_w_file_path(
        const std::string& base_path,
        int ineq,
        int iatom,
        int n_active_impurities);

    ScreenedWTensor read_w_tensor(
        const std::string& path,
        int expected_dim);

    ScreenedWResult evaluate_screened_w_dc(
        const ScreenedWTensor& w,
        const DFT_plus_DMFT::Matrix& n_occ,
        bool full_contraction,
        int local_sym,
        int corr_L);

    const char* mode_name(int hyf_dc_mode);
  }
}
