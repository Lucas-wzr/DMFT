#include "double_counting.h"
#include "screened_w_dc.h"
#include "../mpi_environment.h"
#include "../debug.h"
#include "../constants.h"
#include "../global_variables.h"
#include "Slater_Condon_parameterization.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
  // For Slater-Condon interactions, U denotes F0, so the legacy conversion
  // from Kanamori U to averU does not apply. Use F0 and the shell-averaged J
  // in the DC formula; when explicit Slater integrals are supplied, derive
  // both values from them to keep DC consistent with the impurity interaction.
  // The returned vector contains {U_dc, J_dc} in Hartree.
  std::vector<double> slater_dc_parameters(int ineq, DFT_output::atoms_info& atom)
  {
    const int iatom = atom.ineq_iatom(ineq);
    const double U = atom.Uval(iatom), J = atom.Jval(iatom);
    std::ifstream input("Slater_integrals_impurity" + std::to_string(ineq) + ".dat");
    if(!input) return {U, J};
    const int l = atom.L(iatom);
    const auto F = DMFT::slater_condon::read_integrals(input, l, GLC::Hartree_to_eV);
    double average_J;
    if(l == 1) average_J = F[1] / 5.0;
    else if(l == 2) average_J = (F[1] + F[2]) / 14.0;
    else average_J = (286.0 * F[1] + 195.0 * F[2] + 250.0 * F[3]) / 6435.0;
    return {F[0], average_J};
  }

  void compute_shell_dc_uj(
      int ineq,
      DFT_output::atoms_info& atom,
      const DMFT::input_info& in,
      double& averU,
      double& averJ)
  {
    const int iatom = atom.ineq_iatom(ineq);
    const int m_tot = atom.iatom_norb()[iatom];
    const double Norb = 2.0 * m_tot;
    averU = (atom.Uval(iatom) + (atom.Uval(iatom) - 2.0 * atom.Jval(iatom)) * (Norb - 2.0)) / (Norb - 1.0);
    averJ = atom.Jval(iatom);
    if(in.get().interaction_type == "slater_condon")
    {
      const auto parameters = slater_dc_parameters(ineq, atom);
      averU = parameters[0];
      averJ = parameters[1];
    }
  }
}

namespace DMFT
{
  void double_counting::cal_double_counting(
      const std::string& type, const bool SOC, const int nspin,
      DFT_output::atoms_info& atom,
      DMFT::input_info& in,
      const bool hybrid_func,
      const double hyb_xc_coeff,
      const int hyf_dc_mode)
  {
    debug::codestamp("double_counting::cal_double_counting");

    if(type == "arbitrary")
    {
      std::cerr << "Arbitrary double counting is not implemented yet" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if(type != "fll" && type != "nominal")
    {
      std::cerr << "Unsupported double-counting type" << std::endl;
      std::exit(EXIT_FAILURE);
    }

    const bool is_nominal = (type == "nominal");
    const bool use_screened_w = hybrid_func && (hyf_dc_mode == 3 || hyf_dc_mode == 4);
    if(use_screened_w && SOC)
    {
      std::cerr << "Screened-W double counting does not support SOC" << std::endl;
      std::exit(EXIT_FAILURE);
    }

    GLV::ofs_running << "\n=============Double counting("
                     << (is_nominal ? "nominal" : "FLL")
                     << ")============" << std::endl;

    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const std::complex<double> zero(0.0, 0.0);
    const std::vector<std::vector<std::vector<double>>>& local_occ = atom.occ_num_m();
    const std::vector<std::vector<DFT_plus_DMFT::Matrix>>& local_occ_mat = atom.occ_mat_m();

    if(this->V_dc.empty()) this->V_dc.resize(ineq_num);

    std::vector<double> shell_averU(ineq_num, 0.0);
    std::vector<double> shell_averJ(ineq_num, 0.0);
    std::vector<bool> active_w_shell(ineq_num, false);
    int n_active_w = 0;

    for(int ineq = 0; ineq < ineq_num; ++ineq)
    {
      compute_shell_dc_uj(ineq, atom, in, shell_averU[ineq], shell_averJ[ineq]);
      if(use_screened_w)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const bool is_corr = (std::abs(shell_averU[ineq]) > 1.0e-12 ||
                              std::abs(shell_averJ[ineq]) > 1.0e-12 ||
                              screened_w_dc::has_per_impurity_w_file(in.get().hyf_w_file, ineq, iatom));
        active_w_shell[ineq] = is_corr;
        if(is_corr) ++n_active_w;
      }
    }

    if(use_screened_w && n_active_w == 0)
    {
      std::cerr << "Screened-W double counting found no correlated impurity shell" << std::endl;
      std::exit(EXIT_FAILURE);
    }

    const double nominal_nf = in.get().nf;
    const double nominal_nf_sigma = 0.5 * nominal_nf;

    for(int ineq = 0; ineq < ineq_num; ++ineq)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot = norb_sub[iatom];
      const int angular_L = atom.L(iatom);
      const double averU = shell_averU[ineq];
      const double averJ = shell_averJ[ineq];

      int nspin_tmp = nspin;
      if(SOC) nspin_tmp = 4;

      if(this->V_dc[ineq].empty()) this->V_dc[ineq].resize(nspin_tmp);

      screened_w_dc::ScreenedWTensor w_tensor;
      std::string w_path;
      if(use_screened_w && active_w_shell[ineq])
      {
        try
        {
          w_path = screened_w_dc::resolve_w_file_path(in.get().hyf_w_file, ineq, iatom, n_active_w);
          w_tensor = screened_w_dc::read_w_tensor(w_path, m_tot);
        }
        catch(const std::exception& err)
        {
          std::cerr << "Screened-W double counting: " << err.what() << std::endl;
          std::exit(EXIT_FAILURE);
        }
      }

      for(int is = 0; is < nspin_tmp; ++is)
      {
        if(this->V_dc[ineq][is].empty())
          this->V_dc[ineq][is].resize(m_tot * m_tot, zero);
        else
          std::fill(this->V_dc[ineq][is].begin(), this->V_dc[ineq][is].end(), zero);

        const double n_tot_dc  = is_nominal ? nominal_nf : (atom.occ_num(iatom, 0) + atom.occ_num(iatom, 1));
        const double n_spin_dc = is_nominal ? nominal_nf_sigma : atom.occ_num(iatom, is);
        const double base_dc   = averU * (n_tot_dc - 0.5) - averJ * (n_spin_dc - 0.5);

        if(hybrid_func)
        {
          if(hyf_dc_mode == 1)
          {
            // Jacob 2008 hybrid DC: base_dc + alpha * (U - J) * (0.5 - n_{m,sigma})
            for(int m = 0; m < m_tot; ++m)
            {
              const double dc_hf = (averU - averJ) * (0.5 - local_occ[iatom][is][m]);
              this->V_dc[ineq][is][m * m_tot + m] =
                  std::complex<double>(base_dc + hyb_xc_coeff * dc_hf, 0.0);
            }
          }
          else if(hyf_dc_mode == 2)
          {
            // Jacob + shell-resolved diagonal offsets for d and p shells
            double shell_shift_ev = 0.0;
            if(angular_L == 2) shell_shift_ev = in.get().hyf_dc_shift_d;
            else if(angular_L == 1) shell_shift_ev = in.get().hyf_dc_shift_p;
            const double shell_shift = shell_shift_ev / GLC::Hartree_to_eV;

            GLV::ofs_running << "  jacob_dp shell shift (impurity " << ineq
                             << ", spin " << is << ", l=" << angular_L << ") = "
                             << std::fixed << std::setprecision(6)
                             << shell_shift_ev << " eV" << std::endl;

            for(int m = 0; m < m_tot; ++m)
            {
              const double dc_hf = (averU - averJ) * (0.5 - local_occ[iatom][is][m]);
              this->V_dc[ineq][is][m * m_tot + m] =
                  std::complex<double>(base_dc + hyb_xc_coeff * dc_hf + shell_shift, 0.0);
            }
          }
          else if(hyf_dc_mode == 3 || hyf_dc_mode == 4)
          {
            if(!active_w_shell[ineq])
            {
              for(int m = 0; m < m_tot; ++m)
                this->V_dc[ineq][is][m * m_tot + m] = std::complex<double>(base_dc, 0.0);
            }
            else
            {
              DFT_plus_DMFT::Matrix n_occ = DFT_plus_DMFT::Matrix::Zero(m_tot, m_tot);
              if(iatom < static_cast<int>(local_occ_mat.size()) &&
                 is < static_cast<int>(local_occ_mat[iatom].size()) &&
                 local_occ_mat[iatom][is].rows() == m_tot &&
                 local_occ_mat[iatom][is].cols() == m_tot)
              {
                n_occ = local_occ_mat[iatom][is];
              }
              else
              {
                for(int m = 0; m < m_tot; ++m)
                  n_occ(m, m) = std::complex<double>(local_occ[iatom][is][m], 0.0);
              }

              screened_w_dc::ScreenedWResult w_res;
              try
              {
                w_res = screened_w_dc::evaluate_screened_w_dc(
                    w_tensor, n_occ, hyf_dc_mode == 4, atom.local_sym(), angular_L);
              }
              catch(const std::exception& err)
              {
                std::cerr << "Screened-W double counting: " << err.what() << std::endl;
                std::exit(EXIT_FAILURE);
              }

              for(int m = 0; m < m_tot; ++m)
              {
                this->V_dc[ineq][is][m * m_tot + m] =
                    std::complex<double>(base_dc, 0.0) + w_res.used_add_eV(m, m) / GLC::Hartree_to_eV;
              }

              GLV::ofs_running << "  Screened-W DC [impurity " << ineq
                               << ", spin " << is
                               << ", mode=" << screened_w_dc::mode_name(hyf_dc_mode)
                               << ", file=" << w_path << "]:"
                               << " U_sr=" << std::fixed << std::setprecision(6) << w_tensor.u_sr_eV << " eV"
                               << " J_sr=" << w_tensor.j_sr_eV << " eV"
                               << " alpha_W=" << w_tensor.alpha
                               << " g_sr=" << w_res.g_eV << " eV"
                               << std::scientific << std::setprecision(3)
                               << " max|n-n_ref|=" << w_res.archive_n_diff
                               << " raw_offdiag_fro=" << w_res.offdiag_fro_eV << " eV"
                               << " herm_err=" << w_res.herm_err_eV << " eV"
                               << std::defaultfloat << std::endl;
            }
          }
          else
          {
            std::cerr << "Unsupported hyf_dc_mode" << std::endl;
            std::exit(EXIT_FAILURE);
          }
        }
        else
        {
          for(int m = 0; m < m_tot; ++m)
            this->V_dc[ineq][is][m * m_tot + m] = std::complex<double>(base_dc, 0.0);
        }

        GLV::ofs_running << "===========impurity:" << ineq << " spin:" << is << "========\n";
        for(int m = 0; m < m_tot; ++m)
          GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6)
                           << GLC::Hartree_to_eV * this->V_dc[ineq][is][m * m_tot + m].real();
        GLV::ofs_running << std::endl;

        if(in.get().interaction_type == "slater_condon")
        {
          GLV::ofs_running << "DC parameters: U_DC=" << averU * GLC::Hartree_to_eV
                           << " eV J_DC=" << averJ * GLC::Hartree_to_eV << " eV N_DC="
                           << n_tot_dc << " N_DC_spin=" << n_spin_dc << '\n';
        }
      }
    }
    return;
  }
}
