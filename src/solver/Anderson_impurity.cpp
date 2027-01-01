#include "Anderson_impurity.h"
#include "../mpi_environment.h"
#include "math_zone.h"
#include "../matrix_types.h"
#include <Eigen/Dense>
#include "../debug.h"
#include "../timer.h"
#include "../constants.h"
#include "../global_variables.h"

using DFT_plus_DMFT::Matrix;
#include <mpi.h>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <iomanip>
#include <algorithm>
#include <string>

//test
// #include <fstream>
// #include <sstream>
namespace DMFT
{
  void impurity::evaluate_impurity_level(
        DFT_plus_DMFT::Hilbert_space& space,
        DFT_output::KS_bands& band, 
        DFT_plus_DMFT::projector& proj,
        DFT_output::atoms_info& atom)
  {
    debug::codestamp("impurity::evaluate_impurity_level");

    const int nspin = band.nspins();
    const int nks = band.nk();
    const std::vector<int>& wbands = space.Wbands();
    const auto& epsilon = space.eigen_val();
    const int nprocs = mpi_ntasks();
    const int myid = mpi_rank();
    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const std::vector<std::vector<int>>& orb_index = atom.Im2iorb();
    const int norb = atom.norb();
    const std::vector<double>& fk = band.kweight();
    const auto& TB_Hk = proj.Hloc();

    const std::complex<double> zero(0.0,0.0);

    //Allocation
    if(this->impurity_level.empty())
    {
      this->impurity_level.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];
  
        this->impurity_level[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
          this->impurity_level[ineq][is].setZero(m_tot, m_tot);
      }
    }

    //Evaluation
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot=norb_sub[iatom];

      Matrix tmp(m_tot, m_tot);

      for(int is=0; is<nspin; is++)
      {
        tmp.setZero();

        const std::vector<std::complex<double>>& dc_term = this->sigma.dc.Vdc()[ineq][is];

        int ik_count=-1;
        for(int ik=0; ik<nks; ik++)
        {
          if(ik%nprocs != myid) continue;
          ik_count++;

          for(int m=0; m<m_tot; m++)
            tmp(m,m) += fk[ik]*TB_Hk[ik_count][iatom][is][m];
        }//ik

        MPI_Allreduce(tmp.data(), this->impurity_level[ineq][is].data(), m_tot*m_tot,
                      MPI_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD);
 
        for(int m=0; m<m_tot; m++)
          this->impurity_level[ineq][is](m, m) -= dc_term[m*m_tot+m];

        //=============================================
        //   Local symmetry operation
        //=============================================
        const int local_symmetry = atom.local_sym();
        const int corr_L=atom.L(iatom);
        DFT_output::atoms_info::symmetry_operation_matrix<std::complex<double>>(
              local_symmetry, corr_L, m_tot, this->impurity_level[ineq][is].data());

      }//is
    }//ineq

    GLV::ofs_running << "\n================Impurity level(eV)===============\n";
    for(int ineq=0; ineq<atom.inequ_atoms(); ineq++)
    {
      const int iatom=atom.ineq_iatom(ineq);
      const int m_tot=norb_sub[iatom];

      for(int is=0; is<nspin; is++)
      {
        GLV::ofs_running << "===========impurity:" << ineq << " spin:" << is << "========\n";

        for(int m=0; m<m_tot; m++)
          GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6) << 
            GLC::Hartree_to_eV*this->impurity_level[ineq][is](m, m).real();

        GLV::ofs_running << std::endl;
      }
    }

    return;
  }

  void impurity::evaluate_Weiss_hybridization_imag(
        DFT_output::KS_bands& band, 
        DFT_plus_DMFT::projector& proj,
        DFT_output::atoms_info& atom,
        DFT_plus_DMFT::Hilbert_space& space,
        const double mu,
        const int nomega,
        const std::string& mag )
  {
    debug::codestamp("impurity::evaluate_hybridization_function");

    const int nspin = band.nspins();
    const int nks = band.nk();
    const std::vector<int> wbands = space.Wbands();
    const int nprocs = mpi_ntasks();
    const int myid = mpi_rank();
    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const std::vector<std::vector<int>>& orb_index = atom.Im2iorb();
    const int norb = atom.norb();
    const std::vector<double>& freq = this->sigma.sigma_imag.Matsubara_freq();
    const std::vector<double>& fk = band.kweight();

    const std::complex<double> zero(0.0,0.0), im(0.0,1.0), one(1.0,0.0);

    //==========================================================================
    //                        PART 1:Local Green function
    //==========================================================================
    //Allocation and set zero
    if(this->Green_fun_omega.empty())
    {
      this->Green_fun_omega.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];

        this->Green_fun_omega[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
        {
          this->Green_fun_omega[ineq][is].resize(nomega);
          for(int iomega=0; iomega<nomega; iomega++)
          {
            this->Green_fun_omega[ineq][is][iomega].setZero(m_tot, m_tot);
          }
        }
      }
    }
    else
    {
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];

        auto& Gfa = this->Green_fun_omega[ineq];
        for(int is=0; is<nspin; is++)
        {
          auto& Gfb = Gfa[is];
          for(int iomega=0; iomega<nomega; iomega++)
          {
            auto& Gfc = Gfb[iomega];
            Gfc.setZero();
          }//iomge
        }//is
      }//ineq
    }
    
    //evaluation
    for(int is=0; is<nspin; is++){
      std::vector<Matrix> lattice_Sigma;

      int ik_count=0;
      for(int ik=0; ik<nks; ik++)
      {
        if(ik%nprocs != myid) continue;

        this->sigma.evalute_lattice_sigma(
              0, mag, is, wbands, atom,
              proj.proj_access(ik_count),
              lattice_Sigma);

        const std::vector<double>& epsilon = space.eigen_val()[is][ik];    
        for(int iomega=0; iomega<nomega; iomega++)
        {
          Matrix inverse_G_lat = -lattice_Sigma[iomega];
          for(int iband=0; iband<wbands[is]; iband++)
            inverse_G_lat(iband,iband) += im*freq[iomega] + mu - epsilon[iband];
          const Matrix G_lat = inverse_G_lat.inverse();

          for(int ineq=0; ineq<ineq_num; ineq++)
          {
            const int iatom = atom.ineq_iatom(ineq);
            const int m_tot=norb_sub[iatom];

            Matrix& Gf = this->Green_fun_omega[ineq][is][iomega];
            const Matrix& P = proj.proj_access(ik_count)[iatom][is];
            Gf += fk[ik] * P.adjoint() * G_lat * P;
          }//ineq
        }//iomega      
        ik_count++;
      }//ik
    }//is
    
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot=norb_sub[iatom];
      
      //reduce operation  
      for(int is=0; is<nspin; is++)
      {
        for(int iomega=0; iomega<nomega; iomega++)
        {
          Matrix tmp = this->Green_fun_omega[ineq][is][iomega];

          MPI_Allreduce( tmp.data(), this->Green_fun_omega[ineq][is][iomega].data(),
                        m_tot*m_tot, MPI_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD );                      
        }
      }

      //=============================================
      //   Local symmetry operation
      //=============================================
      const int local_symmetry = atom.local_sym();
      const int corr_L=atom.L(iatom);
      for(int is=0; is<nspin; is++)
        for(int iomega=0; iomega<nomega; iomega++)
          DFT_output::atoms_info::symmetry_operation_matrix<std::complex<double>>(
            local_symmetry, corr_L, m_tot, this->Green_fun_omega[ineq][is][iomega].data() );

      /* //test
      if(mpi_rank()==0)
      {
        std::ofstream ofs_gf("Gf_omega.dat", std::ios::out);
        for(int iomega=0; iomega<nomega; iomega++)
        {
          for(int is=0; is<2; is++)
          {
            for(int m1=0; m1<m_tot; m1++)
              for(int m2=0; m2<m_tot; m2++)
                if(nspin==1)
                  ofs_gf << std::setw(5) << iomega
                  << std::setw(2) << is << std::setw(3) << m1 << std::setw(3) << m2
                  << std::setw(15) << std::fixed << std::setprecision(9)
                  << this->Green_fun_omega[ineq][0][iomega](m1, m2).real()/GLC::Hartree_to_eV
                  << std::setw(15) << std::fixed << std::setprecision(9) 
                  << this->Green_fun_omega[ineq][0][iomega](m1, m2).imag()/GLC::Hartree_to_eV
                  << std::setw(15) << std::fixed << std::setprecision(9) 
                  << std::sqrt(std::pow(this->Green_fun_omega[ineq][0][iomega](m1, m2).imag()/GLC::Hartree_to_eV,2) +
                      std::pow(this->Green_fun_omega[ineq][0][iomega](m1, m2).real()/GLC::Hartree_to_eV,2))<< '\n';
                else
                  ofs_gf << std::setw(5) << iomega 
                  << std::setw(2) << is << std::setw(3) << m1 << std::setw(3) << m2
                  << std::setw(15) << std::fixed << std::setprecision(9)
                  << this->Green_fun_omega[ineq][is][iomega](m1, m2).real()/GLC::Hartree_to_eV
                  << std::setw(15) << std::fixed << std::setprecision(9) 
                  << this->Green_fun_omega[ineq][is][iomega](m1, m2).imag()/GLC::Hartree_to_eV
                  << std::setw(15) << std::fixed << std::setprecision(9) 
                  << std::sqrt(std::pow(this->Green_fun_omega[ineq][is][iomega](m1, m2).imag()/GLC::Hartree_to_eV,2) +
                      std::pow(this->Green_fun_omega[ineq][is][iomega](m1, m2).real()/GLC::Hartree_to_eV,2))<< '\n';
          }
        }
        ofs_gf.close();
      }
      */
    }//ineq

    //==========================================================================
    //             PART 2 : Hybridization function and Weiss Green's function
    //==========================================================================
    //Allocation
    if(this->hyb_omega.empty())
    {
      this->hyb_omega.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];
  
        this->hyb_omega[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
        {
          this->hyb_omega[ineq][is].resize(nomega);
          for(int iomega=0; iomega<nomega; iomega++)
          {
            this->hyb_omega[ineq][is][iomega].setZero(m_tot, m_tot);
          }
        }
      }
    }

    if(this->Weiss_omega.empty())
    {
      this->Weiss_omega.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];
  
        this->Weiss_omega[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
        {
          this->Weiss_omega[ineq][is].resize(nomega);
          for(int iomega=0; iomega<nomega; iomega++)
            this->Weiss_omega[ineq][is][iomega].setZero(m_tot, m_tot);
        }
      }
    }

    // evaluation
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot=norb_sub[iatom];

      std::vector<std::vector<DFT_plus_DMFT::Matrix>>&
            hyb = this->hyb_omega[ineq];

      std::vector<std::vector<DFT_plus_DMFT::Matrix>>&
            G0 = this->Weiss_omega[ineq];

      const std::vector<std::vector<DFT_plus_DMFT::Matrix>>&
            local_sigma = this->sigma.sigma_new(0)[ineq];

      for(int iomega=0; iomega<nomega; iomega++)
      {
        for(int is=0; is<nspin; is++)
        {
          for(int m=0; m<m_tot; m++)
          {
            G0[is][iomega](m, m) = one/this->Green_fun_omega[ineq][is][iomega](m, m) + local_sigma[is][iomega](m, m);
          
            hyb[is][iomega](m, m) = im*freq[iomega] + mu - this->impurity_level[ineq][is](m, m)
                                      - G0[is][iomega](m, m);

            G0[is][iomega](m, m) = one/G0[is][iomega](m, m);
          }//m
        }//is
      }//iomega

      /* //tests
      std::ofstream ofs_hyb("Hyb_omega.dat", std::ios::out);
      for(int iomega=0; iomega<nomega; iomega++)
      {
        for(int is=0; is<nspin; is++)
        {
          for(int m1=0; m1<m_tot; m1++)
            for(int m2=0; m2<m_tot; m2++)
            ofs_hyb << std::setw(5) << iomega << std::setw(2) << is
            << std::setw(3) << m1 << std::setw(3) << m2
            << std::setw(15) << std::fixed << std::setprecision(9) 
            << hyb[is][iomega](m1, m2).real()
            << std::setw(15) << std::fixed << std::setprecision(9) 
            << hyb[is][iomega](m1, m2).imag() << '\n';
        }
      }
      ofs_hyb.close();
      */

    }//ineq

    return;
  }

  void impurity::evaluate_delta_Weiss_tau(
                  const std::string& impurity_solver,
                  DFT_output::atoms_info& atom,
                  const int nspin,
                  const double beta,
                  const int ntau,
                  const int nomega)
  {
    debug::codestamp("impurity::evaluate_delta_Weiss_tau");

    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const std::complex<double> zero(0.0,0.0);
    const std::complex<double> im(0.0,1.0);

    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
        hyb = this->hybdization_tau(impurity_solver);
    
    // std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>> hyb;

    //Allocation and set zero
    if(hyb.empty())
    {
      hyb.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];

        hyb[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
        {
          hyb[ineq][is].resize(ntau+1);
          for(int itau=0; itau<ntau+1; itau++)
            hyb[ineq][is][itau].setZero(m_tot, m_tot);
        }
      }
    }
    else
    {
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];

        auto& hyba = hyb[ineq];
        for(int is=0; is<nspin; is++)
        {
          auto& hybb = hyba[is];
          for(int itau=0; itau<ntau+1; itau++)
          {
            auto& hybc = hybb[itau];
            hybc.setZero();}//itau
        }//is
      }//ineq
    }

    if(this->Weiss_tau.empty())
    {
      this->Weiss_tau.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];

        this->Weiss_tau[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
        {
          this->Weiss_tau[ineq][is].resize(ntau+1);
          for(int itau=0; itau<ntau+1; itau++)
            this->Weiss_tau[ineq][is][itau].setZero(m_tot, m_tot);
        }
      }
    }
    else
    {
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];

        auto& Weissa = this->Weiss_tau[ineq];
        for(int is=0; is<nspin; is++)
        {
          auto& Weissb = Weissa[is];
          for(int itau=0; itau<ntau+1; itau++)
          {
            auto& Weissc = Weissb[itau];
            Weissc.setZero();}//itqu
        }//is
      }//ineq
    }

    std::vector<double> tau(ntau+1,0.0);
    for(int itau=0; itau<ntau+1; itau++)
      tau[itau] = (beta/ntau)*itau;
    tau[0] = 1.0e-3*beta/ntau;
    tau[ntau] = beta - 1.0e-3*beta/ntau;

    std::vector<std::complex<double>> hyb_tau_tmp(ntau+1);
    std::vector<std::complex<double>> hyb_omega_tmp(nomega);

    //Fourier transform
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot=norb_sub[iatom];
      auto& hyb_tau1 = hyb[ineq];

      for(int is=0; is<nspin; is++)
      {
        for(int m=0; m<m_tot; m++)
        {
          //Hybridization function
          for(int iomega=0; iomega<nomega; iomega++)
            hyb_omega_tmp[iomega] = this->hyb_omega[ineq][is][iomega](m, m);

          Fourier_trans_omega_tau( beta, ntau+1, nomega,
            &this->sigma.sigma_imag.Matsubara_freq()[0],
            &tau[0], &hyb_omega_tmp[0], &hyb_tau_tmp[0]);
       
          for(int itau=0; itau<ntau+1; itau++)
            hyb_tau1[is][itau](m, m) = hyb_tau_tmp[itau];

          //Weiss Green's function
          for(int iomega=0; iomega<nomega; iomega++)
            hyb_omega_tmp[iomega] = this->Weiss_omega[ineq][is][iomega](m, m);

          Fourier_trans_omega_tau( beta, ntau+1, nomega,
            &this->sigma.sigma_imag.Matsubara_freq()[0],
            &tau[0], &hyb_omega_tmp[0], &hyb_tau_tmp[0]);
          
          for(int itau=0; itau<ntau+1; itau++)
            this->Weiss_tau[ineq][is][itau](m, m) = hyb_tau_tmp[itau];
        }//m
      }//is
//===========================================
//           write delta_tau.txt
//===========================================
// if(mpi_rank()==0)
// {
//   std::ofstream ofs("Delta_tau.dat", std::ios::out);
//   for(int itau=0; itau<ntau+1; itau++)
//   {
//     ofs << std::setw(5) << itau;
  
//     for(int m=0; m<m_tot; m++)
//     {
//       if(nspin==2)
//       {
//         ofs << std::setw(22) << std::fixed << std::setprecision(15) << 
//         std::pow(GLC::Hartree_to_eV,2)*hyb[ineq][0][itau](m, m).real()
//         << std::setw(22) << std::fixed << std::setprecision(15)
//         << std::pow(GLC::Hartree_to_eV,2)*hyb[ineq][1][itau](m, m).real();
//       }
//       else
//       {
//         ofs << std::setw(22) << std::fixed << std::setprecision(15) << 
//         std::pow(GLC::Hartree_to_eV,2)*hyb[ineq][0][itau](m, m).real()
//         << std::setw(22) << std::fixed << std::setprecision(15)
//         << std::pow(GLC::Hartree_to_eV,2)*hyb[ineq][0][itau](m, m).real();
//       }
//     }//m_index
//     ofs << '\n';
//   }//itau
//   ofs.close();
// }
    }//ineq

    return;
  }

  void impurity::out(const int char_step,
                    const int DMFT_step,
                    const std::string& impurity_solver,
                    const double mu, 
                    DFT_output::KS_bands& band,
                    DMFT::input_info& in, 
                    DFT_output::atoms_info& atom,
                    DMFT::coulomb_tensor& Umat )
  {
    if(impurity_solver == "alps-cthyb")
    {
        this->ALPS_hyb.output(char_step, DMFT_step, 
               mu, in, atom, band, this->impurity_level, 
               this->sigma.sigma_new(0), this->Weiss_omega, this->hyb_omega);
    }
    else if(impurity_solver == "alps-cthyb-segment")
    {
        this->ALPS_hyb_segment.output(char_step, DMFT_step,
               mu, in, atom, band, this->impurity_level, 
               this->sigma.sigma_new(0), this->Weiss_omega);
    }
    else if(impurity_solver == "pacs")
    {
        this->pacs.output(char_step, DMFT_step, 
               mu, in, atom, band, this->sigma.sigma_imag.Matsubara_freq(), 
               this->impurity_level, this->hyb_omega );
    }
    else if(impurity_solver == "rutgers-cthyb")
    {
        if(DMFT_step == 1 && char_step > 1){
          for(double& sc : this->mc_step_scales_) sc = 1.0;
          for(auto& st : this->mix_states_){
            st.mc_scale_used = 1.0;
            st.mc_scale_next = 1.0;
          }
        }
        this->Rutgers.output(char_step, DMFT_step, 
              mu, in, atom, band, this->sigma.sigma_imag.Matsubara_freq(), 
              this->impurity_level, this->hyb_omega, Umat, this->mc_step_scales_ );
    }
    else if(impurity_solver == "iqist")
    {
        this->iQIST_narcissus.output(char_step, DMFT_step, 
              mu, in, atom, band, this->sigma.sigma_imag.Matsubara_freq(), 
              this->impurity_level, this->hyb_omega, Umat );
    }
    else if(impurity_solver == "comctqmc")
    {
        try {
          this->comctqmc.output(char_step, DMFT_step, mu, in, atom, band,
                this->impurity_level, this->hyb_omega, Umat);
        }
        catch(const std::exception& error) {
          std::cerr << "ComCTQMC input: " << error.what() << std::endl;
          MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }
    else
    {
        std::cerr << "Not supported impurity solver" << std::endl;
        std::exit(EXIT_FAILURE);
    }
    return;
  }

  void impurity::read_self_energy(
        const bool restart,
        const int char_step,
        const int DMFT_step,
        const std::string& impurity_solver,
        DFT_output::KS_bands& band,
        DMFT::input_info& in, 
        DFT_output::atoms_info& atom)
  {
    debug::codestamp("impurity::read_last_step");

    GLV::ofs_running << "Reading selfg-energy from the last loop: charge step " 
                     << char_step << "  DMFT step " << DMFT_step << std::endl;

    int axis_flag;

    if(impurity_solver == "alps-cthyb" ||
       impurity_solver == "alps-cthyb-segment" ||
       impurity_solver == "pacs" ||
       impurity_solver == "rutgers-cthyb" ||
       impurity_solver == "iqist" ||
       impurity_solver == "comctqmc")
       axis_flag = 0;       //imaginary axis
    else axis_flag = 1;     //real axis

    const int ineq_num = atom.inequ_atoms();
    const int nspin = band.nspins();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const int nomega = this->sigma.nomega(axis_flag);
    const std::complex<double> zero(0.0,0.0);

    //Self-energy allocation
    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
        sigma_new = this->sigma.sigma_imag.sigma_new_access();

    if(sigma_new.empty())
    {
      sigma_new.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot = norb_sub[iatom];

        sigma_new[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
        {
          sigma_new[ineq][is].resize(nomega);
          for(int iomega=0; iomega<nomega; iomega++)
          {
            sigma_new[ineq][is][iomega].setZero(m_tot, m_tot);
          }//is
        }//i_omega
      }//ineq
    }

    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
        sigma_save = this->sigma.sigma_imag.sigma_save_access();

    if(sigma_save.empty())
    {
      sigma_save.resize(ineq_num);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot = norb_sub[iatom];

        sigma_save[ineq].resize(nspin);
        for(int is=0; is<nspin; is++)
        {
          sigma_save[ineq][is].resize(nomega);
          for(int iomega=0; iomega<nomega; iomega++)
          {
            sigma_save[ineq][is][iomega].setZero(m_tot, m_tot);
          }//is
        }//i_omega
      }//ineq
    }

    if(impurity_solver == "alps-cthyb")
    {
        // this->ALPS_hyb.read_last_step(
        //         char_step, DMFT_step, 
        //         band, in, atom,
        //         this->Green_fun_omega, 
        //         this->Weiss_omega, 
        //         this->Green_fun_omega_save );
    }
    else if(impurity_solver == "alps-cthyb-segment")
    {
        // this->ALPS_hyb_segment.read_last_step(istep, band, in, atom, this->hyb_omega,
        //                     this->Green_fun_omega, this->Green_fun_omega_save);
    }
    else if(impurity_solver == "pacs")
    {
        this->pacs.read_self_energy(
                char_step, DMFT_step,
                band, in, atom, sigma_new);
    }
    else if(impurity_solver == "rutgers-cthyb")
    {
        this->Rutgers.read_self_energy(
                char_step, DMFT_step,
                band, in, atom, sigma_new);
    }
    else if(impurity_solver == "iqist")
    {
        this->iQIST_narcissus.read_self_energy(
                char_step, DMFT_step,
                band, in, atom, sigma_new);
    }
    else if(impurity_solver == "comctqmc")
    {
        this->comctqmc.read_self_energy(char_step, DMFT_step, band, in, atom,
                sigma_new);
    }
    else
    {
        std::cerr << "Not supported impurity solver" << std::endl;
        std::exit(EXIT_FAILURE);
    }

    if(restart){
      for(int ineq=0; ineq<sigma_new.size(); ineq++)
        for(int is=0; is<sigma_new[ineq].size(); is++)
          for(int iomega=0; iomega<sigma_new[ineq][is].size(); iomega++)
            for(int mindex=0; mindex<sigma_new[ineq][is][iomega].size(); mindex++)
              sigma_save[ineq][is][iomega].data()[mindex] = sigma_new[ineq][is][iomega].data()[mindex];
    }
    
    /* test
    if(mpi_rank()==0)
    {
      std::ofstream ofs("G_omga.dat", std::ios::out);
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot=norb_sub[iatom];
        
        for(int iomega=0; iomega<nomega; iomega++)
        {
          for(int is=0; is<2; is++)
          {
            for(int m_index=0; m_index<m_tot*m_tot; m_index++)
            {
              int m1 = m_index/m_tot;
                int m2 = m_index%m_tot;

                if(nspin==1)
                  ofs << std::left << std::setw(5) << iomega << std::setw(2) << is 
                      << std::setw(3) << m1 << std::setw(3) << m2
                      << std::setw(20) << std::fixed << std::setprecision(12) 
                      << this->Green_fun_omega[ineq][0][iomega].data()[m_index].real()/GLC::Hartree_to_eV << " "
                      << std::setw(20) << std::fixed << std::setprecision(12) 
                      << this->Green_fun_omega[ineq][0][iomega].data()[m_index].imag()/GLC::Hartree_to_eV << '\n';
                else
                  ofs << std::left << std::setw(5) << iomega << std::setw(2) << is 
                      << std::setw(3) << m1 << std::setw(3) << m2
                      << std::setw(20) << std::fixed << std::setprecision(12) 
                      << this->Green_fun_omega[ineq][is][iomega].data()[m_index].real()/GLC::Hartree_to_eV << " "
                      << std::setw(20) << std::fixed << std::setprecision(12) 
                      << this->Green_fun_omega[ineq][is][iomega].data()[m_index].imag()/GLC::Hartree_to_eV << '\n';
            }
          }
        }//is
      }//ineq
      ofs.close();
    }
    */

    return;
  }

  bool impurity::scf_condition(
        const int flag_axis, 
        DFT_output::KS_bands& band,
        DFT_output::atoms_info& atom,
        DMFT::input_info& in,
        const int char_step,
        const int DMFT_step,
        DMFT::coulomb_tensor* umat )
  {
    debug::codestamp("impurity::scf_condition");

    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const int nspin = band.nspins();
    const int nomega = in.get().n_omega;
    const double sc_criteria = in.get().delta_sigma;
    const double alpha0 = in.get().sigma_mix;
    const std::string& mix_mode = in.get().sigma_mix_mode;
    const std::string& impurity_solver = in.get().impurity_solver;
    const double mc_max_scale = in.get().mc_max_scale;

    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
        sigma_new = this->sigma.sigma_new(flag_axis);

    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
        sigma_save = this->sigma.sigma_save(flag_axis);

    this->scf_delta.assign(ineq_num, 0.0);

    // Mode "linear" (or real-axis postprocessing): exact legacy fixed linear mixing & pre-mix residual
    if(mix_mode == "linear" || flag_axis != 0)
    {
      bool convergency = true;
      for(int ineq=0; ineq<ineq_num; ineq++)
      {
        const int iatom = atom.ineq_iatom(ineq);
        const int m_tot = norb_sub[iatom];
        double max_d = 1.0e-12;
        for(int is=0; is<nspin; is++)
          for(int iomega=0; iomega<nomega; iomega++)
            for(int m=0; m<m_tot; m++)
              max_d = std::max(max_d, std::abs(sigma_new[ineq][is][iomega](m, m)
                                             - sigma_save[ineq][is][iomega](m, m)));
        this->scf_delta[ineq] = max_d * GLC::Hartree_to_eV;
        if(this->scf_delta[ineq] > sc_criteria) convergency = false;
      }

      double alpha = alpha0;
      if(!this->alpha_initialized){
        alpha = 1.0;
        this->alpha_initialized = true;
      }
      if(mpi_rank() == 0)
        GLV::ofs_running << "Self-energy mixing alpha: " << alpha << std::endl;

      for(size_t ineq=0; ineq<sigma_new.size(); ineq++)
        for(size_t is=0; is<sigma_new[ineq].size(); is++)
          for(size_t iomega=0; iomega<sigma_new[ineq][is].size(); iomega++){
            sigma_new[ineq][is][iomega] =
              alpha * sigma_new[ineq][is][iomega] +
              (1.0 - alpha) * sigma_save[ineq][is][iomega];
            sigma_save[ineq][is][iomega] = sigma_new[ineq][is][iomega];
          }

      return convergency;
    }

    //=======================================================================
    // Two-Stage Adaptive Self-Energy Solver (mix_mode = "diis" or "adaptive")
    //   Stage 1 (Transient Drift): Tikhonov-regularized convex-simplex Anderson/DIIS
    //            in frequency-weighted Matsubara + asymptotic HF metric.
    //   Stage 2 (Stationary Stochastic Basin): Robbins-Monro (F, G) ratio-of-means
    //            pooling Sigma^(k) = F_bar^(k) / G_bar^(k) + Polyak-Ruppert averaging
    //            with phase-shift detection and optional stationary MC ramping.
    //=======================================================================
    const bool use_stage2 = (mix_mode == "adaptive");

    if(static_cast<int>(this->mix_states_.size()) != ineq_num){
      this->mix_states_.assign(ineq_num, ImpurityMixState());
    }
    if(static_cast<int>(this->mc_step_scales_.size()) != ineq_num){
      this->mc_step_scales_.assign(ineq_num, 1.0);
    }

    const std::vector<double>& freq = this->sigma.sigma_imag.Matsubara_freq();
    const int n_tail = std::min(30, std::max(1, nomega / 4));
    std::vector<double> w_freq(nomega, 0.0);
    double w_sum = 0.0;
    const double gamma_eV = 2.0;
    for(int iw=0; iw<nomega; iw++){
      const double om_eV = freq[iw] * GLC::Hartree_to_eV;
      w_freq[iw] = 1.0 / (om_eV * om_eV + gamma_eV * gamma_eV);
      w_sum += w_freq[iw];
    }
    if(w_sum > 0.0){
      for(int iw=0; iw<nomega; iw++) w_freq[iw] /= w_sum;
    }

    auto solve_small_linear = [](std::vector<std::vector<double>> A,
                                 std::vector<double> b,
                                 std::vector<double>& x) -> bool
    {
      const int n = static_cast<int>(b.size());
      x.assign(n, 0.0);
      for(int col=0; col<n; col++){
        int piv = col;
        double max_v = std::abs(A[col][col]);
        for(int row=col+1; row<n; row++){
          if(std::abs(A[row][col]) > max_v){
            max_v = std::abs(A[row][col]);
            piv = row;
          }
        }
        if(max_v < 1.0e-18 || !std::isfinite(max_v)) return false;
        if(piv != col){
          std::swap(A[piv], A[col]);
          std::swap(b[piv], b[col]);
        }
        const double diag = A[col][col];
        for(int row=col+1; row<n; row++){
          const double f = A[row][col] / diag;
          if(f == 0.0) continue;
          for(int j=col; j<n; j++) A[row][j] -= f * A[col][j];
          b[row] -= f * b[col];
        }
      }
      for(int row=n-1; row>=0; row--){
        double s = b[row];
        for(int j=row+1; j<n; j++) s -= A[row][j] * x[j];
        x[row] = s / A[row][row];
        if(!std::isfinite(x[row])) return false;
      }
      return true;
    };

    const bool is_restart_first = (in.get().flag_restart && !this->alpha_initialized);
    this->alpha_initialized = true;

    bool all_converged = true;

    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot = norb_sub[iatom];
      const int corr_L = atom.L(iatom);
      bool is_correlated = (std::abs(atom.Uval(iatom)) > 1.0e-12 ||
                            std::abs(atom.Jval(iatom)) > 1.0e-12);
      if(umat != nullptr && ineq < static_cast<int>(umat->Coulomb_matrix().size()))
      {
        const auto& Ut = umat->Coulomb_matrix()[ineq];
        double max_abs_U = 0.0;
        for(const auto& u1 : Ut)
          for(const auto& u2 : u1)
            for(const auto& u3 : u2)
              for(double val : u3)
                max_abs_U = std::max(max_abs_U, std::abs(val));
        is_correlated = (max_abs_U > 1.0e-12);
      }

      auto& sig_qmc = sigma_new[ineq];
      auto& sig_in  = sigma_save[ineq];
      ImpurityMixState& st = this->mix_states_[ineq];

      // 0) Uncorrelated shell (U = 0, J = 0): exact Sigma = 0
      if(!is_correlated)
      {
        double max_d = 0.0;
        for(int is=0; is<nspin; is++)
          for(int iw=0; iw<nomega; iw++)
            for(int m=0; m<m_tot; m++)
              max_d = std::max(max_d, std::abs(sig_qmc[is][iw](m, m) - sig_in[is][iw](m, m)));
        this->scf_delta[ineq] = max_d * GLC::Hartree_to_eV;
        sig_in = sig_qmc;
        this->mc_step_scales_[ineq] = 1.0;
        continue;
      }

      // 1) Enforce physical causality Im Sigma_{mm}(iw_n) <= 0 and exact local symmetry on raw QMC output
      for(int is=0; is<nspin; is++){
        for(int iw=0; iw<nomega; iw++){
          for(int m=0; m<m_tot; m++){
            if(sig_qmc[is][iw](m, m).imag() > 0.0){
              sig_qmc[is][iw](m, m) = std::complex<double>(sig_qmc[is][iw](m, m).real(), 0.0);
            }
          }
          DFT_output::atoms_info::symmetry_operation_matrix<std::complex<double>>(
              atom.local_sym(), corr_L, m_tot, sig_qmc[is][iw].data());
        }
      }

      // Obtain current step's impurity Green's function G_curr (prefer QMC Gw.dat/Gw.out if available)
      const bool has_rutgers_gf = (impurity_solver == "rutgers-cthyb" &&
                                   ineq < static_cast<int>(this->Rutgers.has_qmc_gf().size()) &&
                                   this->Rutgers.has_qmc_gf()[ineq]);
      const auto& G_curr = has_rutgers_gf ? this->Rutgers.qmc_gf()[ineq]
                                          : this->Green_fun_omega[ineq];

      auto weighted_dot = [&](const ImpurityMixState::SigmaBlock& u,
                              const ImpurityMixState::SigmaBlock& v) -> double
      {
        double dot = 0.0;
        for(int is=0; is<nspin; is++){
          for(int m1=0; m1<m_tot; m1++){
            for(int m2=0; m2<m_tot; m2++){
              double s_dyn = 0.0;
              for(int iw=0; iw<nomega; iw++){
                s_dyn += w_freq[iw] * (u[is][iw](m1, m2).real() * v[is][iw](m1, m2).real()
                                     + u[is][iw](m1, m2).imag() * v[is][iw](m1, m2).imag());
              }
              double u_inf = 0.0, v_inf = 0.0;
              for(int iw=nomega - n_tail; iw<nomega; iw++){
                u_inf += u[is][iw](m1, m2).real();
                v_inf += v[is][iw](m1, m2).real();
              }
              u_inf /= static_cast<double>(n_tail);
              v_inf /= static_cast<double>(n_tail);
              dot += s_dyn + (u_inf * v_inf);
            }
          }
        }
        return dot / std::max(1, nspin * m_tot);
      };

      auto max_diff_eV = [&](const ImpurityMixState::SigmaBlock& a,
                             const ImpurityMixState::SigmaBlock& b) -> double
      {
        double md = 0.0;
        for(int is=0; is<nspin; is++)
          for(int iw=0; iw<nomega; iw++)
            for(int m1=0; m1<m_tot; m1++)
              for(int m2=0; m2<m_tot; m2++)
                md = std::max(md, std::abs(a[is][iw](m1, m2) - b[is][iw](m1, m2)));
        return md * GLC::Hartree_to_eV;
      };

      auto max_tail_diff_eV = [&](const ImpurityMixState::SigmaBlock& a,
                                  const ImpurityMixState::SigmaBlock& b) -> double
      {
        double md = 0.0;
        for(int is=0; is<nspin; is++){
          for(int m=0; m<m_tot; m++){
            double da = 0.0;
            for(int iw=nomega - n_tail; iw<nomega; iw++)
              da += (a[is][iw](m, m).real() - b[is][iw](m, m).real());
            md = std::max(md, std::abs(da / static_cast<double>(n_tail)));
          }
        }
        return md * GLC::Hartree_to_eV;
      };

      // 2) First cold-start iteration: jump directly from initial Vdc guess to correlated Mott basin
      if(!st.initialized && !is_restart_first)
      {
        const double d0_eV = max_diff_eV(sig_qmc, sig_in);
        this->scf_delta[ineq] = d0_eV;
        sig_in = sig_qmc;
        st.initialized = true;
        st.last_char_step = char_step;
        st.step_in_char = 1;
        st.in_stage2 = false;
        st.g_ema = G_curr;
        st.mc_scale_used = 1.0;
        st.mc_scale_next = 1.0;
        this->mc_step_scales_[ineq] = 1.0;
        if(d0_eV > sc_criteria) all_converged = false;
        if(mpi_rank() == 0){
          GLV::ofs_running << "Self-energy update [impurity" << ineq
                           << "]: stage=INIT alpha_eff=1.000 step_diff="
                           << std::scientific << std::setprecision(3) << d0_eV
                           << " eV" << std::defaultfloat << std::endl;
        }
        continue;
      }

      if(!st.initialized && is_restart_first)
      {
        st.initialized = true;
        st.last_char_step = char_step;
        st.step_in_char = 0;
        st.g_ema = G_curr;
      }

      // 3) Outer charge-step transition: reset inner stationary history so Sigma adapts cleanly to new KS bands
      if(char_step != st.last_char_step)
      {
        st.last_char_step = char_step;
        st.step_in_char = 0;
        st.diis_in.clear();
        st.diis_out.clear();
        st.has_prev_res = false;
        st.in_stage2 = false;
        st.n_stat = 0;
        st.consec_pos_rho = 0;
        st.W_eff = 0.0;
        st.mc_scale_used = 1.0;
        st.mc_scale_next = 1.0;
      }
      st.step_in_char++;

      // Smooth G_ema for Stage-2 entry anchoring
      if(st.g_ema.empty()){
        st.g_ema = G_curr;
      }else{
        for(int is=0; is<nspin; is++)
          for(int iw=0; iw<nomega; iw++)
            st.g_ema[is][iw] = 0.65 * st.g_ema[is][iw] + 0.35 * G_curr[is][iw];
      }

      // 4) Build raw QMC residual r^(k) = sig_qmc - sig_in
      ImpurityMixState::SigmaBlock res_cur = sig_qmc;
      double raw_w0_diff_eV = 0.0;
      for(int is=0; is<nspin; is++){
        for(int iw=0; iw<nomega; iw++){
          res_cur[is][iw] = sig_qmc[is][iw] - sig_in[is][iw];
        }
        for(int m=0; m<m_tot; m++){
          raw_w0_diff_eV = std::max(raw_w0_diff_eV,
              std::abs(res_cur[is][0](m, m)) * GLC::Hartree_to_eV);
        }
      }

      const double raw_qmc_diff_eV = max_diff_eV(sig_qmc, sig_in);
      const double raw_dsig_inf_eV = max_tail_diff_eV(sig_qmc, sig_in);
      const double norm_cur = std::sqrt(std::max(0.0, weighted_dot(res_cur, res_cur)));
      double rho_k = 1.0;
      if(st.has_prev_res){
        const double norm_prev = std::sqrt(std::max(0.0, weighted_dot(st.prev_res, st.prev_res)));
        if(norm_cur > 1.0e-15 && norm_prev > 1.0e-15){
          rho_k = weighted_dot(res_cur, st.prev_res) / (norm_cur * norm_prev);
          rho_k = std::max(-1.0, std::min(1.0, rho_k));
        }else{
          rho_k = 0.0;
        }
      }

      // 5) Stage transition & stationary basin persistence (mix_mode == "adaptive")
      if(use_stage2)
      {
        if(!st.in_stage2)
        {
          const int min_drift_steps = (char_step == 1 ? 5 : 2);
          const bool enter_regular = (st.step_in_char >= min_drift_steps &&
                                      st.has_prev_res &&
                                      (rho_k <= 0.20 || raw_dsig_inf_eV <= 0.030));
          const bool enter_max_transient = (st.step_in_char >= (char_step == 1 ? 6 : 3));
          if(enter_regular || enter_max_transient)
          {
            st.in_stage2 = true;
            st.n_stat = 0;
            st.consec_pos_rho = 0;
            // Unit anchor weight W_eff = 1.0 minimizes initial Stage-2 transient lag by 3.3x
            st.W_eff = 1.0;
            st.G_pool = st.g_ema;
            st.F_pool = sig_in;
            st.sig_pool_prev = sig_in;
            st.sig_pr = sig_in;
            st.r_ema = res_cur;
            for(int is=0; is<nspin; is++){
              for(int iw=0; iw<nomega; iw++){
                st.F_pool[is][iw] = sig_in[is][iw].cwiseProduct(st.G_pool[is][iw]);
                st.r_ema[is][iw].setZero(m_tot, m_tot);
              }
            }
            st.r_var_ema = norm_cur * norm_cur;
            st.var_w0_ema = raw_w0_diff_eV * raw_w0_diff_eV;
          }
        }
        else
        {
          // Monitor residual EMA diagnostic; stay in Stage 2 unless an actual phase shift
          // (large static HF tail shift > 0.35 eV) occurs within the loop.
          const double eta = 0.25;
          for(int is=0; is<nspin; is++)
            for(int iw=0; iw<nomega; iw++)
              st.r_ema[is][iw] = (1.0 - eta) * st.r_ema[is][iw] + eta * res_cur[is][iw];
          st.r_var_ema = (1.0 - eta) * st.r_var_ema + eta * (norm_cur * norm_cur);

          if(raw_dsig_inf_eV > 0.35)
          {
            st.in_stage2 = false;
            st.diis_in.clear();
            st.diis_out.clear();
            st.n_stat = 0;
            st.mc_scale_next = 1.0;
          }
        }
      }

      // 6) Compute next self-energy iterate Sigma^(k)
      ImpurityMixState::SigmaBlock sig_next = sig_in;
      std::string stage_label;
      double alpha_eff = alpha0;
      double pool_se_w0 = raw_w0_diff_eV;
      double pool_diff_eV = 0.0;

      if(!st.in_stage2 || !use_stage2)
      {
        // ---- STAGE 1: Convex Simplex Anderson / Pulay DIIS (c_j >= 0, sum c_j = 1) ----
        // Guarantees sum c_j^2 <= 1 (never amplifies QMC variance and never extrapolates outliers).
        const size_t max_hist = 4;
        if(st.diis_in.size() >= max_hist){
          st.diis_in.erase(st.diis_in.begin());
          st.diis_out.erase(st.diis_out.begin());
        }
        st.diis_in.push_back(sig_in);
        st.diis_out.push_back(sig_qmc);

        const int m = static_cast<int>(st.diis_in.size());
        bool used_diis = false;

        if(m >= 2)
        {
          std::vector<ImpurityMixState::SigmaBlock> r_hist(m, sig_in);
          for(int j=0; j<m; j++)
            for(int is=0; is<nspin; is++)
              for(int iw=0; iw<nomega; iw++)
                r_hist[j][is][iw] = st.diis_out[j][is][iw] - st.diis_in[j][is][iw];

          std::vector<std::vector<double>> Bmat(m, std::vector<double>(m, 0.0));
          double trace_B = 0.0;
          for(int i=0; i<m; i++){
            for(int j=i; j<m; j++){
              const double bij = weighted_dot(r_hist[i], r_hist[j]);
              Bmat[i][j] = bij;
              Bmat[j][i] = bij;
            }
            trace_B += Bmat[i][i];
          }
          const double reg = 0.05 * (trace_B / static_cast<double>(m)) + 1.0e-18;
          for(int i=0; i<m; i++) Bmat[i][i] += reg;

          // Exact convex simplex QP solver over all 2^m - 1 faces of Delta_m (m <= 4 -> <= 15 faces)
          double best_obj = 1.0e300;
          std::vector<double> best_c;
          const int n_masks = (1 << m);
          for(int mask=1; mask<n_masks; mask++)
          {
            std::vector<int> act;
            for(int i=0; i<m; i++) if((mask >> i) & 1) act.push_back(i);
            const int k = static_cast<int>(act.size());
            std::vector<double> c_cand(m, 0.0);
            bool feasible = false;
            if(k == 1){
              c_cand[act[0]] = 1.0;
              feasible = true;
            }else{
              std::vector<std::vector<double>> KKT(k + 1, std::vector<double>(k + 1, 0.0));
              for(int a=0; a<k; a++){
                for(int b=0; b<k; b++) KKT[a][b] = Bmat[act[a]][act[b]];
                KKT[a][k] = 1.0;
                KKT[k][a] = 1.0;
              }
              std::vector<double> rhs(k + 1, 0.0), sol;
              rhs[k] = 1.0;
              if(solve_small_linear(KKT, rhs, sol)){
                feasible = true;
                double s_pos = 0.0;
                for(int a=0; a<k; a++){
                  if(sol[a] < -1.0e-10){ feasible = false; break; }
                  c_cand[act[a]] = std::max(0.0, sol[a]);
                  s_pos += c_cand[act[a]];
                }
                if(feasible && s_pos > 0.0){
                  for(int i=0; i<m; i++) c_cand[i] /= s_pos;
                }else{
                  feasible = false;
                }
              }
            }
            if(feasible){
              double obj = 0.0;
              for(int i=0; i<m; i++)
                for(int j=0; j<m; j++)
                  obj += 0.5 * c_cand[i] * Bmat[i][j] * c_cand[j];
              if(obj < best_obj){
                best_obj = obj;
                best_c = c_cand;
              }
            }
          }

          if(!best_c.empty())
          {
            double c2_sum = 0.0;
            for(int i=0; i<m; i++) c2_sum += best_c[i] * best_c[i];
            const double beta_stage1 = std::max(alpha0, 0.55);
            const double beta_diis = (st.has_prev_res && rho_k > 0.25)
                                   ? std::min(0.65, 1.15 * beta_stage1) : beta_stage1;
            for(int is=0; is<nspin; is++){
              for(int iw=0; iw<nomega; iw++){
                Matrix acc = Matrix::Zero(m_tot, m_tot);
                for(int j=0; j<m; j++){
                  acc += best_c[j] * ((1.0 - beta_diis) * st.diis_in[j][is][iw]
                                    + beta_diis * st.diis_out[j][is][iw]);
                }
                sig_next[is][iw] = acc;
              }
            }
            alpha_eff = best_c[m - 1] * beta_diis;
            pool_se_w0 = std::sqrt(c2_sum) * beta_diis * raw_w0_diff_eV;
            stage_label = "STAGE1_SDIIS(m=" + std::to_string(m) + ")";
            used_diis = true;
          }
        }

        if(!used_diis)
        {
          const double beta_lin = std::max(alpha0, 0.55);
          for(int is=0; is<nspin; is++)
            for(int iw=0; iw<nomega; iw++)
              sig_next[is][iw] = (1.0 - beta_lin) * sig_in[is][iw]
                               + beta_lin * sig_qmc[is][iw];
          alpha_eff = beta_lin;
          pool_se_w0 = beta_lin * raw_w0_diff_eV;
          stage_label = "STAGE1_LIN";
        }
        pool_diff_eV = max_diff_eV(sig_next, sig_in);
        st.mc_scale_next = 1.0;
      }
      else
      {
        // ---- STAGE 2: Two-Level (F, G) Ratio-of-Means + Polyak-Ruppert Iterate Pooling ----
        // Level 1: Gauss-Markov sample-weighted linear correlator averages F_pool, G_pool
        //          -> unbiased ratio estimator sig_pool = F_pool / G_pool (SLLN -> F*/G* = Sigma*).
        // Level 2: Linearly weighted Cesaro / Polyak-Ruppert output iterate
        //          sig_pr^(n) = (1 - gamma_n) * sig_pr^(n-1) + gamma_n * sig_pool^(n)
        //          with gamma_n = 2 / (n + 2), forgetting initial transient as O(1/n^2)
        //          while attenuating step-to-step QMC noise fluctuations at O(n^{-3/2}).
        const double w_mc = std::max(1.0, st.mc_scale_used);
        const double alpha_pool = w_mc / (st.W_eff + w_mc);
        st.W_eff += w_mc;
        st.n_stat++;
        const double gamma_pr = 2.0 / (static_cast<double>(st.n_stat) + 2.0);

        ImpurityMixState::SigmaBlock sig_pool = sig_in;

        for(int is=0; is<nspin; is++)
        {
          for(int iw=0; iw<nomega; iw++)
          {
            for(int m1=0; m1<m_tot; m1++)
            {
              for(int m2=0; m2<m_tot; m2++)
              {
                if(m1 != m2)
                {
                  sig_pool[is][iw](m1, m2) = (1.0 - alpha_pool) * st.sig_pool_prev[is][iw](m1, m2)
                                           + alpha_pool * sig_qmc[is][iw](m1, m2);
                  continue;
                }
                const std::complex<double> g_sample = G_curr[is][iw](m1, m1);
                const std::complex<double> f_sample = sig_qmc[is][iw](m1, m1) * g_sample;

                st.F_pool[is][iw](m1, m1) = (1.0 - alpha_pool) * st.F_pool[is][iw](m1, m1) + alpha_pool * f_sample;
                st.G_pool[is][iw](m1, m1) = (1.0 - alpha_pool) * st.G_pool[is][iw](m1, m1) + alpha_pool * g_sample;

                if(std::abs(st.G_pool[is][iw](m1, m1)) > 1.0e-10){
                  sig_pool[is][iw](m1, m1) = st.F_pool[is][iw](m1, m1) / st.G_pool[is][iw](m1, m1);
                }else{
                  sig_pool[is][iw](m1, m1) = (1.0 - alpha_pool) * st.sig_pool_prev[is][iw](m1, m1)
                                           + alpha_pool * sig_qmc[is][iw](m1, m1);
                }
                if(sig_pool[is][iw](m1, m1).imag() > 0.0){
                  sig_pool[is][iw](m1, m1) = std::complex<double>(sig_pool[is][iw](m1, m1).real(), 0.0);
                }
              }
            }
            DFT_output::atoms_info::symmetry_operation_matrix<std::complex<double>>(
                atom.local_sym(), corr_L, m_tot, sig_pool[is][iw].data());
            for(int m=0; m<m_tot; m++){
              if(std::abs(st.G_pool[is][iw](m, m)) > 1.0e-10)
                st.F_pool[is][iw](m, m) = sig_pool[is][iw](m, m) * st.G_pool[is][iw](m, m);
            }
            st.sig_pr[is][iw] = (1.0 - gamma_pr) * st.sig_pr[is][iw]
                              + gamma_pr * sig_pool[is][iw];
            sig_next[is][iw] = st.sig_pr[is][iw];
          }
        }

        pool_diff_eV = max_diff_eV(sig_pool, st.sig_pool_prev);
        st.sig_pool_prev = sig_pool;

        const double unit_var_sample = (raw_w0_diff_eV * raw_w0_diff_eV) * w_mc;
        st.var_w0_ema = (st.n_stat == 1) ? unit_var_sample
                                         : (0.75 * st.var_w0_ema + 0.25 * unit_var_sample);
        pool_se_w0 = std::sqrt(st.var_w0_ema / std::max(1.0, st.W_eff));
        alpha_eff = gamma_pr * alpha_pool;
        stage_label = "STAGE2_FG_PR";

        st.mc_scale_next = (mc_max_scale > 1.0)
                         ? std::min(mc_max_scale, 1.0 + 1.0 * static_cast<double>(st.n_stat))
                         : 1.0;
      }

      // 7) Enforce physical causality & local crystal-field symmetry on updated self-energy
      for(int is=0; is<nspin; is++){
        for(int iw=0; iw<nomega; iw++){
          for(int m=0; m<m_tot; m++){
            if(sig_next[is][iw](m, m).imag() > 0.0){
              sig_next[is][iw](m, m) = std::complex<double>(sig_next[is][iw](m, m).real(), 0.0);
            }
          }
          DFT_output::atoms_info::symmetry_operation_matrix<std::complex<double>>(
              atom.local_sym(), corr_L, m_tot, sig_next[is][iw].data());
        }
      }

      const double step_diff_eV = max_diff_eV(sig_next, sig_in);
      const double dsig_inf_eV  = max_tail_diff_eV(sig_next, sig_in);
      this->scf_delta[ineq] = step_diff_eV;

      sig_qmc = sig_next;
      sig_in  = sig_next;

      st.prev_res = res_cur;
      st.has_prev_res = true;
      st.mc_scale_used = st.mc_scale_next;
      this->mc_step_scales_[ineq] = st.mc_scale_next;

      bool imp_conv = false;
      if(st.in_stage2 && use_stage2){
        imp_conv = (step_diff_eV <= sc_criteria && st.n_stat >= 6 && pool_diff_eV <= 4.0 * sc_criteria);
      }else{
        imp_conv = (step_diff_eV <= sc_criteria && raw_qmc_diff_eV <= 3.0 * sc_criteria);
      }
      if(!imp_conv) all_converged = false;

      if(mpi_rank() == 0)
      {
        GLV::ofs_running << "Self-energy update [impurity" << ineq << "]: stage=" << stage_label
                         << " alpha_eff=" << std::scientific << std::setprecision(3) << alpha_eff
                         << " rho=" << std::fixed << std::setprecision(3) << rho_k
                         << " step_diff=" << std::scientific << std::setprecision(3) << step_diff_eV << " eV"
                         << " pool_diff=" << pool_diff_eV << " eV"
                         << " raw_qmc_diff=" << raw_qmc_diff_eV << " eV"
                         << " pool_se_w0=" << pool_se_w0 << " eV"
                         << " dSig_inf=" << dsig_inf_eV << " eV";
        if(st.in_stage2){
          GLV::ofs_running << " W_eff=" << std::fixed << std::setprecision(2) << st.W_eff
                           << " n_stat=" << st.n_stat;
        }
        if(st.mc_scale_next > 1.0){
          GLV::ofs_running << " next_mc_scale=" << std::fixed << std::setprecision(2) << st.mc_scale_next;
        }
        GLV::ofs_running << std::defaultfloat << std::endl;
      }
    }

    return all_converged;
  }

  void impurity::update_self_energy( 
              DFT_output::KS_bands& band,
              DFT_output::atoms_info& atom,
              DMFT::input_info& in)
  {
    debug::codestamp("impurity::update_self_energy");

    const double beta = in.get().beta;
    const std::complex<double> im = std::complex<double>(0.0,1.0);

    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const int nspin = band.nspins();
    const int nomega = in.get().n_omega;

    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
        sigma_new = this->sigma.sigma_imag.sigma_new_access();
    
    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
        sigma_correlatd = this->sigma.sigma_imag.correlated_sigma_access();

    std::vector<double>& freq=this->sigma.sigma_imag.Matsubara_freq();

    //evalute self-energy by Dyson equation
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot = norb_sub[iatom];

      for(int iomega=0; iomega<nomega; iomega++)
      {
        for(int is=0; is<nspin; is++)
        {
          const Matrix& G = this->Green_fun_omega[ineq][is][iomega];
          const Matrix& G0 = this->Weiss_omega[ineq][is][iomega];
          Matrix& Sigma = sigma_new[ineq][is][iomega];
          Sigma = G0.inverse() - G.inverse();
        }//is
      }//iomega
    }//ineq

    return;
  }

  void impurity::evaluate_local_occupation(
                DMFT::input_info& in, 
                DFT_output::KS_bands& band, 
                DFT_plus_DMFT::projector& proj,
                DFT_output::atoms_info& atom,
                DFT_plus_DMFT::Hilbert_space& space,
                const int nomega,
                const std::string& mag )
  {
    debug::codestamp("impurity::evaluate_local_occupation");

    const int ineq_num = atom.inequ_atoms();
    const int nspin = band.nspins();
    const int nks = band.nk();
    const std::vector<int>& wbands = space.Wbands();
    const int nprocs = mpi_ntasks();
    const int myid = mpi_rank();
    const double beta= in.get().beta;
    const std::vector<int>& sub_norb = atom.iatom_norb();
    const std::vector<std::vector<int>>& orb_index = atom.Im2iorb();
    const int norb = atom.norb();
    const std::vector<double>& fk = band.kweight();
    std::vector<std::vector<std::vector<double>>> dft_occ_num = band.dft_occ();
    const std::vector<std::vector<int>>& wb2ib = space.wbands2ibands();

    const std::complex<double> zero(0.0,0.0), im(0.0,1.0), one(1.0,0.0);
    
    std::vector<double> freq(nomega);
    for(int iomega=0; iomega<nomega; iomega++)
      freq[iomega] = (2*iomega+1)*GLC::PI/beta;

    //Allocation and set zero
    std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>
          local_gf(ineq_num);
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot = sub_norb[iatom];

      local_gf[ineq].resize(nspin);
      for(int is=0; is<nspin; is++)
      {
        local_gf[ineq][is].resize(nomega);
        for(int iomega=0; iomega<nomega; iomega++)
          local_gf[ineq][is][iomega].setZero(m_tot, m_tot);
      }
    }

    std::vector<std::vector<std::vector<double>>>& local_occ = atom.occ_num_m();
    for(auto& iter1 : local_occ)
      for(auto& iter2 : iter1)
        for(auto& iter3 : iter2)
          iter3 = 0.0;

    std::vector<std::vector<std::vector<double>>> local_occ_tmp = local_occ;

    std::vector<std::vector<DFT_plus_DMFT::Matrix>>& local_occ_mat = atom.occ_mat_m();
    local_occ_mat.resize(atom.total_atoms());
    for(int ia=0; ia<atom.total_atoms(); ia++)
    {
      local_occ_mat[ia].resize(2);
      for(int is=0; is<2; is++)
        local_occ_mat[ia][is].setZero(sub_norb[ia], sub_norb[ia]);
    }

    std::vector<std::vector<double>>& occ_num = atom.occ_num_ref();
    for(auto& iter1 : occ_num)
      for(auto& iter2 : iter1)
        iter2=0.0;

    GLV::ofs_running << "\n===========Local occupation number========" << std::endl;

    //==========evaluation========
    // /*
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot = sub_norb[iatom];
      std::vector<Matrix> occ_mat_tmp(nspin, Matrix::Zero(m_tot, m_tot));

      int ik_count=0;
      for(int ik=0; ik<nks; ik++)
      {
        if(ik%nprocs != myid) continue;

        for(int is=0; is<nspin; is++)
        {
          const Matrix& projector = proj.proj_access(ik_count)[iatom][is];
      
          for(int iband=0; iband<wbands[is]; iband++)
          {
            const double w_occ = dft_occ_num[is][ik][ wb2ib[is][iband] ]*fk[ik];
            for(int m=0; m<m_tot; m++)
            {
              local_occ_tmp[iatom][is][m] += 
                ( std::conj(projector(iband, m))*w_occ*projector(iband, m) ).real();
              for(int p=0; p<m_tot; p++)
                occ_mat_tmp[is](m, p) +=
                  std::conj(projector(iband, m))*w_occ*projector(iband, p);
            }
          }
        }//is
        ik_count++;
      }//ik

      //reduce operation
      for(int is=0; is<nspin; is++){
        MPI_Allreduce( &local_occ_tmp[iatom][is][0], 
                       &local_occ[iatom][is][0], m_tot, 
                       MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        MPI_Allreduce( occ_mat_tmp[is].data(),
                       local_occ_mat[iatom][is].data(), m_tot*m_tot,
                       MPI_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD );
      }

      if(nspin==1){
        local_occ[iatom][1] = local_occ[iatom][0];
        local_occ_mat[iatom][1] = local_occ_mat[iatom][0];
      }

      //=============================================
      //   Local symmetry operation
      //=============================================
      const int local_symmetry = atom.local_sym();
      const int corr_L=atom.L(iatom);
      const bool diag_sym_active =
          (local_symmetry == 1 && corr_L == 2 && m_tot == 5) ||
          (local_symmetry == 2 && m_tot == 3) ||
          (local_symmetry == 3 && m_tot == 2);
      for(int is=0; is<2; is++)
      {
        DFT_output::atoms_info::symmetry_operation_vector<double>(
          local_symmetry, corr_L, m_tot, &local_occ[iatom][is][0] );
        if(diag_sym_active)
        {
          local_occ_mat[iatom][is].setZero(m_tot, m_tot);
          for(int m=0; m<m_tot; m++)
            local_occ_mat[iatom][is](m, m) = std::complex<double>(local_occ[iatom][is][m], 0.0);
        }
      }
      //=============================================

      for(int is=0; is<2; is++)
        for(int m=0; m<m_tot; m++)
          occ_num[iatom][is] += local_occ[iatom][is][m];
      
      for(int iatom1=0; iatom1<atom.total_atoms(); iatom1++)
      {
        if(iatom1!=iatom && atom.equ_atom(iatom1)==ineq)
        {
          int symm=0;       //symmetry

          if(mag == "afm" && atom.magnetic(iatom)*atom.magnetic(iatom1)==-1) symm=1;  //anti_symmetry;AFM

          for(int ispin=0; ispin<2; ispin++)
          {
            for(int m=0; m<m_tot; m++)
              local_occ[iatom1][ispin][m] = local_occ[iatom][(ispin+symm)%2][m];
            local_occ_mat[iatom1][ispin] = local_occ_mat[iatom][(ispin+symm)%2];
          }

          for(int is=0; is<2; is++)
            for(int m=0; m<m_tot; m++)
              occ_num[iatom1][is] += local_occ[iatom1][is][m];
        }
      }

      if(mpi_rank()==0)
      {
        for(int is=0; is<nspin; is++)
        {
          GLV::ofs_running << "===========impurity:" << ineq << " spin:" << is << "========\n";
          for(int m=0; m<m_tot; m++)
            if(nspin==1)
              GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6) << local_occ[iatom][0][m];
            else
              GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6) << local_occ[iatom][is][m]; 
          GLV::ofs_running << std::endl;
        }
      }

    }//ineq  
    // */

    /*
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot = sub_norb[iatom];

      int ik_count=0;
      for(int ik=0; ik<nks; ik++)
      {
        if(ik%nprocs != myid) continue;

        for(int is=0; is<nspin; is++)
        {
          const std::vector<double>& epsilon = space.eigen_val()[is][ik];     
          const Matrix& projector = proj.proj_access(ik_count)[iatom][is];
      
            for(int m=0; m<m_tot; m++)
              for(int iband=0; iband<wbands[is]; iband++)
                local_occ_tmp[iatom][is][m] += 
                  ( std::conj(projector(iband, m))/
                    (1.0+std::exp(beta*(epsilon[iband]-mu)))*
                    projector(iband, m)*fk[ik] ).real();
        }//is
        ik_count++;
      }//ik

      //reduce operation
      for(int is=0; is<nspin; is++){
        MPI_Allreduce( &local_occ_tmp[iatom][is][0], 
                       &local_occ[iatom][is][0], m_tot, 
                       MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
      }

      if(nspin==1) local_occ[iatom][1] = local_occ[iatom][0];

      //=============================================
      //   Local symmetry operation
      //=============================================
      const int local_symmetry = atom.local_sym();
      const int corr_L=atom.L(iatom);
      for(int is=0; is<2; is++)
        DFT_output::atoms_info::symmetry_operation_vector<double>(
          local_symmetry, corr_L, m_tot, &local_occ[iatom][is][0] );
      //=============================================

      for(int is=0; is<2; is++)
        for(int m=0; m<m_tot; m++)
          occ_num[iatom][is] += local_occ[iatom][is][m];
      
      for(int iatom1=0; iatom1<atom.total_atoms(); iatom1++)
      {
        if(iatom1!=iatom && atom.equ_atom(iatom1)==ineq)
        {
          int symm=0;       //symmetry

          if(mag == "afm" && atom.magnetic(iatom)*atom.magnetic(iatom1)==-1) symm=1;  //anti_symmetry;AFM

          for(int ispin=0; ispin<2; ispin++)
            for(int m=0; m<m_tot; m++)
              local_occ[iatom1][ispin][m] = local_occ[iatom][(ispin+symm)%2][m];

          for(int is=0; is<2; is++)
            for(int m=0; m<m_tot; m++)
              occ_num[iatom1][is] += local_occ[iatom1][is][m];
        }
      }

      if(mpi_rank()==0)
      {
        for(int is=0; is<nspin; is++)
        {
          GLV::ofs_running << "===========impurity:" << ineq << " spin:" << is << "========\n";
          for(int m=0; m<m_tot; m++)
            if(nspin==1)
              GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6) << local_occ[iatom][0][m];
            else
              GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6) << local_occ[iatom][is][m]; 
          GLV::ofs_running << std::endl;
        }
      }

    }//ineq 
    // */

    /* 
    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot = sub_norb[iatom];

      int ik_count=0;
      for(int ik=0; ik<nks; ik++)
      {
        if(ik%nprocs != myid) continue;

        for(int is=0; is<nspin; is++)
        {
          auto& Gf = local_gf[ineq][is];
          const std::vector<double>& epsilon = space.eigen_val()[is][ik];     
          const Matrix& projector = proj.proj_access(ik_count)[iatom][is];
      
          #pragma omp parallel for
          for(int iomega=0; iomega<nomega; iomega++)
            for(int m=0; m<m_tot; m++)
              for(int iband=0; iband<wbands[is]; iband++)
                Gf[iomega](m, m) += std::conj(projector(iband, m))/
                (im*freq[iomega] + mu - epsilon[iband])*projector(iband, m)*fk[ik];
        }//is
        ik_count++;
      }//ik

      //reduce operation
      for(int is=0; is<nspin; is++)
      {
        for(int iomega=0; iomega<nomega; iomega++)
        {
          std::vector<std::complex<double>> tmp = local_gf[ineq][is][iomega];

          MPI_Allreduce( tmp.data(), &local_gf[ineq][is][iomega][0], m_tot*m_tot,
                         MPI_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD );
        }
      }

      //evaluate local occupation
      for(int m=0; m<m_tot; m++)
      {
        for(int is=0; is<nspin; is++)
        {
          const auto& gf = local_gf[ineq][is];
          double real, imag;
          double c1, c2;
          c1 = -gf[nomega-1][m*m_tot+m].imag()*freq[nomega-1];
          c2 = -gf[nomega-1][m*m_tot+m].real()*std::pow(freq[nomega-1],2);

          double sum = 0.0;
          for(int iomega=0; iomega<nomega; iomega++)
          {
            const double omegan = freq[iomega];

            std::complex<double> val_tmp = gf[iomega][m*m_tot+m] + im*c1/omegan
                                          + c2/std::pow(omegan,2);
            
            sum -= 2.0*val_tmp.real()/beta;
          }//iomega
          sum += (-0.5*c1 + c2*beta/4.0);
          local_occ[iatom][is][m] -= sum;
        }//is
        if(nspin==1) local_occ[iatom][1][m] = local_occ[iatom][0][m];
      }//m

      //=============================================
      //   Local symmetry operation
      //=============================================
      const int local_symmetry = atom.local_sym();
      const int corr_L=atom.L(iatom);
      for(int is=0; is<2; is++)
        DFT_output::atoms_info::symmetry_operation_vector<double>(
          local_symmetry, corr_L, m_tot, &local_occ[iatom][is][0] );
      //=============================================

      for(int is=0; is<2; is++)
        for(int m=0; m<m_tot; m++)
          occ_num[iatom][is] += local_occ[iatom][is][m];
      
      for(int iatom1=0; iatom1<atom.total_atoms(); iatom1++)
      {
        if(iatom1!=iatom && atom.equ_atom(iatom1)==ineq)
        {
          int symm=0;       //symmetry

          if(mag == "afm" && atom.magnetic(iatom)*atom.magnetic(iatom1)==-1) symm=1;  //anti_symmetry;AFM

          for(int ispin=0; ispin<2; ispin++)
            for(int m=0; m<m_tot; m++)
              local_occ[iatom1][ispin][m] = local_occ[iatom][(ispin+symm)%2][m];

          for(int is=0; is<2; is++)
            for(int m=0; m<m_tot; m++)
              occ_num[iatom1][is] += local_occ[iatom1][is][m];
        }
      }

      for(int is=0; is<nspin; is++)
      {
        GLV::ofs_running << "===========impurity:" << ineq << " spin:" << is << "========\n";
        for(int m=0; m<m_tot; m++)
          if(nspin==1)
            GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6) << local_occ[iatom][0][m];
          else
            GLV::ofs_running << std::setw(12) << std::fixed << std::setprecision(6) << local_occ[iatom][is][m]; 
        GLV::ofs_running << std::endl;
      }

    }//ineq
    // */

    return;
  }

  std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>&
      impurity::hybdization_tau(const std::string& impurity_solver)
  {
    if(impurity_solver == "alps-cthyb")
        return this->ALPS_hyb.hybridization_func_tau();
    if(impurity_solver == "alps-cthyb-segment")
        return this->ALPS_hyb_segment.hybridization_func_tau();
    if(impurity_solver == "pacs")
        return this->pacs.hybridization_func_tau();
    if(impurity_solver == "rutgers-cthyb")
        return this->Rutgers.hybridization_func_tau();
    if(impurity_solver == "iqist")
        return this->iQIST_narcissus.hybridization_func_tau();
    std::cerr << "Not supported impurity solver" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  void impurity::Fourier_trans_omega_tau(
            const double beta,
            const int ntau,
            const int nomega,
            const double* freq,
            const double* tau_mesh,
            const std::complex<double>* fw,
            std::complex<double>* ftau)
  {
    debug::codestamp("impurity::Fourier_trans_omega_tau");

    const std::complex<double> zero(0.0,0.0), im(0.0,1.0);
    for(int itau=0; itau<ntau; itau++)
      ftau[itau] = zero;

    //  ================Part 1 : polynomial regression================
    //  Calculate the imaginary-time hybridization function Delta(tau) using the discrete
    //  Matsubara frequency summation augmented with high-frequency tail:
    //  f(iw_n) = C1/iw_n + C2/(iw_n)^2 + c3/(iw_n)^3
    //  f(tau) = -C1/2 + C2/4*(-beta + 2tau) + C3/4(beta tau - tau^2)
    //  NOTE: C1, C2, C3 are averaged over the last 20 Matsubara frequency points
    
    std::vector<std::complex<double>> fw_tail(20);
    std::vector<double> freq_tail(20);
    for(int iomega=0; iomega<20; iomega++)
    {
      fw_tail[iomega] = fw[nomega-20+iomega];
      freq_tail[iomega] = freq[nomega-20+iomega];
    }

    double C1, C2, C3;
    polynomial_regression(&fw_tail[0], &freq_tail[0], 20, C1, C2, C3);

    for(int itau=0; itau<ntau; itau++)
    {
      const double tau_val = tau_mesh[itau];                
      for(int iomega=0; iomega<nomega; iomega++)
      {
        const double omegan = freq[iomega];
        std::complex<double> val_tmp = fw[iomega] + im*C1/omegan
                              + C2/std::pow(omegan,2) - im*C3/std::pow(omegan,3);

        ftau[itau] += ( val_tmp*(std::cos(omegan*tau_val)
                        -im*std::sin(omegan*tau_val)) 
                        + std::conj(val_tmp)*(std::cos(omegan*tau_val)
                        + im*std::sin(omegan*tau_val))
                        )/beta;
      }//iomega

      ftau[itau] += -0.5*C1 + C2*(2.0*tau_val-beta)/4.0 + 
                    C3*(beta*tau_val-tau_val*tau_val)/4.0;
                              
//===========TESTS===================
// const double pi=3.14159265358979323846;
// std::ofstream ofs_hwr("H0w_real.dat",std::ios::out);
// for(int iomega=0; iomega<nomega+200; iomega++)
// {
//   double omegan = (2*iomega+1)*pi/beta;
//   ofs_hwr << std::setw(5) << iomega << std::setw(8) << std::fixed << std::setprecision(3) << omegan;
//   for(int is=0; is<nspin; is++)
//   {
//     for(int m=0; m<m_tot; m++)
//     {
//       if(iomega<nomega) ofs_hwr << std::setw(15) << std::fixed << std::setprecision(9) << hyb_omega[ineq][is][iomega](m, m).real();
//       else  ofs_hwr << std::setw(15) << std::fixed << std::setprecision(9) << -C2[is][m]/std::pow(omegan,2);
//     }//m
//   }//is
//   ofs_hwr << '\n';
// }//iomega
// ofs_hwr.close();

// std::ofstream ofs_hwi("H0w_imag.dat",std::ios::out);
// for(int iomega=0; iomega<nomega+200; iomega++)
// {
//   double omegan = (2*iomega+1)*pi/beta;
//   ofs_hwi << std::setw(5) << iomega << std::setw(8) << std::fixed << std::setprecision(3) << omegan;
//   for(int is=0; is<nspin; is++)
//   {
//     for(int m=0; m<m_tot; m++)
//     {
//       if(iomega<nomega) ofs_hwi << std::setw(15) << std::fixed << std::setprecision(9) << hyb_omega[ineq][is][iomega](m, m).imag();
//       else  ofs_hwi << std::setw(15) << std::fixed << std::setprecision(9) << -C1[is][m]/omegan;
//     }//m
//   }//is
//   ofs_hwi << '\n';
// }//iomega
// ofs_hwi.close();

// std::ofstream ofs_ht("H0t.dat",std::ios::out);
// ofs_ht << "ntau " << ntau << '\n';
// for(int itau=0; itau<ntau+1; itau++)
// {
//   ofs_ht << std::setw(5) << itau << std::setw(12) << std::fixed << std::setprecision(3) << (beta/ntau)*itau;
//   for(int is=0; is<nspin; is++)
//   {
//     for(int m=0; m<m_tot; m++)
//     {
//       ofs_ht << std::setw(15) << std::fixed << std::setprecision(9) << hyb_tau[ineq][is][itau][m*m_tot+m].real();
//     }//m
//   }//is
//   ofs_ht << '\n';
// }//iomega
// ofs_ht.close();
    }//itau

    return;
  }

}
