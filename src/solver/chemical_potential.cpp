#include "chemical_potential.h"
#include "../mpi_environment.h"
#include "../debug.h"
#include "../constants.h"
#include "../matrix_types.h"
#include <Eigen/Dense>
#include "../global_variables.h"
#include "../timer.h"

#include <mpi.h>
#include <iostream>
#include <cmath>
#include <cstdlib> 
#include <iomanip>
#include <fstream>
#include <string>
#include <algorithm>

namespace DFT_plus_DMFT
{
  void chemical_potential::update_chemical_potential(
        const int axis_flag,
        DFT_output::KS_bands& band, 
        DFT_output::atoms_info& atom, 
        DFT_plus_DMFT::projector& proj,
        DMFT::self_energy& sigma,
        DMFT::input_info& in,
        DFT_plus_DMFT::Hilbert_space& space )
  {
    debug::codestamp("chemical_potential::update_chemical_potential");

    double time;
    double seconds;
    timer::timestamp(time);

    switch(axis_flag)
    {
    case 0:
      this->evaluate_mu_bisection_imag(
          band, atom, proj, sigma, in, space);
      break;
    case 1:
      // ;
      break;
    default:
      std::cerr << "Error parameter of axis_flag" << std::endl;
      std::exit(EXIT_FAILURE);
    }

    timer::get_time(time, seconds);
    GLV::ofs_running << "Time consuming for evaluate chemical potention: " 
                << (int)seconds << "s" << std::endl;

    return;
  }

  void chemical_potential::evaluate_mu_bisection_imag( 
          DFT_output::KS_bands& band, 
          DFT_output::atoms_info& atom, 
          DFT_plus_DMFT::projector& proj, 
          DMFT::self_energy& sigma,
          DMFT::input_info& in,
          DFT_plus_DMFT::Hilbert_space& space)
  {
    debug::codestamp("chemical_potential::evaluate_mu_bisection");

    const double beta = in.get().beta;
    const int nomega = in.get().n_omega;
    const int nks=band.nk();
    const int nspin=band.nspins();
    const std::string& magnetism = in.get().magnetism;
    const std::vector<int>& wbands=space.Wbands();
    const int n_valence = space.valence();
    const std::vector<double>& window = space.Ener_window();
    const std::complex<double> zero(0.0,0.0);

    int task_nks=0;
    for(int ik=0; ik<band.nk(); ik++) 
    {
      if(ik%mpi_ntasks() != mpi_rank()) continue;  //k_points are divided acording to process id
      task_nks +=1;
    }

    this->fik_wind.resize(nspin);
    for(int is=0; is<nspin; is++){
      this->fik_wind[is].resize(task_nks);
      for(int ik=0; ik<task_nks; ik++){
        this->fik_wind[is][ik].assign(wbands[is], 0.0);
      }
    }

    //==================================================
    // Update chemical potential (Eigen eigenvalue-precomputed Newton-bisection)
    //==================================================
    double max_U=0.0;
    for(int ineq=0; ineq<atom.inequ_atoms(); ineq++)
      max_U = max_U > atom.Uval(atom.ineq_iatom(ineq)) ? max_U : atom.Uval(atom.ineq_iatom(ineq));

    const int n_tail_fit = 30;
    const std::vector<double>& freq = sigma.sigma_imag.Matsubara_freq();
    const int nomega_actual = static_cast<int>(freq.size());

    std::vector<double> weight = band.kweight();
    if(nspin==1 && !band.soc()){
      for(std::size_t ik=0; ik<weight.size(); ik++) weight[ik] *= 2.0;
    }

    this->epsilon_infty.resize(nspin);
    for(int is=0; is<nspin; is++){
      this->epsilon_infty[is].resize(task_nks);
      for(int ikc=0; ikc<task_nks; ikc++)
        this->epsilon_infty[is][ikc] = Eigen::VectorXd::Zero(wbands[is]);
    }

    // Precompute mu-independent eigenvalues of H_infty(k) and H_eff(k, iw_n).
    // By Tr[((iw_n + mu)I - H_eff)^{-1}] = sum_b (iw_n + mu - lambda_b)^{-1},
    // N(mu) and dN/dmu are evaluated analytically in O(N_k * N_omega * N_b) scalar flops.
    std::vector<std::vector<std::vector<std::complex<double>>>> eig_heff(nspin);
    std::vector<std::vector<double>> local_kw(nspin);

    for(int is=0; is<nspin; is++)
    {
      const int nb = wbands[is];
      eig_heff[is].resize(task_nks);
      local_kw[is].assign(task_nks, 0.0);

      std::vector<Matrix> lattice_Sigma;
      Matrix Sigma_stat;
      Matrix Hij(nb, nb);
      Eigen::SelfAdjointEigenSolver<Matrix> heev(nb);
      Eigen::ComplexEigenSolver<Matrix> ces(nb);

      int ik_count = 0;
      for(int ik=0; ik<nks; ik++)
      {
        if(ik%mpi_ntasks() != mpi_rank()) continue;

        local_kw[is][ik_count] = weight[ik];
        eig_heff[is][ik_count].resize(static_cast<std::size_t>(nomega_actual) * static_cast<std::size_t>(nb));

        sigma.evalute_lattice_sigma(
            0, magnetism, is, wbands, atom,
            proj.proj_access(ik_count),
            lattice_Sigma);

        sigma.fit_sigma_static_from_tail(
            lattice_Sigma, freq, nb, n_tail_fit, Sigma_stat);

        const auto& epsilon = space.eigen_val()[is][ik];

        Hij = Sigma_stat;
        for(int i=0; i<nb; i++) Hij(i, i) += epsilon[i];

        const Matrix hermitian = 0.5 * (Hij + Hij.adjoint());
        heev.compute(hermitian, Eigen::EigenvaluesOnly);
        if(heev.info() != Eigen::Success){
          std::cerr << "Failed to compute epsilon_infty from fitted Sigma_stat\n";
          std::exit(EXIT_FAILURE);
        }
        this->epsilon_infty[is][ik_count] = heev.eigenvalues();

        for(int iomega=0; iomega<nomega_actual; iomega++)
        {
          Hij = lattice_Sigma[iomega];
          for(int i=0; i<nb; i++) Hij(i, i) += epsilon[i];

          ces.compute(Hij, false);
          if(ces.info() != Eigen::Success){
            std::cerr << "Failed to compute eigenvalues of H_eff(k, iw_n) in chemical potential solver\n";
            std::exit(EXIT_FAILURE);
          }
          const auto& ev = ces.eigenvalues();
          std::complex<double>* dst = &eig_heff[is][ik_count][static_cast<std::size_t>(iomega) * static_cast<std::size_t>(nb)];
          for(int b=0; b<nb; b++) dst[b] = ev[b];
        }

        ik_count++;
      }
    }

    auto eval_nelec_and_deriv = [&](const double mu_trial, double& n_out, double& dn_dmu_out)
    {
      double local_n = 0.0;
      double local_dn = 0.0;
      const double two_over_beta = 2.0 / beta;

      for(int is=0; is<nspin; is++)
      {
        const int nb = wbands[is];
        for(int ikc=0; ikc<task_nks; ikc++)
        {
          const double kw = local_kw[is][ikc];
          const double* eps_inf = this->epsilon_infty[is][ikc].data();
          const std::complex<double>* e_all = eig_heff[is][ikc].data();

          double k_n = 0.0;
          double k_dn = 0.0;

          for(int b=0; b<nb; b++)
          {
            const double x = beta * (eps_inf[b] - mu_trial);
            double f_occ = 0.0;
            if(x > 60.0) f_occ = 0.0;
            else if(x < -60.0) f_occ = 1.0;
            else f_occ = 1.0 / (1.0 + std::exp(x));
            k_n += f_occ;
            k_dn += beta * f_occ * (1.0 - f_occ);
          }

          double matsubara_diff = 0.0;
          double matsubara_ddiff = 0.0;
          for(int iomega=0; iomega<nomega_actual; iomega++)
          {
            const double wn = freq[iomega];
            const double wn2 = wn * wn;
            const std::complex<double>* eb = &e_all[static_cast<std::size_t>(iomega) * static_cast<std::size_t>(nb)];

            for(int b=0; b<nb; b++)
            {
              const double a_dyn = mu_trial - eb[b].real();
              const double b_dyn = wn - eb[b].imag();
              const double b_dyn2 = b_dyn * b_dyn;
              const double den_dyn = a_dyn * a_dyn + b_dyn2;

              const double a_inf = mu_trial - eps_inf[b];
              const double den_inf = a_inf * a_inf + wn2;

              matsubara_diff += (a_dyn / den_dyn) - (a_inf / den_inf);
              matsubara_ddiff += ((b_dyn2 - a_dyn * a_dyn) / (den_dyn * den_dyn))
                               - ((wn2 - a_inf * a_inf) / (den_inf * den_inf));
            }
          }

          k_n += two_over_beta * matsubara_diff;
          k_dn += two_over_beta * matsubara_ddiff;

          local_n += kw * k_n;
          local_dn += kw * k_dn;
        }
      }

      double local_pair[2] = {local_n, local_dn};
      double global_pair[2] = {0.0, 0.0};
      MPI_Allreduce(local_pair, global_pair, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      n_out = global_pair[0];
      dn_dmu_out = global_pair[1];
    };

    double half_span = std::max(1.0, 2.0 * max_U);
    double elw = window[0] - half_span;
    double eup = window[1] + half_span;
    double n_lw = 0.0, dn_lw = 0.0;
    double n_up = 0.0, dn_up = 0.0;
    eval_nelec_and_deriv(elw, n_lw, dn_lw);
    eval_nelec_and_deriv(eup, n_up, dn_up);

    for(int expand=0; expand<6 && (n_lw > static_cast<double>(n_valence) || n_up < static_cast<double>(n_valence)); expand++)
    {
      half_span *= 2.0;
      if(n_lw > static_cast<double>(n_valence)){
        elw = window[0] - half_span;
        eval_nelec_and_deriv(elw, n_lw, dn_lw);
      }
      if(n_up < static_cast<double>(n_valence)){
        eup = window[1] + half_span;
        eval_nelec_and_deriv(eup, n_up, dn_up);
      }
    }

    double mu_cur = 0.5 * (elw + eup);
    double fast_n_elec = 0.0, fast_dn = 0.0;
    const double mu_tol_ha = 1.0e-12;
    const double n_exact_tol = 1.0e-12;

    for(int istep=0; istep<80; istep++)
    {
      eval_nelec_and_deriv(mu_cur, fast_n_elec, fast_dn);
      const double f_err = fast_n_elec - static_cast<double>(n_valence);

      if(f_err < 0.0){
        elw = mu_cur;
      }else if(f_err > 0.0){
        eup = mu_cur;
      }else{
        elw = mu_cur;
        eup = mu_cur;
        break;
      }

      if((eup - elw) <= mu_tol_ha || (std::abs(f_err) <= n_exact_tol && (eup - elw) <= 1.0e-9)){
        mu_cur = 0.5 * (elw + eup);
        break;
      }

      double mu_next = 0.5 * (elw + eup);
      if(fast_dn > 1.0e-8)
      {
        const double mu_newton = mu_cur - f_err / fast_dn;
        const double margin = 0.05 * (eup - elw);
        if(mu_newton > elw + margin && mu_newton < eup - margin){
          mu_next = mu_newton;
        }
      }
      if(mu_next <= elw || mu_next >= eup){
        mu_next = 0.5 * (elw + eup);
      }
      mu_cur = mu_next;
    }

    this->sigma_corrected_mu = mu_cur;

    // Single matrix-inversion pass at converged mu to populate fik_wind for downstream density-matrix updates
    const double mid_n_elec = this->evaluate_electrons_number_imag_fit(
        band, space, sigma, atom, proj, beta, magnetism,
        this->sigma_corrected_mu, n_tail_fit);

    const bool converged = std::isfinite(this->sigma_corrected_mu) &&
                           std::isfinite(mid_n_elec) &&
                           (std::abs(mid_n_elec - static_cast<double>(n_valence)) <= 1.0e-3);

    if(!converged){
      std::cerr << "Error in calculating chemical potential!!! mid_n_elec=" << mid_n_elec
                << " target=" << n_valence << std::endl;
      std::exit(EXIT_FAILURE);
    }

    GLV::ofs_running << "Chemical potential: " << std::setw(15) << std::fixed << std::setprecision(9) 
                << this->sigma_corrected_mu*GLC::Hartree_to_eV << " eV" << std::endl;
    GLV::ofs_running << "Window electrons at mu: " << std::fixed << std::setprecision(10) << mid_n_elec
                     << " (target " << n_valence << ", bracket " << std::scientific << std::setprecision(2)
                     << (eup - elw)*GLC::Hartree_to_eV << " eV)" << std::defaultfloat << std::endl;

    return;
  }

  double chemical_potential::evaluate_electrons_number_imag(
            DFT_output::KS_bands& band,
            DFT_plus_DMFT::Hilbert_space& space,
            DMFT::self_energy& sigma,
            DFT_output::atoms_info& atom,
            DFT_plus_DMFT::projector& proj,
            const double beta, const std::string& mag, const double mu)
  {
    debug::codestamp("chemical_potential::evaluate_electrons_number_imag");

    const int nks = band.nk();
    const int nstates = band.nband();
    const int nspin = band.nspins();
    std::vector<double> weight = band.kweight();
    const std::vector<int>& wbands = space.Wbands();
    const std::vector<double>& freq=sigma.sigma_imag.Matsubara_freq();
    const int nomega=freq.size();
    const std::complex<double> im(0.0,1.0), one(1.0,0.0), zero(0.0,0.0);

    if(nspin==1 && !band.soc()) 
    {
      for(int ik=0; ik<weight.size(); ik++)
      {
        weight[ik] *= 2.0;
      }
    }

    double nele_sum=0.0;
    double sum_tmp=0.0;
    for(int is=0; is<nspin; is++)
    {
      std::vector<Matrix> lattice_Sigma;

      Matrix lattice_Sigma_infty;

      int ik_count = 0;
      for(int ik=0; ik<nks; ik++)
      {
        if(ik%mpi_ntasks() != mpi_rank()) continue;  //k_points are divided acording to process id

        sigma.evalute_lattice_sigma(
            0, mag, is, wbands, atom, 
            proj.proj_access(ik_count), 
            lattice_Sigma);

        sigma.evalute_lattice_sigma_infty(
            0, mag, is, wbands, atom, 
            proj.proj_access(ik_count), 
            lattice_Sigma_infty);

        const auto& epsilon = space.eigen_val()[is][ik];
        std::vector<Matrix> KS_Gw(nomega), KS_Gw_infty(nomega);
        const Matrix& Sigma_infty = lattice_Sigma_infty;
        for(int iomega=0; iomega<nomega; iomega++)
        {
          Matrix inverse_G = -lattice_Sigma[iomega];
          Matrix inverse_G_infty = -Sigma_infty;
          for(int iband=0; iband<wbands[is]; iband++){
            const auto z = im*freq[iomega] + mu - epsilon[iband];
            inverse_G(iband,iband) += z;
            inverse_G_infty(iband,iband) += z;
          }
          KS_Gw[iomega] = inverse_G.inverse();
          KS_Gw_infty[iomega] = inverse_G_infty.inverse();
        }

        for(int iband=0; iband<wbands[is]; iband++)
        {
          double fik_tmp = 0.0;

          for(int iomega=0; iomega<nomega; iomega++)
            fik_tmp += 2.0/beta*( KS_Gw[iomega](iband,iband) -
                        KS_Gw_infty[iomega](iband,iband) ).real();

          fik_tmp += 1.0/(1.0+std::exp(beta*(this->epsilon_infty[is][ik_count][iband]-mu)));

          this->fik_wind[is][ik_count][iband] = fik_tmp;
          
          sum_tmp += fik_tmp*weight[ik];
        }//iband

        ik_count++;
      }//ik
    }//is

    MPI_Allreduce(&sum_tmp, &nele_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  
    return nele_sum;
  }

  void chemical_potential::evaluate_mu_bisection_imag_DFT(
        DFT_output::KS_bands& band, 
        DFT_output::atoms_info& atom,
        DMFT::input_info& in,
        DFT_plus_DMFT::Hilbert_space& space)
  {
    debug::codestamp("chemical_potential::evaluate_mu_bisection_DFT");

    const double beta = in.get().beta;
    const int nks=band.nk();
    const int nspin=band.nspins();
    const std::vector<int>& wbands=space.Wbands();
    const int n_valence = space.valence();
    const std::vector<double>& window = space.Ener_window();
    const std::complex<double> zero(0.0,0.0);

    bool converged=false;
    double elw = window[0], eup = window[1];
    for(int istep=0; istep<40; istep++)//40 may be a very safe value
    {
      this->DFT_mu = (elw + eup) / 2.0;
      
      double mid_n_elec=this->evaluate_electrons_number_imag_DFT(
                        band, space, beta, this->DFT_mu );

      if((mid_n_elec - n_valence)>=-1.0e-6 &&  (mid_n_elec - n_valence)<= 1.0e-6)
        converged = true;
      else if((mid_n_elec - n_valence) < -1.0e-6)
        elw = this->DFT_mu;
      else
        eup = this->DFT_mu;

      if(converged) break;
    }

    return;
  }

  double chemical_potential::evaluate_electrons_number_imag_DFT(
            DFT_output::KS_bands& band, 
            DFT_plus_DMFT::Hilbert_space& space,
            const double beta, const double mu)
  {
    debug::codestamp("chemical_potential::evaluate_electrons_number_imag_DFT");

    const int nks=band.nk();
    const int nspin=band.nspins();
    std::vector<double> weight = band.kweight();
    const std::vector<int>& wbands = space.Wbands();

    if(nspin==1 && !band.soc()) 
      for(int ik=0; ik<weight.size(); ik++)
        weight[ik] *= 2.0;

    double nele_sum=0.0;
    double sum_tmp=0.0;

    for(int is=0; is<nspin; is++)
    {
      int ik_count=-1;
      for(int ik=0; ik<nks; ik++)
      {
        if(ik%mpi_ntasks() != mpi_rank()) continue;
        ik_count++;

        const auto& epsilon=space.eigen_val()[is][ik];

        for(int iband=0; iband<wbands[is]; iband++)
          sum_tmp += weight[ik]/(1.0+std::exp(beta*(epsilon[iband]-mu)));

      }//ik
    }//is

    MPI_Allreduce(&sum_tmp, &nele_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    
    return nele_sum;
  }

  void chemical_potential::read_chemical_potential()
  {
    debug::codestamp("chemical_potential::read_chemical_potential");

    char word[100], word_low[100];

    std::ifstream ifs("DMFT_running.log", std::ios::in);
    if (!ifs){
      std::cerr << "Error: fail to oepnDMFT_running.log!!!" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    ifs.seekg(0);   //set the position at the beginning of the file

    while(ifs.good())
    {
      ifs.getline(word, 100);   
      if(ifs.eof()) break;
      
      std::string line = DMFT::input_info::strtolower(word);

      if(!line.empty())
      {
        line.erase(0, line.find_first_not_of(" "));
        line.erase(line.find_last_not_of(" ") + 1);
      }

      if(!line.empty())
      {
        size_t pos=line.find("chemical potential:");
        if(pos==std::string::npos) continue;

        line.erase(0,line.find_first_of(':')+1);
        line.erase(line.rfind("ev"));

        line.erase(0, line.find_first_not_of(" "));
        line.erase(line.find_last_not_of(" ") + 1);

        this->sigma_corrected_mu = atof(line.c_str())/GLC::Hartree_to_eV;
      }
    }
    ifs.close();

    return;
  }

  void DFT_plus_DMFT::chemical_potential::build_epsilon_infty_from_fitted_static(
    DFT_output::KS_bands& band,
    DFT_output::atoms_info& atom,
    DFT_plus_DMFT::projector& proj,
    DMFT::self_energy& sigma,
    DMFT::input_info& in,
    DFT_plus_DMFT::Hilbert_space& space,
    int n_tail_fit)
{
  debug::codestamp("chemical_potential::build_epsilon_infty_from_fitted_static");

  const int nks = band.nk();
  const int nspin = band.nspins();
  const std::string& magnetism = in.get().magnetism;
  const std::vector<int>& wbands = space.Wbands();
  const std::vector<double>& freq = sigma.sigma_imag.Matsubara_freq();
  const int nomega = (int)freq.size();
  const std::complex<double> zero(0.0,0.0);

  // count local k on this rank
  int task_nks = 0;
  for(int ik=0; ik<nks; ik++)
    if(ik%mpi_ntasks() == mpi_rank()) task_nks++;

  // ensure epsilon_infty allocated
  if(this->epsilon_infty.empty()){
    this->epsilon_infty.resize(nspin);
    for(int is=0; is<nspin; is++){
      this->epsilon_infty[is].resize(task_nks);
      for(int ikc=0; ikc<task_nks; ikc++)
        this->epsilon_infty[is][ikc] = Eigen::VectorXd::Zero(wbands[is]);
    }
  }

  for(int is=0; is<nspin; is++)
  {
    // per-k we need lattice_Sigma(iω) in window
    std::vector<Matrix> lattice_Sigma;

    Matrix Sigma_stat;
    Matrix Hij(wbands[is], wbands[is]);

    int ik_count = 0;
    for(int ik=0; ik<nks; ik++)
    {
      if(ik%mpi_ntasks() != mpi_rank()) continue;

      // dynamic Sigma in window (projected)
      sigma.evalute_lattice_sigma(
          0, magnetism, is, wbands, atom,
          proj.proj_access(ik_count),
          lattice_Sigma);

      // fit Sigma_stat from tail (NO DC subtraction here)
      sigma.fit_sigma_static_from_tail(lattice_Sigma, freq, wbands[is], n_tail_fit, Sigma_stat);

      Hij = Sigma_stat;
      const auto& epsilon = space.eigen_val()[is][ik];
      for(int i=0; i<wbands[is]; i++)
        Hij(i,i) += epsilon[i];

      const Matrix hermitian = Hij.selfadjointView<Eigen::Upper>();
      const Eigen::SelfAdjointEigenSolver<Matrix> eig(hermitian, Eigen::EigenvaluesOnly);
      if(eig.info() != Eigen::Success){
        std::cerr << "Failed to compute epsilon_infty from fitted Sigma_stat\n";
        std::exit(EXIT_FAILURE);
      }
      this->epsilon_infty[is][ik_count] = eig.eigenvalues();

      ik_count++;
    }
  }
}

double DFT_plus_DMFT::chemical_potential::evaluate_electrons_number_imag_fit(
    DFT_output::KS_bands& band,
    DFT_plus_DMFT::Hilbert_space& space,
    DMFT::self_energy& sigma,
    DFT_output::atoms_info& atom,
    DFT_plus_DMFT::projector& proj,
    const double beta, const std::string& mag, const double mu,
    int n_tail_fit)
{
  debug::codestamp("chemical_potential::evaluate_electrons_number_imag_fit");

  const int nks = band.nk();
  const int nspin = band.nspins();
  std::vector<double> weight = band.kweight();
  const std::vector<int>& wbands = space.Wbands();
  const std::vector<double>& freq = sigma.sigma_imag.Matsubara_freq();
  const int nomega = (int)freq.size();
  const std::complex<double> im(0.0,1.0), zero(0.0,0.0);

  if(nspin==1 && !band.soc())
    for(int ik=0; ik<(int)weight.size(); ik++) weight[ik] *= 2.0;

  double nele_sum=0.0;
  double sum_tmp=0.0;

  for(int is=0; is<nspin; is++)
  {
    std::vector<Matrix> lattice_Sigma;

    Matrix lattice_Sigma_infty_fit;

    int ik_count = 0;
    for(int ik=0; ik<nks; ik++)
    {
      if(ik%mpi_ntasks() != mpi_rank()) continue;

      // 1) projected Sigma(iω) in window
      sigma.evalute_lattice_sigma(
          0, mag, is, wbands, atom,
          proj.proj_access(ik_count),
          lattice_Sigma);

      // 2) fitted Sigma_stat ≈ Re Sigma(i∞)  (NO DC subtraction here)
      sigma.fit_sigma_static_from_tail(
          lattice_Sigma, freq, wbands[is], n_tail_fit, lattice_Sigma_infty_fit);

      const auto& epsilon = space.eigen_val()[is][ik];

      std::vector<Matrix> KS_Gw(nomega), KS_Gw_infty(nomega);
      const Matrix& Sigma_infty = lattice_Sigma_infty_fit;
      for(int iomega=0; iomega<nomega; iomega++)
      {
        Matrix inverse_G = -lattice_Sigma[iomega];
        Matrix inverse_G_infty = -Sigma_infty;
        for(int iband=0; iband<wbands[is]; iband++){
          const auto z = im*freq[iomega] + mu - epsilon[iband];
          inverse_G(iband,iband) += z;
          inverse_G_infty(iband,iband) += z;
        }
        KS_Gw[iomega] = inverse_G.inverse();
        KS_Gw_infty[iomega] = inverse_G_infty.inverse();
      }

      for(int iband=0; iband<wbands[is]; iband++)
      {
        double fik_tmp = 0.0;
        for(int iomega=0; iomega<nomega; iomega++)
          fik_tmp += 2.0/beta * (KS_Gw[iomega](iband,iband)
                               - KS_Gw_infty[iomega](iband,iband)).real();

        // IMPORTANT: epsilon_infty must be consistent with fitted Sigma_stat!
        fik_tmp += 1.0/(1.0 + std::exp(beta*(this->epsilon_infty[is][ik_count][iband] - mu)));

        this->fik_wind[is][ik_count][iband] = fik_tmp;
        sum_tmp += fik_tmp * weight[ik];
      }

      ik_count++;
    }
  }

  MPI_Allreduce(&sum_tmp, &nele_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return nele_sum;
}



}
