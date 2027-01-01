#include "rutgers_cthyb.h"
#include "rutgers_atomic.h"

#include <stdexcept>
#include <limits>

#include "../debug.h"
#include "../constants.h"
#include "../global_variables.h"
#include "../timer.h"
#include "../mpi_environment.h"
#include "../utilities.h"

#include <mpi.h>
#include <cmath>
#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <iomanip>
#include <cstdlib>
#include <unistd.h>
#include <dirent.h>
#include <algorithm>
#include <cstring>

void Rutgers_run();

using DFT_plus_DMFT::Matrix;

namespace
{
  bool copy_binary_file(const std::string& src, const std::string& dst)
  {
    std::ifstream in(src.c_str(), std::ios::in | std::ios::binary);
    if(!in) return false;
    std::ofstream out(dst.c_str(), std::ios::out | std::ios::binary | std::ios::trunc);
    if(!out) return false;
    out << in.rdbuf();
    return bool(in.eof() || in.good()) && bool(out);
  }

  int stage_warmstart_status_files(const std::string& prev_dir, const std::string& curr_dir)
  {
    DIR* dp = opendir(prev_dir.c_str());
    if(!dp) return 0;
    int copied = 0;
    struct dirent* ent = nullptr;
    while((ent = readdir(dp)) != nullptr)
    {
      if(std::strncmp(ent->d_name, "status.", 7) == 0)
      {
        const std::string sfile = prev_dir + "/" + ent->d_name;
        const std::string dfile = curr_dir + "/" + ent->d_name;
        if(copy_binary_file(sfile, dfile)) copied++;
      }
    }
    closedir(dp);
    return copied;
  }

  int effective_rutgers_nom(const DMFT::input_info& in)
  {
    const int nomega = in.get().n_omega;
    const int nom = in.get().rutgers_nom;
    if(nom > 0) return std::min(nomega, nom);
    const double beta_eV = in.get().beta / GLC::Hartree_to_eV;
    const int auto_nom = std::max(48, static_cast<int>(std::lround(6.0 * beta_eV)));
    return std::min(nomega, auto_nom);
  }
}

namespace DMFT
{
  void Rutgers_CTHYB::output(
        const int char_step, const int DMFT_step, 
        const double mu, DMFT::input_info& in, 
        DFT_output::atoms_info& atom, DFT_output::KS_bands& band, const std::vector<double>& freq,
        std::vector<std::vector<DFT_plus_DMFT::Matrix>>& Eimp,
        std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>& hyb_omega,
        DMFT::coulomb_tensor& Umat,
        const std::vector<double>& mc_scales)
  {
    //======================================================
    //        energy unit: eV
    //======================================================
    debug::codestamp("Rutgers_CTHYB::output");

    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const bool soc = band.soc();
    const int nspin = band.nspins();
    if(soc || (nspin!=1 && nspin!=2))
    {
      std::cerr << "The current Rutgers interface requires collinear spins without SOC" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    const int nomega = in.get().n_omega;
    this->last_nom_used.assign(ineq_num, effective_rutgers_nom(in));

    //Create directory impurity 
    std::string dir_impurity_solving = "dmft";
    if(access(dir_impurity_solving.c_str(),0) != 0){
      if(mk_dir(dir_impurity_solving.c_str()) !=0){
        std::cout << "Fails to creat the directory " << dir_impurity_solving << std::endl;
        std::exit(EXIT_FAILURE);
      };
    }

    std::stringstream char_dir_ss;
    char_dir_ss << "/charge_step" << char_step;
    std::string char_step_dir= char_dir_ss.str();

    std::stringstream make_char_dir;
    make_char_dir << dir_impurity_solving << char_step_dir;
    if(access(make_char_dir.str().c_str(),0) != 0){
      if(mk_dir(make_char_dir.str().c_str()) !=0){
        std::cout << "Fails to creat the directory " << make_char_dir.str() << std::endl;
        std::exit(EXIT_FAILURE);
      };
    }

    std::stringstream step_dir_ss;
    step_dir_ss << "/dmft_step" << DMFT_step;
    std::string step_dir= step_dir_ss.str();

    std::stringstream make_dmft_dir;
    make_dmft_dir << dir_impurity_solving << char_step_dir << step_dir;
    if(access(make_dmft_dir.str().c_str(),0) != 0){
      if(mk_dir(make_dmft_dir.str().c_str()) !=0){
        std::cout << "Fails to creat the directory " << make_dmft_dir.str() << std::endl;
        std::exit(EXIT_FAILURE);
      };
    }

    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot=norb_sub[iatom];

      const std::vector<std::vector<DFT_plus_DMFT::Matrix>>&
            hyb = hyb_omega[ineq];
      
      std::vector<DFT_plus_DMFT::Matrix>
            Eimpa = Eimp[ineq];

      const std::vector<std::vector<std::vector<std::vector<double>>>>&
            Utensor = Umat.Coulomb_matrix()[ineq];

      std::stringstream site_dir_ss;
      site_dir_ss << "/impurity" << ineq;
      std::string site_dir= site_dir_ss.str();

      std::stringstream make_imp_dir;
      make_imp_dir << dir_impurity_solving << char_step_dir << step_dir << site_dir;
      if(access(make_imp_dir.str().c_str(),0) != 0){
        if(mk_dir(make_imp_dir.str().c_str()) !=0){
          std::cout << "Fails to creat the directory " << make_imp_dir.str() << std::endl;
          std::exit(EXIT_FAILURE);
        };
      }

      std::string current_dir = make_imp_dir.str();

      //===========================================
      //           shift average_Eimp
      //===========================================
      double average_Eimp = 0.0;
      int count=0;
      for(int is=0; is<nspin; is++)
      {
        for(int m=0; m<m_tot; m++)
        {
          average_Eimp += Eimpa[is](m, m).real();
          count++;
        }
      }
      average_Eimp /= count;

      for(int is=0; is<nspin; is++)
        for(int m=0; m<m_tot; m++)
          Eimpa[is](m, m) -= average_Eimp;

      int seed = in.get().rutgers_seed_base;
      if(seed >= 0) {
        const long long prev_steps = (char_step == 1)
            ? 0LL
            : (static_cast<long long>(in.get().dmft_step_first) +
               static_cast<long long>(char_step - 2) * static_cast<long long>(in.get().max_dmft_step));
        const long long iteration = prev_steps + static_cast<long long>(DMFT_step - 1);
        const long long ranks = mpi_ntasks();
        // Rutgers adds 10*rank to this value. Reserve all ranks before advancing.
        const long long stride = 10 * ranks;
        const long long room = std::numeric_limits<int>::max() - seed - 10 * (ranks - 1);
        if(room < 0 || iteration < 0 || room / stride < ineq ||
           iteration > (room / stride - ineq) / ineq_num) {
          std::cerr << "Rutgers seed schedule exceeds the supported range" << std::endl;
          MPI_Abort(MPI_COMM_WORLD, 1);
        }
        seed += static_cast<int>((iteration * ineq_num + ineq) * stride);
      }

      // Check whether this impurity shell is completely non-interacting (U = 0, J = 0, e.g. ligand O 2p)
      double max_abs_U = 0.0;
      const int L_flav = 2 * m_tot;
      for(int i=0; i<L_flav; i++)
        for(int j=0; j<L_flav; j++)
          for(int k=0; k<L_flav; k++)
            for(int l=0; l<L_flav; l++)
              max_abs_U = std::max(max_abs_U, std::abs(Utensor[i][j][k][l]));
      const bool is_uncorrelated = (max_abs_U <= 1.0e-12);

      bool warm_started = false;
      if(!is_uncorrelated)
      {
        std::string prev_dir;
        if(DMFT_step > 1){
          prev_dir = dir_impurity_solving + char_step_dir + "/dmft_step"
                   + std::to_string(DMFT_step - 1) + site_dir;
        }else if(char_step > 1){
          const int prev_max_dmft = (char_step == 2)
                                  ? in.get().dmft_step_first
                                  : in.get().max_dmft_step;
          for(int s=prev_max_dmft; s>=1; --s){
            std::string cand = dir_impurity_solving + "/charge_step"
                             + std::to_string(char_step - 1) + "/dmft_step"
                             + std::to_string(s) + site_dir;
            if(access(cand.c_str(), F_OK) == 0){
              prev_dir = cand;
              break;
            }
          }
        }
        if(!prev_dir.empty()){
          const int n_copied = stage_warmstart_status_files(prev_dir, current_dir);
          warm_started = (n_copied > 0);
        }
      }

      const double mc_scale = (ineq < static_cast<int>(mc_scales.size()) && mc_scales[ineq] >= 1.0)
                            ? mc_scales[ineq] : 1.0;

      //===========================================
      //           write  delta.dat
      //===========================================
      this->write_delta_omega(in, current_dir+"/delta.dat",
                          nspin, nomega, m_tot, freq, hyb);

      //===========================================
      //           write  ctqmc.cix & PARAMS
      //===========================================
      this->write_cix(nspin, m_tot, current_dir+"/ctqmc.cix", Eimpa, Utensor);
      this->write_params(in, current_dir+"/PARAMS", mu-average_Eimp, seed, mc_scale, warm_started);

      if(is_uncorrelated)
      {
        // Exact analytical solution for U=0, J=0 shell: Sigma(iw_n) = 0, G_imp(iw_n) = G_0(iw_n).
        const double mu_eff_eV = (mu - average_Eimp) * GLC::Hartree_to_eV;
        const double T_eV = 1.0 / (in.get().beta / GLC::Hartree_to_eV);

        std::ofstream ofs_marker((current_dir + "/ANALYTIC_U0").c_str(), std::ios::out);
        ofs_marker << "1\n";
        ofs_marker.close();

        std::ofstream ofs_sig((current_dir + "/Sigma.dat").c_str(), std::ios::out);
        std::ofstream ofs_gf((current_dir + "/Gw.out").c_str(), std::ios::out);
        ofs_sig << std::setprecision(16)
                << "# nf=0 mu=" << mu_eff_eV << " T=" << T_eV
                << " TrSigmaG=0 Epot=0 Ekin=0 mom=[]\n";
        ofs_gf  << std::setprecision(16)
                << "# nf=0 mu=" << mu_eff_eV << " T=" << T_eV
                << " TrSigmaG=0 Epot=0 Ekin=0 mom=[]\n";

        for(int iomega=0; iomega<nomega; iomega++)
        {
          const double om_eV = GLC::Hartree_to_eV * freq[iomega];
          ofs_sig << om_eV;
          ofs_gf  << om_eV;
          for(int is=0; is<2; is++)
          {
            const int is_eff = (nspin==1 ? 0 : is);
            for(int m=0; m<m_tot; m++)
            {
              const double eps_eV = GLC::Hartree_to_eV * Eimpa[is_eff](m, m).real();
              const std::complex<double> del_eV = GLC::Hartree_to_eV * hyb[is_eff][iomega](m, m);
              const std::complex<double> g0_eV =
                  1.0 / (std::complex<double>(0.0, om_eV) + mu_eff_eV - eps_eV - del_eV);
              ofs_sig << " 0.0 0.0";
              ofs_gf  << ' ' << g0_eV.real() << ' ' << g0_eV.imag();
            }
          }
          ofs_sig << '\n';
          ofs_gf  << '\n';
        }
        ofs_sig.close();
        ofs_gf.close();
      }

    }//ineq

    return;
  }

  void Rutgers_CTHYB::write_params(DMFT::input_info& in, 
                  const std::string file, const double mu,
                  int seed, double mc_scale, bool warm_started)
  {
    debug::codestamp("Rutgers_CTHYB::write_params");

    const int nom_eff = effective_rutgers_nom(in);
    const int aom_eff = std::min(std::max(1, in.get().rutgers_aom), std::max(1, nom_eff / 2));
    const int gflip_eff = in.get().rutgers_global_flip;
    const int svd_lmax_eff = in.get().rutgers_svd_lmax;
    const double svd_l_eff = in.get().rutgers_svd_l;
    const long long base_mc = in.get().mc_step;
    const long long scaled_mc = std::max(1000LL, static_cast<long long>(std::llround(base_mc * std::max(1.0, mc_scale))));

    long long warmup_eff = in.get().warmup;
    if(!in.get().warmup_explicit){
      if(warm_started)
        warmup_eff = std::min(200000LL, std::max(100000LL, scaled_mc / 8));
      else
        warmup_eff = std::min(300000LL, std::max(200000LL, scaled_mc / 5));
    }

    std::ofstream ofs(file.c_str(), std::ios::out);

    ofs << "nom  " << nom_eff
        << "    #Number of Matsubara frequency points sampled before HB1 analytical tail\n";
    ofs << "Ntau " << in.get().n_tau
        << "    #Number of imaginary time τ points to spline input hybridization function\n";
    ofs << "beta " << std::fixed << std::setprecision(9) 
        << in.get().beta/GLC::Hartree_to_eV << "    #Inverse temperature\n";
    ofs << "U 0.0    #Coulomb repulsion (F0), This information is wrtten in cix file\n";
    ofs << "mu " << std::setprecision(15) << mu*GLC::Hartree_to_eV 
        << "    #Chemical potential, This information is wrtten in cix file\n";
    ofs << "warmup " << warmup_eff << "    #Warmup number of QMC steps\n";
    ofs << "M " << scaled_mc << "    #Total number of Monte Carlo steps\n";
    ofs << "tsample 20    #How often to record measurements\n";
    ofs << "Nmax 200    #Maximum initial kink allocation\n";
    ofs << "GlobalFlip " << gflip_eff << "    #how often to perform global spin flip\n";
    ofs << "svd_lmax " << svd_lmax_eff << "    #We will use SVD basis to expand G, with this cutoff\n";
    ofs << "svd_L " << std::fixed << std::setprecision(4) << svd_l_eff << "    #SVD real-axis energy cutoff (eV)\n";
    ofs << "svd_Ntau " << in.get().n_tau + 1 << '\n';
    ofs << "aom " << aom_eff << "    #number of frequency points to determine high frequency tail matching\n";
    ofs << "mode SH    #We will use self-energy sampling, and Hubbard I tail\n";
    ofs << "Delta delta.dat    #Input bath function hybridization\n";
    ofs << "cix ctqmc.cix    #Input file with atomic state\n";
    ofs << "Gf Gw.out    #Filename of the output Green’s function G(iw)\n";
    ofs << "Sig Sigma.dat    #Filename of the output self-energy \\sigma(iw)";

    if(seed >= 0) ofs << '\n' << "iseed " << seed;
    ofs << '\n';
    ofs.close();
    return;
  }

  void Rutgers_CTHYB::write_delta_omega(DMFT::input_info& in, 
          const std::string file, const int nspin, const int nomega,
          const int m_tot, const std::vector<double>& freq,
          const std::vector<std::vector<DFT_plus_DMFT::Matrix>>& hyb_omega)
  {
    debug::codestamp("Rutgers_CTHYB::write_params");

    std::ofstream ofs(file.c_str(), std::ios::out);

    for(int iomega=0; iomega<nomega; iomega++)
    {
      ofs << std::setw(22) << std::fixed << std::setprecision(15)
          << GLC::Hartree_to_eV*freq[iomega];
      for(int is=0; is<2; is++)
      {
        for(int m=0; m<m_tot; m++)
        {
          if(nspin==1)
            ofs << std::setw(22) << std::fixed << std::setprecision(15)
            << GLC::Hartree_to_eV*hyb_omega[0][iomega](m, m).real()
            << std::setw(22) << std::fixed << std::setprecision(15) 
            << GLC::Hartree_to_eV*hyb_omega[0][iomega](m, m).imag();
          else
            ofs << std::setw(22) << std::fixed << std::setprecision(15)
            << GLC::Hartree_to_eV*hyb_omega[is][iomega](m, m).real()
            << std::setw(22) << std::fixed << std::setprecision(15) 
            << GLC::Hartree_to_eV*hyb_omega[is][iomega](m, m).imag();
        }//m
      }//is
      ofs << '\n';
    }//iomega

    ofs.close();
    return;
  }

  void Rutgers_CTHYB::write_cix(const int nspin, const int m_tot, const std::string file,
          const std::vector<DFT_plus_DMFT::Matrix>& Esplit,
          const std::vector<std::vector<std::vector<std::vector<double>>>>& Utensor)
  {
    debug::codestamp("Rutgers_CTHYB::write_cix");

    std::vector<double> levels(2*m_tot);
    for(int is=0; is<2; is++)
      for(int m=0; m<m_tot; m++)
        levels[is*m_tot+m] = Esplit[nspin==1 ? 0 : is](m, m).real();

    try
    {
      const auto blocks = rutgers_atomic::solve(levels, Utensor);
      std::ofstream ofs(file.c_str());
      if(!ofs) throw std::runtime_error("Cannot open " + file);
      rutgers_atomic::write_cix(ofs, levels, Utensor, blocks, GLC::Hartree_to_eV);
    }
    catch(const std::exception& error)
    {
      std::cerr << "Rutgers atomic problem: " << error.what() << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  void Rutgers_CTHYB::read_self_energy(
        const int char_step,
        const int DMFT_step,
        DFT_output::KS_bands& band,
        DMFT::input_info& in, 
        DFT_output::atoms_info& atom,
        std::vector<std::vector<std::vector<DFT_plus_DMFT::Matrix>>>& Sw)
  {
    debug::codestamp("Rutgers_CTHYB::read_last_step");

    const int ineq_num = atom.inequ_atoms();
    const std::vector<int>& norb_sub = atom.iatom_norb();
    const int nspin = band.nspins();
    const std::string& magnetism = in.get().magnetism;

    this->qmc_gf_omega.resize(ineq_num);
    this->qmc_gf_valid.assign(ineq_num, false);

    double omega;
    std::string str_tmp;

    std::string dir_dmft_solving = "dmft";

    std::stringstream char_dir_ss;
    char_dir_ss << "/charge_step" << char_step;
    std::string char_step_dir= char_dir_ss.str();

    std::stringstream dmft_dir_ss;
    dmft_dir_ss << "/dmft_step" << DMFT_step;
    std::string dmft_step_dir= dmft_dir_ss.str();

    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      const int iatom = atom.ineq_iatom(ineq);
      const int m_tot=norb_sub[iatom];
      const int nomega = static_cast<int>(Sw[ineq][0].size());
      const int nom_used = (ineq < static_cast<int>(this->last_nom_used.size()) && this->last_nom_used[ineq] > 0)
                         ? this->last_nom_used[ineq]
                         : effective_rutgers_nom(in);

      this->qmc_gf_omega[ineq].resize(nspin);
      for(int is=0; is<nspin; is++){
        this->qmc_gf_omega[ineq][is].resize(nomega);
        for(int iw=0; iw<nomega; iw++)
          this->qmc_gf_omega[ineq][is][iw].setZero(m_tot, m_tot);
      }

      std::stringstream site_dir_ss;
      site_dir_ss << "/impurity" << ineq;
      std::string site_dir= site_dir_ss.str();

      std::vector<std::vector<DFT_plus_DMFT::Matrix>>&
            Swa = Sw[ineq];

      std::string current_dir = dir_dmft_solving + char_step_dir + dmft_step_dir + site_dir;

      //=================================================
      //    Read self-energy of last step
      //=================================================
      std::vector<std::vector<double>> Gw_real(2, std::vector<double>(m_tot, 0.0));
      std::vector<std::vector<double>> Gw_im(2, std::vector<double>(m_tot, 0.0));

      std::string Gw_file = current_dir+"/Sigma.dat";
      std::ifstream ifSw(Gw_file.c_str(), std::ios::in);

      if (!ifSw)  
      {
        std::cerr << "Fail to oepn " << Gw_file.c_str() << std::endl;
        std::exit(EXIT_FAILURE);
      }

      ifSw.seekg(0);
      ifSw >> str_tmp;
      ifSw.ignore(400,'\n');
      int count=0;
      while(ifSw.good() && count < nomega)
      {
        ifSw >> omega;
        if(ifSw.eof()) break;
        for(int is=0; is<2; is++)
        {
          for(int m=0; m<m_tot; m++)
          {
            ifSw >> Gw_real[is][m];
            ifSw >> Gw_im[is][m];
          }
        }
        ifSw.ignore(150,'\n');

        if(magnetism == "para" || magnetism == "none")
        {
          for(int m=0; m<m_tot; m++)
          {
            const double r_avg = 0.5 * (Gw_real[0][m] + Gw_real[1][m]);
            const double i_avg = 0.5 * (Gw_im[0][m] + Gw_im[1][m]);
            Gw_real[0][m] = r_avg;
            Gw_im[0][m] = i_avg;
            if(nspin > 1)
            {
              Gw_real[1][m] = r_avg;
              Gw_im[1][m] = i_avg;
            }
          }
        }
        for(int is=0; is<nspin; is++)
        {
          DFT_output::atoms_info::symmetry_operation_vector<double>(
              atom.local_sym(), atom.L(iatom), m_tot, &Gw_real[is][0] );

          DFT_output::atoms_info::symmetry_operation_vector<double>(
              atom.local_sym(), atom.L(iatom), m_tot, &Gw_im[is][0] );
        }

        for(int is=0; is<nspin; is++)
          for(int m=0; m<m_tot; m++)
            Swa[is][count](m, m) =
              std::complex<double>(Gw_real[is][m], Gw_im[is][m]) / GLC::Hartree_to_eV;

        count++;
        if(ifSw.eof()) break;
      }
      ifSw.close();

      if(count<nomega)
      {
        std::cerr << "The number of Matsubara points of Sigma.dat is less than nomega" << std::endl;
        std::exit(EXIT_FAILURE);
      }

      //=================================================
      //    Read QMC Green's function (Gw.dat for im < nom, Gw.out for im >= nom)
      //=================================================
      auto parse_rutgers_gf = [&](const std::string& path,
                                  std::vector<std::vector<DFT_plus_DMFT::Matrix>>& dst_ha_inv) -> bool
      {
        std::ifstream ifs(path.c_str(), std::ios::in);
        if(!ifs) return false;
        std::vector<std::vector<double>> re_buf(2, std::vector<double>(m_tot, 0.0));
        std::vector<std::vector<double>> im_buf(2, std::vector<double>(m_tot, 0.0));
        std::string line;
        int row = 0;
        while(row < nomega && std::getline(ifs, line))
        {
          if(line.empty()) continue;
          const std::size_t first = line.find_first_not_of(" \t\r");
          if(first == std::string::npos || line[first] == '#') continue;
          std::istringstream iss(line);
          double om_val = 0.0;
          if(!(iss >> om_val)) continue;
          bool ok_row = true;
          for(int is=0; is<2; is++){
            for(int m=0; m<m_tot; m++){
              if(!(iss >> re_buf[is][m] >> im_buf[is][m])) { ok_row = false; break; }
            }
            if(!ok_row) break;
          }
          if(!ok_row) return false;

          if(magnetism == "para" || magnetism == "none")
          {
            for(int m=0; m<m_tot; m++){
              const double r_avg = 0.5 * (re_buf[0][m] + re_buf[1][m]);
              const double i_avg = 0.5 * (im_buf[0][m] + im_buf[1][m]);
              re_buf[0][m] = r_avg;
              im_buf[0][m] = i_avg;
              if(nspin > 1){
                re_buf[1][m] = r_avg;
                im_buf[1][m] = i_avg;
              }
            }
          }
          for(int is=0; is<nspin; is++){
            DFT_output::atoms_info::symmetry_operation_vector<double>(
                atom.local_sym(), atom.L(iatom), m_tot, &re_buf[is][0]);
            DFT_output::atoms_info::symmetry_operation_vector<double>(
                atom.local_sym(), atom.L(iatom), m_tot, &im_buf[is][0]);
            dst_ha_inv[is][row].setZero(m_tot, m_tot);
            for(int m=0; m<m_tot; m++){
              dst_ha_inv[is][row](m, m) =
                  GLC::Hartree_to_eV * std::complex<double>(re_buf[is][m], im_buf[is][m]);
            }
          }
          row++;
        }
        return (row >= nomega);
      };

      std::vector<std::vector<DFT_plus_DMFT::Matrix>> gw_out_data = this->qmc_gf_omega[ineq];
      std::vector<std::vector<DFT_plus_DMFT::Matrix>> gw_dat_data = this->qmc_gf_omega[ineq];
      const bool ok_gw_out = parse_rutgers_gf(current_dir + "/Gw.out", gw_out_data);
      const bool ok_gw_dat = parse_rutgers_gf(current_dir + "/Gw.dat", gw_dat_data);

      if(ok_gw_out || ok_gw_dat)
      {
        for(int is=0; is<nspin; is++){
          for(int iw=0; iw<nomega; iw++){
            if(ok_gw_dat && (!ok_gw_out || iw < nom_used))
              this->qmc_gf_omega[ineq][is][iw] = gw_dat_data[is][iw];
            else
              this->qmc_gf_omega[ineq][is][iw] = gw_out_data[is][iw];
          }
        }
        this->qmc_gf_valid[ineq] = true;
      }

    }//ineq

    return;
  }

  void Rutgers_CTHYB::impurities_solving(
          const int char_step,
          const int DMFT_step,
          DFT_output::atoms_info& atom )
  {
    debug::codestamp("Rutgers_CTHYB::impurities_solving");

    const int ineq_num = atom.inequ_atoms();

    std::string dir_dmft_solving = "dmft";

    std::stringstream char_dir_ss;
    char_dir_ss << "/charge_step" << char_step;
    std::string char_step_dir= char_dir_ss.str();

    std::stringstream dmft_dir_ss;
    dmft_dir_ss << "/dmft_step" << DMFT_step;
    std::string dmft_step_dir= dmft_dir_ss.str();

    for(int ineq=0; ineq<ineq_num; ineq++)
    {
      std::stringstream site_dir_ss;
      site_dir_ss << "/impurity" << ineq;
      std::string site_dir= site_dir_ss.str();
      
      std::string current_dir = dir_dmft_solving + char_step_dir + dmft_step_dir + site_dir;

      int ierr = chdir(current_dir.c_str());
      if(ierr != 0){
        std::cout << "Process " << mpi_rank() << " fails to enter to the directory " << current_dir << std::endl;
      }

      MPI_Barrier(MPI_COMM_WORLD);  //Blocks until all processes reach here

      std::string date;
      timer::get_date_time(date);
      GLV::ofs_running << "  impurity" << ineq << "     " << date;
      GLV::ofs_running.flush();

      double time, seconds;
      int hours, minutes;
      timer::timestamp(time);

      const bool skip_analytic_u0 = (access("ANALYTIC_U0", F_OK) == 0);
      if(!skip_analytic_u0){
        Rutgers_run();
      }

      timer::get_date_time(date);
      GLV::ofs_running << "       " << date;

      timer::get_time(time, seconds, minutes, hours);

      GLV::ofs_running << "             " << hours << "h " 
                           << minutes << "m "
                           << (int)seconds << "s"
                           << (skip_analytic_u0 ? " (analytic U=0)" : "") << std::endl;

      ierr = chdir("../../../../");
      if(ierr != 0){
        std::cout << "Process " << mpi_rank() << " fails to return to root directory " << std::endl;
      }

      MPI_Barrier(MPI_COMM_WORLD);  //Blocks until all processes reach here
    }//ineq

    return;
  }
}
