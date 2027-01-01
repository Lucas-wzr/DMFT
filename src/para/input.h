#pragma once

#include <string>
#include <vector>

namespace DMFT
{
  struct input_parameters
  {
    // 第 1 类：条件必填参数，无默认值；无条件必填是条件恒为 true 的特例。
    double nf = 0.0;                //nominal occupation; required for double_counting=nominal, no default

    // 第 2 类：有默认值的参数，默认值在 read() 中设置。
    // String-valued input options.
    std::string dft_solver = "aims";                //aims, abacus
    double temperature = 300.0;                     //unit:Kelvin; default:300
    std::string magnetism = "para";                 //afm, fm, para, none
    std::string impurity_solver = "rutgers-cthyb";  //default:rutgers-cthyb
    std::string interaction_type = "density_density"; //default:density_density
    std::string double_counting = "fll";            //default:fll
    int max_charge_step = 1;        //number of the maximum charge self-consistent interation loop; default:1
    int max_dmft_step = 1;          //number of the maximum DMFT interation step under each charge loop; default:1
    int max_dft_step = 1;           //number of the maximum DFT interation step under each charge loop; default:1
    long long mc_step = 5000000;    //number of MC sampling steps; default:5000000
    long long warmup = 100000;      //warmup updates per chain; currently used only by ComCTQMC; default:100000
    int comctqmc_nproc = 0;         //0: use allocated physical cores on the launching node
    std::string comctqmc_exe = "CTQMC";
    std::string comctqmc_evalsim = "EVALSIM";
    std::string comctqmc_launcher = "comctqmc-launch";
    std::vector<double> projection_window = {-5.0, 5.0}; //projection_window: energy window for hybridization function
    bool hyb_func = false;          //Whether hybrid functional is used or not; default:false
    double hyf_xc_alpha = 1.0;      //The mixing factor in hybrid funtional; default:1.0;
    int flag_hyf_dc_mode = 1;       //jacob:1; jacob_dp:2; screened_w_diag:3; screened_w_full:4; default:1
    double hyf_dc_shift_d = 0.0;    //extra shell-resolved DC shift for d shells in jacob_dp; input unit: eV
    double hyf_dc_shift_p = 0.0;    //extra shell-resolved DC shift for p shells in jacob_dp; input unit: eV
    std::string hyf_w_file = "main_A.txt"; //short-range screened Coulomb tensor W file for screened_w_*; default:main_A.txt
    double charge_mix_param = 0.05; //The charge density mixing parameter; default:0.05
    double sigma_mix = 0.2;         //Self-energy mixing weight in (0,1]; default:0.2
    std::string sigma_mix_mode = "adaptive"; //Self-energy update scheme: linear, diis, adaptive; default:adaptive
    double mc_max_scale = 1.0;      //Max MC step multiplier in stationary Stage 2 (>=1.0); default:1.0
    int rutgers_seed_base = -1;     //Deterministic base seed for Rutgers CT-HYB (-1: disabled); default:-1
    int rutgers_aom = 5;            //Frequency points for HB1 high-frequency tail matching; default:5
    int rutgers_global_flip = 5000; //MC steps between global spin-flip attempts in Rutgers CT-HYB; default:5000
    int rutgers_svd_lmax = 22;      //SVD basis cutoff in Rutgers CT-HYB (0: disable SVD); default:22
    double rutgers_svd_l = 10.0;    //SVD real-axis high-energy cutoff (eV) in Rutgers CT-HYB; default:10.0
    double delta_sigma = 0.1;       //The convergency criteria of self-energy (unit eV); default:0.1
    double delta_rho = 1.0e-3;      //The convergency criteria of the charge density; default: 1.0e-3
    std::string calculation = "scf";//scf, spectra; default:scf
    int mixing_step = 8;            //Number of past iteration include in the density mixing; default:8

    // Four values supplied by the restart input keyword.
    int start_charge_step = 1;      //The starting step of charge loop; default:1
    int start_DMFT_step = 1;        //The stsrting step of DMFT loop; default:1
    int last_charge_step = 1;       //The last one step before the starting step of charge loop; default:1
    int last_DMFT_step = 1;         //The last one step before the stsrting step of DMFT loop; default:1

    int local_symmetry = 0;         //0:none, 1:cubic, 2:t2g only, 3:eg only; default:0
    std::string projector = "default"; //default (compatibility aliases: nao, cwf); default:default
    double cwf_ep0 = -5.0;          //lower CWF window edge relative to E_F; unit:eV; default:-5.0
    double cwf_ep1 = 5.0;           //upper CWF window edge relative to E_F; unit:eV; default:5.0
    double cwf_t = 0.01;            //CWF window smoothing energy, independent of temperature; unit:eV; default:0.01
    double projection_min_weight = 0.3; //Minimum eigenvalue of the unweighted projector Gram matrix; default:0.3

    // 第 3 类：纯派生参数，不接受独立的 DMFT.in 输入。
    double beta = 0.0;             //from temperature: 1/(k_b*T); unit:1/Hartree
    // T in K, k_B in eV/K; truncate to int, then add 1 if odd.
    int n_tau = 0;                 //CTQMC imaginary-time segments: int(25 eV/(k_B*T))
    int n_omega = 0;               //Matsubara frequency points: int(100 eV/(PI*k_B*T))
    bool flag_restart = false;     //true if start_charge_step>1 or start_DMFT_step>1
    bool warmup_explicit = false;  //true if warmup was explicitly supplied in DMFT.in

    // 第 4 类：可由用户覆盖的自动参数，未填写时根据其他参数补齐。
    std::string projection_weight = "none"; //none, cwf; default:none (or cwf when legacy projector=cwf is given)
    int dmft_step_first = 1;        //DMFT step limit under the first charge loop; default:max_dmft_step
    std::vector<double> dos_window = {-5.0, 5.0}; //dos_window: energy window for DOS
    int rutgers_nom = 0;            //Matsubara points sampled before HB1 tail; auto: min(n_omega, max(48, round(6*beta_eV)))

    // 历史兼容成员：不参与上述有效参数分类，read() 忽略该输入。
    std::string dft_solver_exe;     //the executable of DFT solver

  };

  class input_info
  {
    public:
    bool read();

    static std::string strtolower(std::string in_str);

    const input_parameters& get() const {return params;}

    private:
    input_parameters params;
  };
}

// hyf_dc_mode remains integer-encoded; other string-valued options are stored canonically.
