#include "input.h"
#include "../constants.h"
#include "../debug.h"
#include "../mpi_environment.h"
#include "../global_variables.h"

#include <fstream>
#include <iostream>
#include <cstring>
#include <cctype>
#include <iomanip>
#include <cstdlib>
#include <cerrno>
#include <cmath>
#include <string>
#include <map>
#include <set>
#include <sstream>
#include <limits>

namespace DMFT
{
  bool input_info::read()
  {
    debug::codestamp("input_info::read");

    // 步骤 1：重置参数结构体并为第 2 类参数设置固定默认值。
    // 第 1 类无默认值，第 4 类待依赖确定后补齐，第 3 类在校验后计算。
    params = input_parameters{};
    params.calculation = "scf";
    params.dft_solver = "aims";
    params.temperature = 300.0;
    params.magnetism = "para";
    params.impurity_solver = "rutgers-cthyb";
    params.interaction_type = "density_density";
    params.double_counting = "fll";
    params.projection_window = {-5.0, 5.0};
    params.max_charge_step = params.max_dmft_step = params.max_dft_step = 1;
    params.mc_step = 5000000;
    params.warmup = 100000;
    params.comctqmc_nproc = 0;
    params.comctqmc_exe = "CTQMC";
    params.comctqmc_evalsim = "EVALSIM";
    params.comctqmc_launcher = "comctqmc-launch";
    params.delta_sigma = 0.1;
    params.delta_rho = 1.0e-3;
    params.mixing_step = 8;
    params.charge_mix_param = 0.05;
    params.sigma_mix = 0.2;
    params.sigma_mix_mode = "adaptive";
    params.mc_max_scale = 1.0;
    params.rutgers_seed_base = -1;
    params.rutgers_aom = 5;
    params.rutgers_global_flip = 5000;
    params.rutgers_svd_lmax = 22;
    params.rutgers_svd_l = 10.0;
    params.projector = "default";
    params.cwf_ep0 = -5.0;
    params.cwf_ep1 = 5.0;
    params.cwf_t = 0.01;
    params.projection_min_weight = 0.3;
    params.hyb_func = false;
    params.hyf_xc_alpha = 1.0;
    params.flag_hyf_dc_mode = 1;
    params.hyf_dc_shift_d = params.hyf_dc_shift_p = 0.0;
    params.hyf_w_file = "main_A.txt";
    params.start_charge_step = params.start_DMFT_step = params.last_charge_step = params.last_DMFT_step = 1;
    params.local_symmetry = 0;

    // 步骤 2：一次读完文件，记录显式输入，再进行类型转换。
    std::map<std::string, std::vector<std::string>> input_entries;
    std::ifstream ifs("DMFT.in");
    if(!ifs) {
      std::cerr << "Fail to open file DMFT.in" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // fail：输出关键词 key 及错误原因 message，然后以失败状态退出程序。
    auto fail = [&](const std::string& key, const std::string& message) {
      std::cerr << "DMFT.in";
      std::cerr << ": " << key << ": " << message << std::endl;
      std::exit(EXIT_FAILURE);
    };

    std::string line;
    while(std::getline(ifs, line)) {
      const auto comment = line.find('#');
      if(comment != std::string::npos) line.erase(comment);
      std::istringstream tokens(line);
      std::string key, word;
      if(!(tokens >> key)) continue;
      key = strtolower(key);
      if(input_entries.count(key)) fail(key, "duplicate keyword");
      std::vector<std::string> words;
      while(tokens >> word) words.push_back(word);
      input_entries.emplace(key, words);
    }
    if(ifs.bad()) fail("input", "failed while reading file");

    // recognized 保存程序支持的关键词，后面用来检查未知关键词。
    std::set<std::string> recognized;
    // supplied：登记关键词 key，并判断用户是否提供了它。
    // 未提供返回 false；提供时检查值的个数是否为 count，正确才返回 true。
    auto supplied = [&](const std::string& key, int count) {
      recognized.insert(key);
      if(!input_entries.count(key)) return false;
      if(input_entries.at(key).size() != static_cast<std::size_t>(count))
        fail(key, "expected " + std::to_string(count) + " value(s)");
      return true;
    };

    // real：读取 key 对应的单个浮点数，写入 value 引用的原变量。
    auto real = [&](const std::string& key, double& value) {
      if(!supplied(key, 1)) return;
      const std::string& text = input_entries.at(key)[0];
      errno = 0;
      char* end = nullptr;
      const double parsed_input = std::strtod(text.c_str(), &end);
      if(end == text.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(parsed_input))
        fail(key, "invalid real value '" + text + "'");
      value = parsed_input;
    };
    // integer_value：将 text 严格转换为十进制 long long 整数并返回。
    // key 仅用于报错定位；此函数不查找输入项，也不设置默认值。
    auto integer_value = [&](const std::string& key, const std::string& text) {
      errno = 0;
      char* end = nullptr;
      const long long value = std::strtoll(text.c_str(), &end, 10);
      if(end == text.c_str() || *end != '\0' || errno == ERANGE)
        fail(key, "invalid integer value '" + text + "'");
      return value;
    };
    // integer：读取 key 对应的单个整数，检查 int 范围后写入 value。
    // 未提供时不修改 value；转换文本复用上面的 integer_value。
    auto integer = [&](const std::string& key, int& value) {
      if(!supplied(key, 1)) return;
      const long long parsed_input = integer_value(key, input_entries.at(key)[0]);
      if(parsed_input < std::numeric_limits<int>::min() || parsed_input > std::numeric_limits<int>::max())
        fail(key, "integer out of range");
      value = static_cast<int>(parsed_input);
    };
    // option：读取字符串选项并转成小写，在 options 的“名称—整数”表中匹配。
    // 匹配后将对应整数写入 value；未提供则不修改，不支持的名称报错。
    auto option = [&](const std::string& key, int& value,
                      std::initializer_list<std::pair<const char*, int>> options) {
      if(!supplied(key, 1)) return;
      const std::string parsed_input = strtolower(input_entries.at(key)[0]);
      for(const auto& choice : options)
        if(parsed_input == choice.first) { value = choice.second; return; }
      fail(key, "unsupported option '" + parsed_input + "'");
    };
    // string_option: validate an option and store its canonical string value.
    auto string_option = [&](const std::string& key, std::string& value,
                             std::initializer_list<std::pair<const char*, const char*>> options) {
      if(!supplied(key, 1)) return;
      const std::string parsed_input = strtolower(input_entries.at(key)[0]);
      for(const auto& choice : options)
        if(parsed_input == choice.first) { value = choice.second; return; }
      fail(key, "unsupported option '" + parsed_input + "'");
    };
    // window：读取两个浮点数，依次写入 value 的窗口下界和上界。
    // 未提供时不修改 value；这里只检查数值格式，窗口之间的约束在步骤 4 检查。
    auto window = [&](const std::string& key, std::vector<double>& value) {
      if(!supplied(key, 2)) return;
      value.resize(2);
      for(int i = 0; i < 2; ++i) {
        const std::string& text = input_entries.at(key)[i];
        errno = 0;
        char* end = nullptr;
        value[i] = std::strtod(text.c_str(), &end);
        if(end == text.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(value[i]))
          fail(key, "invalid real value '" + text + "'");
      }
    };
    // text：读取 key 对应的单个字符串，原样保留，不做大小写规范化（可能是路径或可执行文件名）。
    auto text = [&](const std::string& key, std::string& value) {
      if(!supplied(key, 1)) return;
      value = input_entries.at(key)[0];
    };

    // 第 2 类：用户输入覆盖固定默认值；未填写时保留默认值。
    string_option("calculation", params.calculation, {{"scf", "scf"}, {"spectra", "spectra"}});
    string_option("dft_solver", params.dft_solver, {{"aims", "aims"}, {"abacus", "abacus"}});
    real("temperature", params.temperature);
    string_option("magnetism", params.magnetism,
                  {{"afm", "afm"}, {"fm", "fm"}, {"para", "para"}, {"none", "none"}});
    string_option("impurity_solver", params.impurity_solver,
                  {{"alps-cthyb", "alps-cthyb"}, {"alps-cthyb-segment", "alps-cthyb-segment"},
                   {"pacs", "pacs"}, {"rutgers-cthyb", "rutgers-cthyb"}, {"iqist", "iqist"},
                   {"comctqmc", "comctqmc"}});
    string_option("interaction_type", params.interaction_type,
                  {{"density_density", "density_density"}, {"kanamori", "kanamori"},
                   {"slater_condon", "slater_condon"}, {"tensor", "tensor"}});
    string_option("double_counting", params.double_counting,
                  {{"fll", "fll"}, {"nominal", "nominal"}, {"arbitrary", "arbitrary"}});
    window("projection_window", params.projection_window);
    integer("max_charge_step", params.max_charge_step);
    integer("max_dmft_step", params.max_dmft_step);
    integer("max_dft_step", params.max_dft_step);
    real("delta_sigma", params.delta_sigma);
    real("delta_rho", params.delta_rho);
    integer("mixing_step", params.mixing_step);
    real("charge_mix_param", params.charge_mix_param);
    real("sigma_mix", params.sigma_mix);
    string_option("sigma_mix_mode", params.sigma_mix_mode,
                  {{"linear", "linear"}, {"0", "linear"},
                   {"diis", "diis"}, {"1", "diis"},
                   {"adaptive", "adaptive"}, {"2", "adaptive"}});
    real("mc_max_scale", params.mc_max_scale);
    integer("rutgers_seed_base", params.rutgers_seed_base);
    integer("rutgers_aom", params.rutgers_aom);
    integer("rutgers_global_flip", params.rutgers_global_flip);
    integer("rutgers_svd_lmax", params.rutgers_svd_lmax);
    real("rutgers_svd_l", params.rutgers_svd_l);
    if(supplied("mc_step", 1)) params.mc_step = integer_value("mc_step", input_entries.at("mc_step")[0]);
    // ComCTQMC 的采样与启动参数：任何求解器下都接受这些关键词，取值只在 comctqmc 时生效。
    integer("comctqmc_nproc", params.comctqmc_nproc);
    if(supplied("warmup", 1)) params.warmup = integer_value("warmup", input_entries.at("warmup")[0]);
    text("comctqmc_exe", params.comctqmc_exe);
    text("comctqmc_evalsim", params.comctqmc_evalsim);
    text("comctqmc_launcher", params.comctqmc_launcher);
    integer("local_symmetry", params.local_symmetry);

    bool projector_legacy_cwf = false;
    if(supplied("projector", 1)) {
      const std::string projector_name = strtolower(input_entries.at("projector")[0]);
      if(projector_name == "default" || projector_name == "nao") {
        params.projector = "default";
      } else if(projector_name == "cwf") {
        params.projector = "default";
        projector_legacy_cwf = true;
      } else {
        fail("projector", "unsupported option '" + projector_name + "'");
      }
    }

    real("cwf_ep0", params.cwf_ep0);
    real("cwf_ep1", params.cwf_ep1);
    real("cwf_t", params.cwf_t);
    real("projection_min_weight", params.projection_min_weight);
    // 保留现有 dft_xc 约定：只有 hybrid 启用杂化泛函。
    if(supplied("dft_xc", 1)) params.hyb_func = strtolower(input_entries.at("dft_xc")[0]) == "hybrid";
    real("hyf_xc_alpha", params.hyf_xc_alpha);
    option("hyf_dc_mode", params.flag_hyf_dc_mode,
           {{"jacob", 1}, {"jacob2008", 1}, {"d1", 1},
            {"jacob_dp", 2}, {"jacob-dp", 2},
            {"screened_w_diag", 3}, {"screened-w-diag", 3}, {"w_diag", 3}, {"d2", 3},
            {"screened_w_full", 4}, {"screened-w-full", 4}, {"w_full", 4}, {"screened_w", 4}, {"d3", 4}, {"d3diag", 4}});
    real("hyf_dc_shift_d", params.hyf_dc_shift_d);
    real("hyf_dc_shift_p", params.hyf_dc_shift_p);
    text("hyf_w_file", params.hyf_w_file);
    if(supplied("restart", 4)) {
      int* steps[] = {&params.start_charge_step, &params.start_DMFT_step, &params.last_charge_step, &params.last_DMFT_step};
      for(int i = 0; i < 4; ++i) {
        const long long value = integer_value("restart", input_entries.at("restart")[i]);
        if(value < 1 || value > std::numeric_limits<int>::max()) fail("restart", "steps must be positive integers in range");
        *steps[i] = static_cast<int>(value);
      }
    }
    // 第 1 类：读取条件必填参数，不补默认值；必填条件在步骤 4 检查。
    real("nf", params.nf);

    // 第 4 类：先读取用户覆盖值；未填写的项在步骤 3（或步骤 5 网格派生后）自动补齐。
    string_option("projection_weight", params.projection_weight, {{"none", "none"}, {"cwf", "cwf"}});
    integer("dmft_step_first", params.dmft_step_first);
    window("dos_window", params.dos_window);
    integer("rutgers_nom", params.rutgers_nom);

    // 第 3 类没有独立输入关键词，统一在步骤 5 计算。

    // 这两个历史关键词此前接受但不参与计算，暂保留兼容并明确提示。
    for(const auto& key : {"dft_solver_exe", "hybrid_xc_coeff"}) {
      recognized.insert(key);
      if(input_entries.count(key)) GLV::ofs_running << "Warning: " << key << " is ignored" << std::endl;
    }
    for(const auto& entry : input_entries)
      if(!recognized.count(entry.first)) fail(entry.first, "unsupported keyword");

    // 步骤 3：补齐第 4 类的自动默认值。只处理未显式输入的项，与文件行顺序无关。
    if(!input_entries.count("projection_weight"))
      params.projection_weight = projector_legacy_cwf ? "cwf" : "none";
    if(!input_entries.count("dos_window")) params.dos_window = params.projection_window;
    if(!input_entries.count("dmft_step_first")) params.dmft_step_first = params.max_dmft_step;

    // 步骤 4：检查第 1 类的必填条件，以及第 2、4 类的取值和组合约束。
    if(params.double_counting == "nominal" && !input_entries.count("nf"))
      fail("nf", "required when double_counting is nominal; specify the nominal occupation explicitly");
    if(projector_legacy_cwf && input_entries.count("projection_weight") && params.projection_weight == "none")
      fail("projection_weight", "conflicting projector and projection_weight settings");
    // 后端和求解器限制沿用原实现，不增加新的物理参数范围约束。
    #ifndef __FHIaims
      if(params.dft_solver == "aims") fail("dft_solver", "FHI-aims support is not compiled in");
    #endif
    #ifndef __ABACUS
      if(params.dft_solver == "abacus") fail("dft_solver", "ABACUS support is not compiled in");
    #endif
    if(params.impurity_solver == "alps-cthyb" || params.impurity_solver == "alps-cthyb-segment")
      fail("impurity_solver", "ALPS solvers are unsupported now");
    if(params.temperature <= 0.0) fail("temperature", "must be positive");
    if(params.dos_window[0] > params.projection_window[0] || params.dos_window[1] < params.projection_window[1])
      fail("dos_window", "must contain projection_window");
    if(params.projection_weight == "cwf" && (!(params.cwf_ep0 < params.cwf_ep1) || !(params.cwf_t > 0.0)))
      fail("projection_weight", "CWF requires cwf_ep0 < cwf_ep1 and cwf_t > 0 (eV)");
    if(!(params.projection_min_weight > 0.0 && params.projection_min_weight <= 1.0))
      fail("projection_min_weight", "must be in (0,1]");
    if(!(params.sigma_mix > 0.0 && params.sigma_mix <= 1.0))
      fail("sigma_mix", "must be in (0,1]");
    if(!(params.mc_max_scale >= 1.0))
      fail("mc_max_scale", "must be >= 1.0");
    if(params.mc_step <= 0)
      fail("mc_step", "must be positive");
    if(params.warmup < 0)
      fail("warmup", "must be non-negative");
    if(params.rutgers_seed_base < -1)
      fail("rutgers_seed_base", "must be -1 or a non-negative integer");
    if(params.rutgers_aom < 1)
      fail("rutgers_aom", "must be >= 1");
    if(params.rutgers_global_flip < 1)
      fail("rutgers_global_flip", "must be >= 1");
    if(params.rutgers_svd_lmax < 0)
      fail("rutgers_svd_lmax", "must be >= 0");
    if(!(params.rutgers_svd_l > 0.0))
      fail("rutgers_svd_l", "must be positive");
    if(input_entries.count("rutgers_nom") && params.rutgers_nom < 1)
      fail("rutgers_nom", "must be >= 1");
    if(params.impurity_solver != "rutgers-cthyb") {
      for(const auto& rkey : {"rutgers_seed_base", "rutgers_nom", "rutgers_aom",
                              "rutgers_global_flip", "rutgers_svd_lmax", "rutgers_svd_l"}) {
        if(input_entries.count(rkey))
          GLV::ofs_running << "Warning: " << rkey << " is ignored when impurity_solver != rutgers-cthyb" << std::endl;
      }
    }
    if(params.interaction_type != "density_density" &&
       params.impurity_solver != "rutgers-cthyb" && params.impurity_solver != "comctqmc")
      fail("interaction_type", "general interactions require rutgers-cthyb or comctqmc");
    if(params.flag_hyf_dc_mode == 3 || params.flag_hyf_dc_mode == 4) {
      if(!params.hyb_func)
        fail("hyf_dc_mode", "screened-W double counting requires dft_xc hybrid");
      if(params.hyf_w_file.empty())
        fail("hyf_w_file", "must not be empty");
      if(input_entries.count("hyf_xc_alpha"))
        GLV::ofs_running << "Warning: hyf_xc_alpha is ignored when hyf_dc_mode uses screened-W tensor (alpha is read from W tensor header)" << std::endl;
    } else if(input_entries.count("hyf_w_file")) {
      GLV::ofs_running << "Warning: hyf_w_file is ignored unless hyf_dc_mode is screened_w_diag or screened_w_full" << std::endl;
    }
    if(params.impurity_solver == "comctqmc") {
      if(params.comctqmc_nproc < 0) fail("comctqmc_nproc", "must be non-negative");
      if(params.warmup < 0) fail("warmup", "must be non-negative");
      if(params.mc_step <= 0) fail("mc_step", "must be positive");
    }

    // 步骤 5：计算第 3 类纯派生量。温度用 K，beta 用 Hartree^-1。
    // 网格保持先截断、奇数再加一；转换前检查范围，避免整数溢出。
    params.beta = GLC::Hartree_to_eV/(params.temperature*GLC::K_BOLTZMAN_EV);
    const double tau_points = 25/(params.temperature*GLC::K_BOLTZMAN_EV);
    const double omega_points = 100/(GLC::PI*params.temperature*GLC::K_BOLTZMAN_EV);
    const int max_points = std::numeric_limits<int>::max() - 1;
    if(!std::isfinite(params.beta) || !std::isfinite(tau_points) || !std::isfinite(omega_points) ||
       tau_points > max_points || omega_points > max_points)
      fail("temperature", "derived imaginary-time/frequency grid exceeds integer range");
    params.n_tau = static_cast<int>(tau_points);
    params.n_omega = static_cast<int>(omega_points);
    if(params.n_tau % 2 == 1) ++params.n_tau;  // n_tau+1 为奇数，满足 Simpson 积分的网格约定。
    if(params.n_omega % 2 == 1) ++params.n_omega;
    params.flag_restart = params.start_charge_step > 1 || params.start_DMFT_step > 1;
    params.warmup_explicit = input_entries.count("warmup") > 0;
    const double beta_eV = params.beta / GLC::Hartree_to_eV;
    if(!input_entries.count("rutgers_nom")) {
      const double auto_nom_d = std::round(6.0 * beta_eV);
      const int auto_nom = (auto_nom_d >= static_cast<double>(params.n_omega))
                         ? params.n_omega
                         : std::max(48, static_cast<int>(auto_nom_d));
      params.rutgers_nom = std::min(params.n_omega, auto_nom);
    } else {
      params.rutgers_nom = std::min(params.n_omega, params.rutgers_nom);
    }

    // 步骤 6：统一输出最终参数。保持原有关键词和值，原始 DMFT.in 不被覆盖。
    // 依赖 DFT 输出的量仍由后续初始化计算；运行步数仍由求解模块维护。
    GLV::ofs_running << "=========== All parameters used in the running time ===========\n"
      << std::setprecision(12)
      << "calculation  " << params.calculation << '\n'
      << "dft_solver  " << params.dft_solver << '\n'
      << "temperature  " << params.temperature << '\n'
      << "magnetism  " << params.magnetism << '\n'
      << "impurity_solver  " << params.impurity_solver << '\n'
      << "interaction_type  " << params.interaction_type << '\n'
      << "double_counting  " << params.double_counting << '\n';
    if(params.double_counting == "nominal") GLV::ofs_running << "nf  " << params.nf << '\n';
    GLV::ofs_running
      << "projection_window  " << params.projection_window[0] << "  " << params.projection_window[1] << '\n'
      << "dos_window  " << params.dos_window[0] << "  " << params.dos_window[1] << '\n'
      << "max_charge_step  " << params.max_charge_step << '\n'
      << "max_dmft_step  " << params.max_dmft_step << '\n'
      << "dmft_step_first  " << params.dmft_step_first << '\n'
      << "max_dft_step  " << params.max_dft_step << '\n'
      << "delta_sigma  " << params.delta_sigma << '\n'
      << "delta_rho  " << params.delta_rho << '\n'
      << "mixing_step  " << params.mixing_step << '\n'
      << "charge_mix_param  " << params.charge_mix_param << '\n'
      << "sigma_mix  " << params.sigma_mix << '\n'
      << "sigma_mix_mode  " << params.sigma_mix_mode << '\n'
      << "mc_max_scale  " << params.mc_max_scale << '\n'
      << "mc_step  " << params.mc_step << '\n';
    if(params.impurity_solver == "rutgers-cthyb") {
      if(params.warmup_explicit) GLV::ofs_running << "warmup  " << params.warmup << '\n';
      GLV::ofs_running
        << "rutgers_nom  " << params.rutgers_nom << '\n'
        << "rutgers_aom  " << params.rutgers_aom << '\n'
        << "rutgers_global_flip  " << params.rutgers_global_flip << '\n'
        << "rutgers_svd_lmax  " << params.rutgers_svd_lmax << '\n'
        << "rutgers_svd_l  " << params.rutgers_svd_l << '\n';
      if(params.rutgers_seed_base >= 0)
        GLV::ofs_running << "rutgers_seed_base  " << params.rutgers_seed_base << '\n';
    }
    if(params.impurity_solver == "comctqmc") GLV::ofs_running
      << "comctqmc_nproc  " << params.comctqmc_nproc << '\n'
      << "warmup  " << params.warmup << '\n'
      << "comctqmc_exe  " << params.comctqmc_exe << '\n'
      << "comctqmc_evalsim  " << params.comctqmc_evalsim << '\n'
      << "comctqmc_launcher  " << params.comctqmc_launcher << '\n';
    GLV::ofs_running
      << "local_symmetry  " << params.local_symmetry << '\n'
      << "projector  " << params.projector << '\n'
      << "projection_weight  " << params.projection_weight << '\n'
      << "projection_min_weight  " << params.projection_min_weight << '\n';
    if(params.projection_weight == "cwf") GLV::ofs_running
      << "cwf_ep0  " << params.cwf_ep0 << " eV relative to E_F\n"
      << "cwf_ep1  " << params.cwf_ep1 << " eV relative to E_F\n"
      << "cwf_t  " << params.cwf_t << " eV\n";
    const char* hyf_dc_mode_str = "jacob";
    if(params.flag_hyf_dc_mode == 2) hyf_dc_mode_str = "jacob_dp";
    else if(params.flag_hyf_dc_mode == 3) hyf_dc_mode_str = "screened_w_diag";
    else if(params.flag_hyf_dc_mode == 4) hyf_dc_mode_str = "screened_w_full";
    GLV::ofs_running
      << "hyf_xc_alpha  " << params.hyf_xc_alpha << '\n'
      << "hyf_dc_mode  " << hyf_dc_mode_str << '\n'
      << "hyf_dc_shift_d  " << params.hyf_dc_shift_d << " eV\n"
      << "hyf_dc_shift_p  " << params.hyf_dc_shift_p << " eV\n";
    if(params.flag_hyf_dc_mode == 3 || params.flag_hyf_dc_mode == 4)
      GLV::ofs_running << "hyf_w_file  " << params.hyf_w_file << '\n';
    GLV::ofs_running
      << "restart  " << params.start_charge_step << " " << params.start_DMFT_step << " "
      << params.last_charge_step << " " << params.last_DMFT_step << '\n'
      << "===============================================================\n" << std::endl;
    return true;
  }

  std::string input_info::strtolower(std::string in_str)
  {
    // 按值传入，只修改字符串副本；tolower 要求字符先转换为 unsigned char。
    for(char& c : in_str)
      c = std::tolower(static_cast<unsigned char>(c));

    return in_str;
  }
}

// Parameter metadata and logging can later share a lightweight definition table.
