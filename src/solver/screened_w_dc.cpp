#include "screened_w_dc.h"
#include "../constants.h"
#include "../para/correlated_atoms.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace
{
  void split_stem_ext(
      const std::string& path,
      std::string& dir_prefix,
      std::string& stem,
      std::string& ext)
  {
    const std::size_t slash = path.find_last_of("/\\");
    std::string filename = path;
    if(slash == std::string::npos){
      dir_prefix.clear();
    }else{
      dir_prefix = path.substr(0, slash + 1);
      filename = path.substr(slash + 1);
    }
    const std::size_t dot = filename.find_last_of('.');
    if(dot == std::string::npos || dot == 0){
      stem = filename;
      ext.clear();
    }else{
      stem = filename.substr(0, dot);
      ext = filename.substr(dot);
    }
  }

  bool file_readable(const std::string& path)
  {
    return !path.empty() && (access(path.c_str(), R_OK) == 0);
  }

  int parse_strict_int(const std::string& text, const std::string& context)
  {
    errno = 0;
    char* end = nullptr;
    const long val = std::strtol(text.c_str(), &end, 10);
    if(end == text.c_str() || *end != '\0' || errno == ERANGE ||
       val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max())
      throw std::runtime_error("Invalid integer '" + text + "' in " + context);
    return static_cast<int>(val);
  }

  double parse_strict_double(const std::string& text, const std::string& context)
  {
    errno = 0;
    char* end = nullptr;
    const double val = std::strtod(text.c_str(), &end);
    if(end == text.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(val))
      throw std::runtime_error("Invalid real number '" + text + "' in " + context);
    return val;
  }

  int parse_magic_dim(const std::string& magic, const std::string& path)
  {
    // Format: W<M>v1, e.g. W3v1, W5v1, W7v1
    if(magic.size() < 4 || magic[0] != 'W' || magic.substr(magic.size() - 2) != "v1")
      throw std::runtime_error("Unsupported screened-W magic '" + magic + "' in " + path + " (expected W<M>v1)");
    const std::string dim_str = magic.substr(1, magic.size() - 3);
    const int dim = parse_strict_int(dim_str, "magic header of " + path);
    if(dim <= 0 || dim > 32)
      throw std::runtime_error("Invalid orbital dimension in magic '" + magic + "' of " + path);
    return dim;
  }

  int count_csv_items(const std::string& csv)
  {
    if(csv.empty()) return 0;
    int count = 1;
    for(std::size_t i = 0; i < csv.size(); ++i){
      if(csv[i] == ','){
        if(i == 0 || i + 1 == csv.size() || csv[i - 1] == ',')
          return -1;
        ++count;
      }
    }
    return count;
  }
}

namespace DMFT
{
  namespace screened_w_dc
  {
    const char* mode_name(int hyf_dc_mode)
    {
      switch(hyf_dc_mode)
      {
        case 1: return "jacob";
        case 2: return "jacob_dp";
        case 3: return "screened_w_diag";
        case 4: return "screened_w_full";
        default: return "unknown";
      }
    }

    bool has_per_impurity_w_file(const std::string& base_path, int ineq, int iatom)
    {
      std::string dir_prefix, stem, ext;
      split_stem_ext(base_path, dir_prefix, stem, ext);
      if(stem.empty()) return false;
      const std::string by_imp = dir_prefix + stem + "_impurity" + std::to_string(ineq) + ext;
      if(file_readable(by_imp)) return true;
      const std::string by_site = dir_prefix + stem + "_site" + std::to_string(iatom) + ext;
      return file_readable(by_site);
    }

    std::string resolve_w_file_path(
        const std::string& base_path,
        int ineq,
        int iatom,
        int n_active_impurities)
    {
      std::string dir_prefix, stem, ext;
      split_stem_ext(base_path, dir_prefix, stem, ext);
      const std::string by_imp = dir_prefix + stem + "_impurity" + std::to_string(ineq) + ext;
      if(file_readable(by_imp)) return by_imp;

      const std::string by_site = dir_prefix + stem + "_site" + std::to_string(iatom) + ext;
      if(file_readable(by_site)) return by_site;

      if(n_active_impurities <= 1 && file_readable(base_path))
        return base_path;

      if(n_active_impurities > 1 && file_readable(base_path))
      {
        throw std::runtime_error(
            "Multiple correlated inequivalent impurities require per-impurity screened-W files ('" +
            by_imp + "' or '" + by_site + "') rather than a single shared '" + base_path + "'");
      }

      throw std::runtime_error(
          "Cannot find screened-W tensor file for impurity " + std::to_string(ineq) +
          " (checked '" + by_imp + "', '" + by_site + "'" +
          (n_active_impurities <= 1 ? (", and '" + base_path + "'") : std::string("")) + ")");
    }

    ScreenedWTensor read_w_tensor(
        const std::string& path,
        int expected_dim)
    {
      std::ifstream f(path.c_str());
      if(!f)
        throw std::runtime_error("Cannot open screened-W tensor file: " + path);

      std::string header_line;
      while(std::getline(f, header_line))
      {
        const std::size_t first = header_line.find_first_not_of(" \t\r");
        if(first != std::string::npos && header_line[first] != '#') break;
      }
      if(!f && header_line.empty())
        throw std::runtime_error("Empty screened-W tensor file: " + path);

      std::istringstream hss(header_line);
      std::vector<std::string> htokens;
      std::string tok;
      while(hss >> tok) htokens.push_back(tok);

      if(htokens.size() != 8 && htokens.size() != 9)
        throw std::runtime_error(
            "Invalid header token count (" + std::to_string(htokens.size()) +
            ", expected 8 or 9) in screened-W file: " + path);

      ScreenedWTensor w;
      w.magic = htokens[0];
      w.dim = parse_magic_dim(w.magic, path);
      if(expected_dim > 0 && w.dim != expected_dim)
        throw std::runtime_error(
            "Screened-W orbital dimension mismatch in " + path + ": file has M=" +
            std::to_string(w.dim) + " (" + w.magic + "), expected M=" + std::to_string(expected_dim));

      const std::string& unit = htokens[1];
      double unit_to_eV = 1.0;
      if(unit == "eV") unit_to_eV = 1.0;
      else if(unit == "Ha" || unit == "Hartree") unit_to_eV = GLC::Hartree_to_eV;
      else throw std::runtime_error("Unsupported energy unit '" + unit + "' in " + path + " (expected eV or Hartree)");

      if(htokens[2] != "unscaled")
        throw std::runtime_error("Unsupported scaling '" + htokens[2] + "' in " + path + " (expected 'unscaled')");
      if(htokens[3] != "chemists_mabp")
        throw std::runtime_error("Unsupported index order '" + htokens[3] + "' in " + path + " (expected 'chemists_mabp')");

      w.axes = htokens[4];
      if(count_csv_items(w.axes) != w.dim)
        throw std::runtime_error("Axes descriptor '" + w.axes + "' does not match M=" + std::to_string(w.dim) + " in " + path);

      std::size_t scalar_offset = 5;
      if(htokens.size() == 9)
      {
        w.header_site = parse_strict_int(htokens[5], "site index of " + path);
        if(w.header_site < 0)
          throw std::runtime_error("Negative site index in header of " + path);
        scalar_offset = 6;
      }

      w.u_sr_eV = parse_strict_double(htokens[scalar_offset], "U_sr of " + path) * unit_to_eV;
      w.j_sr_eV = parse_strict_double(htokens[scalar_offset + 1], "J_sr of " + path) * unit_to_eV;
      w.alpha   = parse_strict_double(htokens[scalar_offset + 2], "alpha of " + path);
      if(!(w.alpha >= 0.0 && w.alpha <= 1.0))
        throw std::runtime_error("Hybrid mixing fraction alpha must lie in [0, 1] in " + path);

      const std::size_t n_tensor = static_cast<std::size_t>(w.dim) * w.dim * w.dim * w.dim;
      const std::size_t n_mat    = static_cast<std::size_t>(w.dim) * w.dim;
      w.tensor_eV.resize(n_tensor);
      w.n_archive.setZero(w.dim, w.dim);

      for(std::size_t i = 0; i < n_tensor; ++i)
      {
        int idx = -1;
        double re = 0.0, im = 0.0;
        if(!(f >> idx >> re >> im) || idx != static_cast<int>(i) || !std::isfinite(re) || !std::isfinite(im))
          throw std::runtime_error("Corrupted or out-of-order W tensor entry at index " + std::to_string(i) + " in " + path);
        w.tensor_eV[i] = std::complex<double>(re * unit_to_eV, im * unit_to_eV);
      }

      for(std::size_t i = 0; i < n_mat; ++i)
      {
        int idx = -1;
        double re = 0.0, im = 0.0;
        if(!(f >> idx >> re >> im) || idx != static_cast<int>(i) || !std::isfinite(re) || !std::isfinite(im))
          throw std::runtime_error("Corrupted or out-of-order archive occupation entry at index " + std::to_string(i) + " in " + path);
        const int r = static_cast<int>(i) / w.dim;
        const int c = static_cast<int>(i) % w.dim;
        w.n_archive(r, c) = std::complex<double>(re, im);
      }

      std::string trailing;
      if(f >> trailing)
        throw std::runtime_error("Unexpected trailing token '" + trailing + "' in " + path);

      return w;
    }

    ScreenedWResult evaluate_screened_w_dc(
        const ScreenedWTensor& w,
        const DFT_plus_DMFT::Matrix& n_occ,
        bool full_contraction,
        int local_sym,
        int corr_L)
    {
      const int M = w.dim;
      if(M <= 0 || n_occ.rows() != M || n_occ.cols() != M)
        throw std::runtime_error("Occupation matrix dimension mismatch in evaluate_screened_w_dc");

      const double n_herm_err = (n_occ - n_occ.adjoint()).cwiseAbs().maxCoeff();
      if(!std::isfinite(n_herm_err) || n_herm_err > 1.0e-8)
        throw std::runtime_error("Non-Hermitian projected occupation matrix in evaluate_screened_w_dc");

      ScreenedWResult res;
      res.fock_k_eV.setZero(M, M);
      res.raw_add_eV.setZero(M, M);
      res.used_add_eV.setZero(M, M);
      res.g_eV = w.alpha * (w.u_sr_eV - w.j_sr_eV);
      res.archive_n_diff = (n_occ - w.n_archive).cwiseAbs().maxCoeff();

      std::complex<double> tr_c(0.0, 0.0);
      std::complex<double> nk_c(0.0, 0.0);
      for(int m = 0; m < M; ++m)
      {
        tr_c += n_occ(m, m);
        for(int p = 0; p < M; ++p)
        {
          std::complex<double> k_mp(0.0, 0.0);
          for(int a = 0; a < M; ++a)
            for(int b = 0; b < M; ++b)
              k_mp += w.tensor_eV[((m * M + a) * M + b) * M + p] * n_occ(a, b);
          res.fock_k_eV(m, p) = k_mp;
          nk_c += n_occ(p, m) * k_mp;
        }
      }

      if(std::abs(tr_c.imag()) > 1.0e-8 || std::abs(nk_c.imag()) > 1.0e-7)
        throw std::runtime_error("Non-real screened Fock exchange energy contraction in evaluate_screened_w_dc");

      const double tr = tr_c.real();
      res.energy_eV = 0.5 * w.alpha * (-nk_c.real() + w.j_sr_eV * tr * tr + (w.u_sr_eV - w.j_sr_eV) * tr);

      if(!full_contraction)
      {
        for(int m = 0; m < M; ++m)
          res.raw_add_eV(m, m) = std::complex<double>(res.g_eV * (0.5 - n_occ(m, m).real()), 0.0);
      }
      else
      {
        for(int m = 0; m < M; ++m)
        {
          for(int p = 0; p < M; ++p)
          {
            const std::complex<double> diag_shift =
                (m == p) ? std::complex<double>(w.j_sr_eV * tr + 0.5 * (w.u_sr_eV - w.j_sr_eV), 0.0)
                         : std::complex<double>(0.0, 0.0);
            res.raw_add_eV(m, p) = w.alpha * (-res.fock_k_eV(m, p) + diag_shift);
          }
        }
      }

      res.herm_err_eV = (res.raw_add_eV - res.raw_add_eV.adjoint()).cwiseAbs().maxCoeff();
      double off_norm2 = 0.0;
      for(int m = 0; m < M; ++m)
        for(int p = 0; p < M; ++p)
          if(m != p) off_norm2 += std::norm(res.raw_add_eV(m, p));
      res.offdiag_fro_eV = std::sqrt(off_norm2);

      // Project onto real diagonal for the diagonal-bath impurity interface and apply local crystal-field symmetry
      for(int m = 0; m < M; ++m)
        res.used_add_eV(m, m) = std::complex<double>(res.raw_add_eV(m, m).real(), 0.0);

      DFT_output::atoms_info::symmetry_operation_matrix<std::complex<double>>(
          local_sym, corr_L, M, res.used_add_eV.data());

      for(int m = 0; m < M; ++m)
        res.used_add_eV(m, m) = std::complex<double>(res.used_add_eV(m, m).real(), 0.0);

      return res;
    }
  }
}
