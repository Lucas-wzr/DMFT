#include "../src/solver/screened_w_dc.h"
#include "../src/para/input.h"
#include "../src/global_variables.h"

#include <Eigen/Dense>

#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

using DFT_plus_DMFT::Matrix;
using Complex = std::complex<double>;

namespace
{
  void check(const bool condition, const std::string& message)
  {
    if(!condition)
      throw std::runtime_error(message);
  }

  template <typename Function>
  void expect_throw(Function function, const std::string& message)
  {
    try
    {
      function();
    }
    catch(const std::exception&)
    {
      return;
    }
    throw std::runtime_error(message);
  }

  void write_w_file(
      const std::string& path,
      int M,
      const std::string& axes,
      int site_or_neg1,
      double u_eV,
      double j_eV,
      double alpha,
      const std::vector<Complex>& tensor,
      const Matrix& n_ref)
  {
    std::ofstream f(path.c_str());
    check(bool(f), "open temporary W file");
    f << std::setprecision(17);
    f << "W" << M << "v1 eV unscaled chemists_mabp " << axes;
    if(site_or_neg1 >= 0) f << ' ' << site_or_neg1;
    f << ' ' << u_eV << ' ' << j_eV << ' ' << alpha << '\n';
    for(std::size_t i = 0; i < tensor.size(); ++i)
      f << i << ' ' << tensor[i].real() << ' ' << tensor[i].imag() << '\n';
    for(int r = 0; r < M; ++r)
      for(int c = 0; c < M; ++c)
        f << (r * M + c) << ' ' << n_ref(r, c).real() << ' ' << n_ref(r, c).imag() << '\n';
  }
}

int main()
{
  char tpl[] = "/tmp/dmft-screened-w-dc-XXXXXX";
  const char* dir = mkdtemp(tpl);
  if(dir == nullptr) return 1;
  const std::string root(dir);
  check(chdir(root.c_str()) == 0, "enter temp dir");
  GLV::ofs_running.open("running.log");
  GLV::ofs_debug.open("debug.log");

  // 1) W5v1 (8-token header): exact equivalence of D3 and D2 in the two-parameter (U_sr, J_sr) limit
  {
    const int M = 5;
    const double U_sr = 22.0, J_sr = 0.9, alpha = 0.25;
    std::vector<Complex> W(625, Complex(0.0, 0.0));
    for(int a = 0; a < M; ++a)
    {
      W[((a * M + a) * M + a) * M + a] = U_sr;
      for(int b = 0; b < M; ++b)
        if(a != b) W[((a * M + b) * M + b) * M + a] = J_sr;
    }
    Matrix n_occ = Matrix::Zero(M, M);
    const double diag_vals[5] = {0.98, 0.96, 0.62, 0.97, 0.66};
    for(int m = 0; m < M; ++m) n_occ(m, m) = diag_vals[m];

    write_w_file("main_A.txt", M, "xy,yz,z2,xz,x2-y2", -1, U_sr, J_sr, alpha, W, n_occ);
    const std::string resolved = DMFT::screened_w_dc::resolve_w_file_path("main_A.txt", 0, 0, 1);
    check(resolved == "main_A.txt", "single-impurity fallback path");

    const auto w = DMFT::screened_w_dc::read_w_tensor(resolved, 5);
    check(w.dim == 5 && w.header_site == -1, "W5v1 metadata");

    const auto r_d2 = DMFT::screened_w_dc::evaluate_screened_w_dc(w, n_occ, false, 1, 2);
    const auto r_d3 = DMFT::screened_w_dc::evaluate_screened_w_dc(w, n_occ, true, 1, 2);
    check((r_d2.used_add_eV - r_d3.used_add_eV).cwiseAbs().maxCoeff() < 1.0e-13,
          "D3 reduces identically to D2 in two-parameter spherical limit");

    // Verify cubic t2g / eg degeneracy after symmetry_operation_matrix
    check(std::abs(r_d3.used_add_eV(0, 0) - r_d3.used_add_eV(1, 1)) < 1.0e-14 &&
          std::abs(r_d3.used_add_eV(0, 0) - r_d3.used_add_eV(3, 3)) < 1.0e-14 &&
          std::abs(r_d3.used_add_eV(2, 2) - r_d3.used_add_eV(4, 4)) < 1.0e-14,
          "cubic d-shell t2g/eg symmetry projection");

    expect_throw([&] { DMFT::screened_w_dc::read_w_tensor("main_A.txt", 7); },
                 "dimension mismatch must fail");
    expect_throw([&] { DMFT::screened_w_dc::resolve_w_file_path("main_A.txt", 0, 0, 2); },
                 "shared single file across multiple correlated impurities must fail");
  }

  // 2) W7v1 (9-token header with site index & off-diagonal Hermitian occupation matrix)
  {
    const int M = 7;
    const double U_sr = 19.15, J_sr = 0.60, alpha = 0.25;
    std::vector<Complex> W(2401, Complex(0.0, 0.0));
    for(int a = 0; a < M; ++a)
    {
      W[((a * M + a) * M + a) * M + a] = U_sr;
      for(int b = 0; b < M; ++b)
        if(a != b) W[((a * M + b) * M + b) * M + a] = J_sr;
    }
    // Add a Hermitian anisotropic off-diagonal exchange coupling (m=0, a=0, b=1, p=0) + conj (m=0, a=1, b=0, p=0)
    W[((0 * M + 0) * M + 1) * M + 0] = Complex(1.2, -0.4);
    W[((0 * M + 1) * M + 0) * M + 0] = Complex(1.2,  0.4);
    // And off-diagonal matrix element producing off-diagonal raw_add_eV(0, 1) and raw_add_eV(1, 0)
    W[((0 * M + 0) * M + 0) * M + 1] = Complex(0.5,  0.1);
    W[((1 * M + 0) * M + 0) * M + 0] = Complex(0.5, -0.1);

    Matrix n_occ = Matrix::Zero(M, M);
    for(int m = 0; m < M; ++m) n_occ(m, m) = 0.06 * (m + 1);
    n_occ(0, 1) = Complex(0.08, 0.03);
    n_occ(1, 0) = std::conj(n_occ(0, 1));

    write_w_file("main_A_impurity0.txt", M, "-3,-2,-1,0,1,2,3", 2, U_sr, J_sr, alpha, W, n_occ);
    write_w_file("main_A_impurity1.txt", M, "-3,-2,-1,0,1,2,3", 3, U_sr, J_sr, alpha, W, n_occ);

    const std::string p0 = DMFT::screened_w_dc::resolve_w_file_path("main_A.txt", 0, 2, 2);
    const std::string p1 = DMFT::screened_w_dc::resolve_w_file_path("main_A.txt", 1, 3, 2);
    check(p0 == "main_A_impurity0.txt" && p1 == "main_A_impurity1.txt",
          "per-impurity W file resolution");

    const auto w7 = DMFT::screened_w_dc::read_w_tensor(p0, 7);
    check(w7.dim == 7 && w7.header_site == 2, "W7v1 9-token header parsing");

    const auto r_d2 = DMFT::screened_w_dc::evaluate_screened_w_dc(w7, n_occ, false, 0, 3);
    const auto r_d3 = DMFT::screened_w_dc::evaluate_screened_w_dc(w7, n_occ, true, 0, 3);
    check(r_d3.archive_n_diff < 1.0e-14, "archive occupation agreement");
    check(r_d3.herm_err_eV < 1.0e-13, "Hermiticity of raw D3 matrix");
    check(r_d3.offdiag_fro_eV > 1.0e-3, "off-diagonal Fock norm recorded");
    check(std::abs(r_d3.used_add_eV(0, 0).real() - r_d2.used_add_eV(0, 0).real()) > 1.0e-2,
          "off-diagonal occupation contraction shifts diagonal D3 level relative to D2");
    check(std::abs(r_d3.used_add_eV(0, 1)) == 0.0 && std::abs(r_d3.used_add_eV(0, 0).imag()) == 0.0,
          "used_add_eV is strictly real diagonal for diagonal-bath solvers");

    Matrix bad_n = n_occ;
    bad_n(0, 1) = Complex(0.2, 0.5);
    expect_throw([&] { DMFT::screened_w_dc::evaluate_screened_w_dc(w7, bad_n, true, 0, 3); },
                 "non-Hermitian occupation matrix must fail");
  }

  // 3) input_info::read() validation for hyf_dc_mode and hyf_w_file
  {
    {
      std::ofstream f("DMFT.in");
      f << "temperature 300\n"
        << "double_counting nominal\n"
        << "nf 8.0\n"
        << "dft_xc hybrid\n"
        << "hyf_dc_mode screened_w_full\n"
        << "hyf_w_file Custom_W.txt\n";
    }
    DMFT::input_info in;
    check(in.read(), "read screened_w_full DMFT.in");
    check(in.get().hyb_func && in.get().flag_hyf_dc_mode == 4, "flag_hyf_dc_mode == 4");
    check(in.get().hyf_w_file == "Custom_W.txt", "hyf_w_file preserves case");

    {
      std::ofstream f("DMFT.in");
      f << "temperature 300\n"
        << "dft_xc hybrid\n"
        << "hyf_dc_mode d2\n";
    }
    DMFT::input_info in2;
    check(in2.read(), "read d2 alias DMFT.in");
    check(in2.get().flag_hyf_dc_mode == 3 && in2.get().hyf_w_file == "main_A.txt",
          "d2 alias and default main_A.txt");
  }

  GLV::ofs_running.close();
  GLV::ofs_debug.close();
  std::remove("main_A.txt");
  std::remove("main_A_impurity0.txt");
  std::remove("main_A_impurity1.txt");
  std::remove("DMFT.in");
  std::remove("running.log");
  std::remove("debug.log");
  check(chdir("/tmp") == 0, "leave temp dir");
  rmdir(dir);

  std::cout << "screened-W double-counting tests passed\n";
  return 0;
}
