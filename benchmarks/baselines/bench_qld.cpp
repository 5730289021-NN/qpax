// Time eigen-qld (QLD::solve looped over the batch) on the dumped problems.
// usage: bench_qld problems_neqN.bin x_out.bin
// Build with the CMakeLists.txt next to this file; see README.md here.
#include <eigen-qld/QLD.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace Eigen;
using RowMat = Matrix<double, Dynamic, Dynamic, RowMajor>;

int main(int argc, char ** argv)
{
  std::ifstream f(argv[1], std::ios::binary);
  int hdr[4];
  f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
  const int B = hdr[0], NX = hdr[1], NEQ = hdr[2], NCON = hdr[3];
  auto readv = [&](size_t n) {
    std::vector<double> v(n);
    f.read(reinterpret_cast<char *>(v.data()), n * sizeof(double));
    return v;
  };
  auto Q = readv((size_t)B * NX * NX), q = readv((size_t)B * NX), A = readv((size_t)B * NEQ * NX),
       b = readv((size_t)B * NEQ), G = readv((size_t)B * NCON * NX), h = readv((size_t)B * NCON);

  // Map each problem once (row-major input -> Eigen column-major copies) outside the timed loop.
  std::vector<MatrixXd> Qs(B), As(B), Gs(B);
  std::vector<VectorXd> qs(B), bs(B), hs(B);
  for(int i = 0; i < B; ++i)
  {
    Qs[i] = Map<RowMat>(&Q[(size_t)i * NX * NX], NX, NX);
    As[i] = Map<RowMat>(&A[(size_t)i * NEQ * NX], NEQ, NX);
    Gs[i] = Map<RowMat>(&G[(size_t)i * NCON * NX], NCON, NX);
    qs[i] = Map<VectorXd>(&q[(size_t)i * NX], NX);
    bs[i] = Map<VectorXd>(&b[(size_t)i * NEQ], NEQ);
    hs[i] = Map<VectorXd>(&h[(size_t)i * NCON], NCON);
  }
  const VectorXd xl = VectorXd::Constant(NX, -1e10), xu = VectorXd::Constant(NX, 1e10);

  QLD qld(NX, NEQ, NCON);
  RowMat X(B, NX);
  for(int n : {1, 8, 64, 512, 4096})
  {
    int ok = 0;
    auto run = [&]() {
      ok = 0;
      for(int i = 0; i < n; ++i)
      {
        ok += qld.solve(Qs[i], qs[i], As[i], bs[i], Gs[i], hs[i], xl, xu);
        X.row(i) = qld.result().transpose();
      }
    };
    run(); // warmup
    std::vector<double> ts;
    for(int r = 0; r < 3; ++r)
    {
      auto t = std::chrono::steady_clock::now();
      run();
      ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    std::sort(ts.begin(), ts.end());
    std::printf("qld neq=%d batch=%5d ms=%9.3f solved=%5.1f%%\n", NEQ, n, ts[1], 100.0 * ok / n);
  }
  std::ofstream(argv[2], std::ios::binary).write(reinterpret_cast<const char *>(X.data()), sizeof(double) * B * NX);
}
