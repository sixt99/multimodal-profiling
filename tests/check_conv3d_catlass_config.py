"""Check production tile selection and buffer budgets without a CANN runtime."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="catlass_config_") as directory:
    source = Path(directory) / "config.cpp"
    source.write_text(r'''
#include <cassert>
#include <algorithm>
#include <initializer_list>
#include "conv3d_catlass_config.hpp"
using namespace Conv3dCatlassConfig;

int main() {
    int64_t x[] = {1, 1024, 20, 42, 130};
    int64_t w[] = {2048, 1024, 3, 3, 3};
    assert(Select(x, w) == Profile::Large);
    // Narrow channels use the medium/small profiles rather than mostly empty tiles.
    w[0] = 64;
    assert(Select(x, w) == Profile::Medium);
    w[0] = 16;
    assert(Select(x, w) == Profile::Small);
    w[0] = 2048;
    x[1] = w[1] = 80; // Not a multiple of the large profile's 64 input channels.
    assert(Select(x, w) == Profile::Medium);
    x[1] = w[1] = 1024;
    x[4] = 1000;
    assert(Select(x, w) == Profile::Medium); // Large profile exceeds L1.
    x[4] = 4000;
    assert(Select(x, w) == Profile::Small); // Medium also exceeds L1.
    x[4] = 6000;
    assert(Select(x, w) == Profile::Unsupported);

    for (int64_t ci : {16, 32, 64, 80, 128, 1024})
    for (int64_t co : {16, 64, 128, 2048})
    for (int64_t hi : {8, 42, 256})
    for (int64_t wi : {18, 130, 1000, 4000, 6000})
    for (int64_t kh : {1, 3, 7})
    for (int64_t kw : {1, 3, 7}) {
        x[1] = w[1] = ci; w[0] = co;
        x[3] = hi; x[4] = wi; w[3] = kh; w[4] = kw;
        const auto profile = Select(x, w);
        uint64_t m=0, c=0, k=0, n=0;
        switch (profile) {
            case Profile::Large: m=128; c=4; k=64; n=128; break;
            case Profile::Medium: m=64; c=1; k=16; n=64; break;
            case Profile::Small: m=16; c=1; k=16; n=16; break;
            default: continue;
        }
        // Independent BlockConv allocation calculation, with FP32 bias as worst case.
        const uint64_t wo = wi - kw + 1;
        const uint64_t loadedHi = std::min<uint64_t>(hi, m / wo + 1 + kh);
        const uint64_t fmap = c * loadedHi * wi * 16 * 2;
        const uint64_t filter = c * kh * kw * 16 * n * 2;
        assert(fmap + filter + n * 4 < 512 * 1024);
        assert(m * k * 2 * 2 <= 64 * 1024);
        assert(k * n * 2 * 2 <= 64 * 1024);
        assert(m * n * 4 <= 128 * 1024);
        assert((kh * kw * c * 16) % k == 0);
        assert((ci / 16) % c == 0);
    }
}
''')
    executable = Path(directory) / "config"
    subprocess.run([
        "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-I", str(root / "benchmark/convolution/conv3d_catlass"),
        str(source), "-o", str(executable),
    ], check=True)
    subprocess.run([str(executable)], check=True)
print("PASS: CATLASS profile selection, K alignment and buffer budgets across 3240 shapes")
