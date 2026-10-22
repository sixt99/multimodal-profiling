#pragma once

#include <cstdint>

namespace Conv3dCatlassConfig {

// L0 template order is M, K, N. Stage counts remain L1A=L1B=L0C=1,
// L0A=L0B=2. Keep each L1 K block an exact multiple of the L0 K tile.
template<uint32_t M, uint32_t Ci1, uint32_t K, uint32_t N>
struct Tiles {
    static constexpr uint32_t m = M, ci1 = Ci1, k = K, n = N;
    static_assert((Ci1 * 16) % K == 0, "L0 K must divide every L1 kernel-plane block");
    static_assert(uint64_t(M) * K * 2 * 2 <= 64 * 1024, "L0A overflow");
    static_assert(uint64_t(K) * N * 2 * 2 <= 64 * 1024, "L0B overflow");
    static_assert(uint64_t(M) * N * 4 <= 128 * 1024, "L0C overflow");

    static constexpr uint64_t L1Bytes(uint64_t hi, uint64_t wi, uint64_t wo,
                                      uint64_t kh, uint64_t kw)
    {
        // Match BlockConv's allocation, including input halo and FP32 bias.
        const uint64_t haloHi = M / wo + 1 + kh;
        const uint64_t loadedHi = haloHi < hi ? haloHi : hi;
        return uint64_t(Ci1) * loadedHi * wi * 16 * 2 +
               uint64_t(Ci1) * kh * kw * 16 * N * 2 + uint64_t(N) * 4;
    }
};

using Large = Tiles<128, 4, 64, 128>;
using Medium = Tiles<64, 1, 16, 64>;
using Small = Tiles<16, 1, 16, 16>;
enum class Profile { Large, Medium, Small, Unsupported };

inline Profile Select(const int64_t* x, const int64_t* w)
{
    const uint64_t hi = x[3], wi = x[4], kh = w[3], kw = w[4];
    if (!hi || !wi || !kh || !kw || hi < kh || wi < kw) return Profile::Unsupported;
    const uint64_t wo = wi - kw + 1, hw = (hi - kh + 1) * wo;
    // Aligned channel groups avoid an L1 K tile straddling input depth planes.
    if (x[1] % 64 == 0 && w[0] >= 128 && hw >= 128 &&
        Large::L1Bytes(hi, wi, wo, kh, kw) < 512 * 1024) return Profile::Large;
    if (w[0] >= 64 && hw >= 32 &&
        Medium::L1Bytes(hi, wi, wo, kh, kw) < 512 * 1024) return Profile::Medium;
    if (Small::L1Bytes(hi, wi, wo, kh, kw) < 512 * 1024) return Profile::Small;
    return Profile::Unsupported;
}

} // namespace Conv3dCatlassConfig
