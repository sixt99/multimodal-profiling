// Official Ascend C Conv3D API; no ops-nn kernel dispatch or patched SDK headers.
#include <algorithm>
#include <cstdint>
#include <memory>
#include "acl/acl.h"
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ > 0 && __NPU_ARCH__ != 2201
#error "The Conv3D adapter requires the Atlas A2/A3 architecture (2201)."
#endif
// The ASC compiler also parses this file for the host. CANN's Conv3D
// implementation refers to helper types that exist only in its device pass.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#include "lib/conv/conv3d/conv3d_api.h"
#endif
#include "lib/conv/conv3d/conv3d_tiling.h"
#include "tiling/platform/platform_ascendc.h"

struct Grid {
    uint64_t batch, ci, di, hi, wi, co, dout, hout, wout;
    uint32_t channelTile, rowTile, channelTiles, rowTiles, cores;
    uint64_t tasks;
};

template<class T, class B>
__global__ __aicore__ __attribute__((aic)) void Conv3dKernel(GM_ADDR input, GM_ADDR weight, GM_ADDR output,
                                     GM_ADDR bias, AscendC::tiling::TConv3DApiTiling tiling, Grid grid)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    using X = ConvApi::ConvType<AscendC::TPosition::GM, ConvCommonApi::ConvFormat::NDC1HWC0, T>;
    using W = ConvApi::ConvType<AscendC::TPosition::GM, ConvCommonApi::ConvFormat::FRACTAL_Z_3D, T>;
    using Bias = ConvApi::ConvType<AscendC::TPosition::GM, ConvCommonApi::ConvFormat::ND, B>;
    AscendC::GlobalTensor<T> x, w, y;
    AscendC::GlobalTensor<B> b;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    if (bias) b.SetGlobalBuffer(reinterpret_cast<__gm__ B*>(bias));
    for (uint64_t task = AscendC::GetBlockIdx(); task < grid.tasks; task += AscendC::GetBlockNum()) {
        uint64_t index = task;
        const uint64_t row = (index % grid.rowTiles) * grid.rowTile;
        index /= grid.rowTiles;
        const uint64_t co = (index % grid.channelTiles) * grid.channelTile;
        index /= grid.channelTiles;
        const uint64_t d = index % grid.dout, n = index / grid.dout;
        const uint64_t rows = grid.hout - row < grid.rowTile ? grid.hout - row : grid.rowTile;
        const uint64_t channels = grid.co - co < grid.channelTile ? grid.co - co : grid.channelTile;
        AscendC::TPipe pipe;
        Conv3dApi::Conv3D<X, W, X, Bias> conv;
        conv.Init(&tiling);
        // Offsets address NDC1HWC0 and FRACTAL_Z_3D; strides retain original Co.
        // The API subtracts the core's starting D/H from its load offsets.
        // Supply a GM base already advanced to that core's input region.
        conv.SetInput(x[(n * grid.di + d) * grid.ci * grid.hi * grid.wi
                        + row * grid.wi * 16]);
        conv.SetWeight(w[co * 16]);
        if (bias) conv.SetBias(b[co]);
        conv.SetInputStartPosition(d, row * grid.wout);
        conv.SetSingleOutputShape(channels, 1, rows * grid.wout);
        conv.IterateAll(y[(n * grid.dout + d) * grid.co * grid.hout * grid.wout
                         + co * grid.hout * grid.wout + row * grid.wout * 16]);
        conv.End();
    }
#endif
}

struct Plan {
    AscendC::tiling::TConv3DApiTiling tiling{};
    Grid grid{};
    int dtype;
};

extern "C" int Conv3dAscendcPrepare(const int64_t* x, const int64_t* w, int dtype,
                                    bool bias, void** result, uint32_t* info)
{
    if (!result || !info || !x || !w) return 1;
    *result = nullptr;
    for (int i = 0; i < 5; ++i)
        if (x[i] <= 0 || w[i] <= 0 || x[i] > 65535 || w[i] > 65535) return 1;
    if (x[1] != w[1] || x[1] % 16 || w[0] % 16 ||
        x[2] < w[2] || x[3] < w[3] || x[4] < w[4]) return 1;
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform || !platform->GetCoreNumAic() || (dtype != ACL_BF16 && dtype != ACL_FLOAT16)) return 1;
    auto plan = std::make_unique<Plan>();
    plan->dtype = dtype;
    Grid& g = plan->grid;
    g = {uint64_t(x[0]), uint64_t(x[1]), uint64_t(x[2]), uint64_t(x[3]), uint64_t(x[4]),
         uint64_t(w[0]), uint64_t(x[2]-w[2]+1), uint64_t(x[3]-w[3]+1), uint64_t(x[4]-w[4]+1)};
    g.cores = platform->GetCoreNumAic();
    // Whole-W tiles; split depth first, then channels and output rows to expose parallelism.
    const auto ceildiv = [](uint64_t a, uint64_t b) { return (a + b - 1) / b; };
    const uint64_t channelParts = std::min(g.co / 16, ceildiv(g.cores, g.batch * g.dout));
    g.channelTile = ceildiv(g.co / 16, channelParts) * 16;
    g.channelTiles = ceildiv(g.co, g.channelTile);
    const uint64_t rowParts = std::min(g.hout, ceildiv(g.cores, g.batch * g.dout * g.channelTiles));
    g.rowTile = ceildiv(g.hout, rowParts);
    g.rowTiles = ceildiv(g.hout, g.rowTile);
    g.tasks = g.batch * g.dout * g.channelTiles * g.rowTiles;
    if (g.tasks > UINT32_MAX) return 1;
    Conv3dTilingApi::Conv3dTiling api(*platform);
    using namespace ConvCommonApi;
    const auto type = dtype == ACL_BF16 ? ConvDtype::BF16 : ConvDtype::FLOAT16;
    api.SetGroups(1);
    api.SetOrgInputShape(g.ci, g.di, g.hi, g.wi);
    api.SetOrgWeightShape(g.co, w[2], w[3], w[4]);
    api.SetSingleWeightShape(g.ci, w[2], w[3], w[4]);
    api.SetSingleOutputShape(g.channelTile, 1, g.rowTile * g.wout);
    api.SetStride(1, 1, 1);
    api.SetDilation(1, 1, 1);
    api.SetPadding(0, 0, 0, 0, 0, 0);
    api.SetInputType(TPosition::GM, ConvCommonApi::ConvFormat::NDC1HWC0, type);
    api.SetWeightType(TPosition::GM, ConvCommonApi::ConvFormat::FRACTAL_Z_3D, type);
    api.SetOutputType(TPosition::CO1, ConvCommonApi::ConvFormat::NDC1HWC0, type);
    if (bias) api.SetBiasType(TPosition::GM, ConvCommonApi::ConvFormat::ND,
                            dtype == ACL_BF16 ? ConvDtype::FLOAT32 : ConvDtype::FLOAT16);
    // The plain-struct overload in affected SDKs serializes basic and decision
    // fields separately, so the second copy clears the basic geometry. Build
    // the complete optiling object first and serialize it only once.
    optiling::TConv3DApiTiling hostTiling;
    if (api.GetTiling(hostTiling) == -1) return 2;
    hostTiling.SaveToBuffer(&plan->tiling, sizeof(plan->tiling));
    if (!plan->tiling.singleCoreCo || !plan->tiling.singleCoreDo ||
        !plan->tiling.singleCoreM) return 3;
    info[0] = info[1] = g.cores;
    info[2] = static_cast<uint32_t>(g.tasks);
    info[3] = std::min<uint64_t>(g.cores, g.tasks);
    *result = plan.release();
    return ACL_SUCCESS;
}

extern "C" int Conv3dAscendcRun(void* handle, void* x, void* w, void* y, void* b, aclrtStream stream)
{
    auto& p = *static_cast<Plan*>(handle);
    if (p.dtype == ACL_BF16)
        Conv3dKernel<bfloat16_t, float><<<p.grid.cores, nullptr, stream>>>(
            static_cast<uint8_t*>(x), static_cast<uint8_t*>(w), static_cast<uint8_t*>(y),
            static_cast<uint8_t*>(b), p.tiling, p.grid);
    else
        Conv3dKernel<half, half><<<p.grid.cores, nullptr, stream>>>(
            static_cast<uint8_t*>(x), static_cast<uint8_t*>(w), static_cast<uint8_t*>(y),
            static_cast<uint8_t*>(b), p.tiling, p.grid);
    return ACL_SUCCESS;
}

extern "C" void Conv3dAscendcDestroy(void* handle) { delete static_cast<Plan*>(handle); }
