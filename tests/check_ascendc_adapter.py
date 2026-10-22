"""CPU emulation checks adapter partitioning and packed offsets, not SDK arithmetic/performance."""
from pathlib import Path
import re
import os
import subprocess
import tempfile

plugin = Path(__file__).resolve().parents[1] / "benchmark/convolution/conv3d_ascendc/conv3d_ascendc_plugin.cpp"
original = plugin.read_text()
source = original
source = re.sub(r'^#include "[^\n]+"\n', '', source, flags=re.M)
source = source.replace('__global__', '').replace('__aicore__', '').replace('__gm__', '').replace('__attribute__((aic))', '')
source = re.sub(r'<<<[^\n]+>>>', '', source)
stub = r'''
#include <cassert>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <vector>
using GM_ADDR=void*;using aclrtStream=void*;
constexpr int ACL_SUCCESS=0,ACL_BF16=2,ACL_FLOAT16=1;
using half=float;using bfloat16_t=float;
namespace AscendC {
enum class TPosition {GM,CO1};
inline unsigned block=0, cores=1;
inline std::vector<unsigned> writes;
inline float* outputBase;
inline unsigned GetBlockIdx(){return block;}
inline unsigned GetBlockNum(){return cores;}
struct TPipe {};
template<class T> struct GlobalTensor {
    using Type=T;T* ptr=nullptr;
    void SetGlobalBuffer(T* p){ptr=p;}
    GlobalTensor operator[](size_t i)const{return {ptr+i};}
};
namespace tiling {struct TConv3DApiTiling {uint64_t ci,di,hi,wi,co,kd,kh,kw,ho,wo;};}
}
namespace ConvCommonApi {
using TPosition=AscendC::TPosition;
enum class ConvFormat {NDC1HWC0,FRACTAL_Z_3D,ND};
enum class ConvDtype {BF16,FLOAT16,FLOAT32};
}
using ConvFormat=ConvCommonApi::ConvFormat;
namespace platform_ascendc {
struct PlatformAscendC {unsigned GetCoreNumAic(){return AscendC::cores;}};
struct PlatformAscendCManager {static PlatformAscendC* GetInstance(){static PlatformAscendC p;return &p;}};
}
namespace ConvApi {
template<AscendC::TPosition,ConvFormat,class T>struct ConvType {using Type=T;};
}
namespace Conv3dTilingApi {
struct Conv3dTiling {
    AscendC::tiling::TConv3DApiTiling t{};
    Conv3dTiling(platform_ascendc::PlatformAscendC&){}
    void SetGroups(int g){assert(g==1);}
    void SetOrgInputShape(uint64_t ci,uint64_t d,uint64_t h,uint64_t w){t.ci=ci;t.di=d;t.hi=h;t.wi=w;}
    void SetOrgWeightShape(uint64_t co,uint64_t d,uint64_t h,uint64_t w){t.co=co;t.kd=d;t.kh=h;t.kw=w;t.ho=t.hi-h+1;t.wo=t.wi-w+1;}
    void SetSingleWeightShape(uint64_t,uint64_t,uint64_t,uint64_t){}
    void SetSingleOutputShape(uint64_t c,uint64_t d,uint64_t m){assert(c<=t.co&&d==1&&m<=t.ho*t.wo);}
    void SetStride(int,int,int){} void SetDilation(int,int,int){} void SetPadding(int,int,int,int,int,int){}
    void SetInputType(ConvCommonApi::TPosition,ConvFormat,ConvCommonApi::ConvDtype){}
    void SetWeightType(ConvCommonApi::TPosition,ConvFormat,ConvCommonApi::ConvDtype){}
    void SetOutputType(ConvCommonApi::TPosition,ConvFormat,ConvCommonApi::ConvDtype){}
    void SetBiasType(ConvCommonApi::TPosition,ConvFormat,ConvCommonApi::ConvDtype){}
    int GetTiling(AscendC::tiling::TConv3DApiTiling& out){out=t;return 0;}
};
}
namespace Conv3dApi {
template<class X,class W,class Y,class B>struct Conv3D {
    AscendC::tiling::TConv3DApiTiling t;
    AscendC::GlobalTensor<float> x,w,b;uint64_t d,m,cCount,mCount;
    void Init(void* p){t=*static_cast<decltype(t)*>(p);}
    void SetInput(AscendC::GlobalTensor<float> v){x=v;}
    void SetWeight(AscendC::GlobalTensor<float> v){w=v;}
    void SetBias(AscendC::GlobalTensor<float> v){b=v;}
    void SetInputStartPosition(uint64_t depth,uint64_t start){d=depth;m=start;}
    void SetSingleOutputShape(uint64_t c,uint64_t depth,uint64_t spatial){assert(depth==1);cCount=c;mCount=spatial;}
    void IterateAll(AscendC::GlobalTensor<float> y){
        for(uint64_t co=0;co<cCount;++co)for(uint64_t mm=0;mm<mCount;++mm){
            float sum=b.ptr?b.ptr[co]:0;
            for(uint64_t ci=0;ci<t.ci;++ci)for(uint64_t kd=0;kd<t.kd;++kd)
            for(uint64_t kh=0;kh<t.kh;++kh)for(uint64_t kw=0;kw<t.kw;++kw){
                auto xi=((((d+kd)*(t.ci/16)+ci/16)*t.hi+(m+mm)/t.wo+kh)*t.wi+(m+mm)%t.wo+kw)*16+ci%16;
                auto wi=((((kd*(t.ci/16)+ci/16)*t.kh+kh)*t.kw+kw)*(t.co/16)+co/16)*256+(co%16)*16+ci%16;
                sum+=x.ptr[xi]*w.ptr[wi];
            }
            const auto offset=(co/16)*t.ho*t.wo*16+mm*16+co%16;
            ++AscendC::writes[y.ptr+offset-AscendC::outputBase];
            y.ptr[offset]=sum;
        }
    }
    void End(){}
};
}
'''
tests = r'''
int main(){
    for(unsigned cores:{1,20,32})for(int n:{1,2})for(int co:{16,48,64})for(int d:{3,5})for(int h:{3,8})for(int k:{1,3})for(bool bias:{false,true}){
        AscendC::cores=cores;
        const int ci=32,wi=7,D=d-k+1,H=h-k+1,W=wi-k+1;
        int64_t xs[]={n,ci,d,h,wi},ws[]={co,ci,k,k,k};void* plan=nullptr;uint32_t info[4];
        assert(Conv3dAscendcPrepare(xs,ws,ACL_BF16,bias,&plan,info)==0);
        auto& p=*static_cast<Plan*>(plan);assert(info[1]==cores&&info[3]==std::min(cores,info[2]));
        std::vector<float>x(n*ci*d*h*wi),w(co*ci*k*k*k),y(n*co*D*H*W,NAN),b(co);
        for(size_t i=0;i<x.size();++i)x[i]=float(int(i%7)-3)/8;
        for(size_t i=0;i<w.size();++i)w[i]=float(int(i%5)-2)/8;
        for(int c=0;c<co;++c)b[c]=float(c%17-8)/8;
        AscendC::writes.assign(y.size(),0); AscendC::outputBase=y.data();
        for(unsigned block=0;block<cores;++block){
            AscendC::block=block;
            Conv3dKernel<float,float>(x.data(),w.data(),y.data(),bias?b.data():nullptr,p.tiling,p.grid);
        }
        for(auto writes:AscendC::writes)assert(writes==1);
        // Independent full-coordinate reference; also catches missing/tail writes.
        for(int ni=0;ni<n;++ni)for(int c=0;c<co;++c)for(int z=0;z<D;++z)for(int r=0;r<H;++r)for(int v=0;v<W;++v){
            float sum=bias?b[c]:0;
            for(int ic=0;ic<ci;++ic)for(int kd=0;kd<k;++kd)for(int kh=0;kh<k;++kh)for(int kw=0;kw<k;++kw){
                auto ix=(((((ni*d+z+kd)*(ci/16)+ic/16)*h+r+kh)*wi+v+kw)*16+ic%16);
                auto iw=((((((kd*(ci/16)+ic/16)*k+kh)*k+kw)*(co/16)+c/16)*16+c%16)*16+ic%16);
                sum+=x[ix]*w[iw];
            }
            auto iy=(((((ni*D+z)*(co/16)+c/16)*H+r)*W+v)*16+c%16);
            assert(std::isfinite(y[iy])&&std::abs(y[iy]-sum)<1e-6);
        }
        Conv3dAscendcDestroy(plan);
    }
}
'''
with tempfile.TemporaryDirectory(prefix="fconv_ascendc_adapter_") as tmp:
    # Model the SDK's host-pass failure: its device-only header must never be
    # included when __NPU_ARCH__ is absent/zero, but must be included for 2201.
    include = Path(tmp) / "include"
    for name in re.findall(r'^#include "([^"]+)"', original, flags=re.M):
        header = include / name
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text('#error "device-only Conv3D header reached"\n'
                          if name.endswith('/conv3d_api.h') else '')
    preprocess = ["g++", "-E", "-P", "-I", str(include), str(plugin)]
    for arch in ([], ["-D__NPU_ARCH__=0"]):
        result = subprocess.run(preprocess + arch, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert 'Conv3dApi::Conv3D' not in result.stdout
    result = subprocess.run(preprocess + ["-D__NPU_ARCH__=2201"], text=True, capture_output=True)
    assert result.returncode != 0 and 'device-only Conv3D header reached' in result.stderr
    result = subprocess.run(preprocess + ["-D__NPU_ARCH__=3510"], text=True, capture_output=True)
    assert result.returncode != 0 and 'requires the Atlas A2/A3 architecture' in result.stderr
    path = Path(tmp) / "adapter.cpp"
    path.write_text(stub + source + tests)
    executable = path.with_suffix("")
    subprocess.run(["g++", "-std=c++17", "-D__NPU_ARCH__=2201", "-O1", "-fsanitize=address,undefined", str(path), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
print("PASS: Ascend C adapter packed offsets and tail coverage across 288 multicore cases (CPU emulation only)")
print("PASS: host/device Conv3D header separation and unsupported architecture diagnostic")
