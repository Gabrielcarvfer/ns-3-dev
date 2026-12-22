/*
 * Copyright (c) 2026 Centre Tecnologic de Telecomunicacions de Catalunya (CTTC)
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "sls-chan-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <nvrtc.h>
#include <string>

namespace ns3
{

namespace
{

// The kernels, one to one with three-gpp-channel-model-wgpu.wgsl (same loop order, same f32
// arithmetic) so the CUDA plane reproduces the WebGPU plane's numbers.
const char* kKernelSource = R"CUDA(
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float2 cmul(float2 a, float2 b)
{
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Fill channel-ring slots from the generator's CIR blocks:
//   slot[c*uE*sE + u + uE*s] = cir[((ut*nUeAnt + ua)*nBsAnt + sa)*maxTaps + c]
// with (ua, sa) the generator's polarization-fastest element order of the
// ns-3 polarization-major indices (u, s). One thread per (source, c, u, s).
struct GatherSrc
{
    u64 cir;      // device address of the cell's CIR block
    u64 dstElems; // slot offset in the ring, complex units
    u32 ut, nTaps, uE, sE;
    u32 uRows, uCols, uPols, sRows, sCols, sPols;
    u32 nUeAnt, nBsAnt, maxTaps, pad;
};

__device__ __forceinline__ u32 aerialElem(u32 ns3Idx, u32 rows, u32 cols, u32 pols)
{
    const u32 plane = rows * cols;
    const u32 pol = (pols > 1u && ns3Idx >= plane) ? 1u : 0u;
    const u32 rem = ns3Idx - pol * plane;
    return rem * pols + pol;
}

extern "C" __global__ void gather_chan_kernel(const GatherSrc* src, u32 nSrc, u32 perSrc, float2* ring)
{
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSrc * perSrc) return;
    const u32 k = idx / perSrc;
    const u32 e = idx % perSrc;
    const GatherSrc g = src[k];
    const u32 pageElems = g.uE * g.sE;
    const u32 c = e / pageElems;
    if (c >= g.nTaps) return;
    const u32 r = e % pageElems;
    const u32 u = r % g.uE;
    const u32 s = r / g.uE;
    const u32 ua = aerialElem(u, g.uRows, g.uCols, g.uPols);
    const u32 sa = aerialElem(s, g.sRows, g.sCols, g.sPols);
    const float2* cir = reinterpret_cast<const float2*>(g.cir);
    const u64 si = ((u64(g.ut) * g.nUeAnt + ua) * g.nBsAnt + sa) * g.maxTaps + c;
    ring[g.dstElems + u64(c) * pageElems + r] = cir[si];
}

// lt_gen_kernel: LT(up, sp, c) = sum_k sum_j uW[k] * H_c[uMap(up,k), sMap(sp,j)] * sW[j]
extern "C" __global__ void lt_gen_kernel(u32 nReq, u32 maxClus, const u32* meta, const float2* chan,
                                         const u32* maps, const float2* w, float2* out)
{
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nReq * maxClus) return;
    const u32 r = idx / maxClus;
    const u32 c = idx % maxClus;
    const u32 mb = r * 12u;
    const u32 nClus = meta[mb + 2u];
    if (c >= nClus) return;
    const u32 uE = meta[mb + 3u];
    const u32 uPorts = meta[mb + 5u];
    const u32 sPorts = meta[mb + 6u];
    const u32 uPE = meta[mb + 7u];
    const u32 sPE = meta[mb + 8u];
    const u32 rev = meta[mb + 9u];
    const u32 mapOff = meta[mb + 10u];
    const u32 wOff = meta[mb + 11u];
    const u32 chanBase = meta[mb] + c * uE * meta[mb + 4u];
    const u32 ltBase = meta[mb + 1u] + c * uPorts * sPorts;
    const u32 sMapOff = mapOff + uPorts * uPE;
    const u32 sWOff = wOff + uPE;
    for (u32 up = 0; up < uPorts; up++)
    {
        for (u32 sp = 0; sp < sPorts; sp++)
        {
            float2 acc = make_float2(0.f, 0.f);
            for (u32 k = 0; k < uPE; k++)
            {
                const u32 e = maps[mapOff + up * uPE + k];
                const float2 cu = w[wOff + k];
                float2 hs = make_float2(0.f, 0.f);
                for (u32 j = 0; j < sPE; j++)
                {
                    const u32 f = maps[sMapOff + sp * sPE + j];
                    const float2 h = chan[chanBase + e + uE * f];
                    const float2 ww = w[sWOff + j];
                    const float2 p = cmul(h, ww);
                    hs.x += p.x; hs.y += p.y;
                }
                const float2 p = cmul(cu, hs);
                acc.x += p.x; acc.y += p.y;
            }
            const u32 outIdx = rev ? (sp + sPorts * up) : (up + uPorts * sp);
            out[ltBase + outIdx] = acc;
        }
    }
}

// cir_lt_kernel: lt_gen_kernel on the generator's CIR blocks, one thread per
// (link, tap); LT(up, sp, t) at ltOff + t * uPorts * sPorts + up + uPorts * sp.
struct CirLink
{
    u64 cir; // device address of the link in its cell's CIR block
    u32 nTaps;
    u32 uRows, uCols, uPols, sRows, sCols, sPols;
    u32 uPorts, sPorts, uPe, sPe;
    u32 mapOff, wOff, ltOff;
    u32 nBsAnt, maxTaps;
};

extern "C" __global__ void cir_lt_kernel(const CirLink* links, u32 nLinks, u32 maxTaps,
                                         const u32* maps, const float2* w, float2* out)
{
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nLinks * maxTaps) return;
    const CirLink l = links[idx / maxTaps];
    const u32 t = idx % maxTaps;
    if (t >= l.nTaps) return;
    const float2* cir = reinterpret_cast<const float2*>(l.cir);
    const u32 sMapOff = l.mapOff + l.uPorts * l.uPe;
    const u32 sWOff = l.wOff + l.uPe;
    for (u32 up = 0; up < l.uPorts; up++)
    {
        for (u32 sp = 0; sp < l.sPorts; sp++)
        {
            float2 acc = make_float2(0.f, 0.f);
            for (u32 k = 0; k < l.uPe; k++)
            {
                const u32 ua = aerialElem(maps[l.mapOff + up * l.uPe + k], l.uRows, l.uCols, l.uPols);
                float2 hs = make_float2(0.f, 0.f);
                for (u32 j = 0; j < l.sPe; j++)
                {
                    const u32 sa =
                        aerialElem(maps[sMapOff + sp * l.sPe + j], l.sRows, l.sCols, l.sPols);
                    const float2 h = cir[(u64(ua) * l.nBsAnt + sa) * l.maxTaps + t];
                    const float2 p = cmul(h, w[sWOff + j]);
                    hs.x += p.x; hs.y += p.y;
                }
                const float2 p = cmul(w[l.wOff + k], hs);
                acc.x += p.x; acc.y += p.y;
            }
            out[l.ltOff + t * l.uPorts * l.sPorts + up + l.uPorts * sp] = acc;
        }
    }
}

// deferred_spec_kernel: one thread per (request, rb).
struct DhMeta { u32 ltOff, dtOff, nCluster, hOff; };
#define DH_MAX_RXTX 64u

extern "C" __global__ void deferred_spec_kernel(u32 nReq, u32 numRb, u32 rxtxDispatch, u32 psdMode,
                                                const DhMeta* meta, const float2* lt, const float2* delay,
                                                const float2* dop, const float* rbf, const float* svit,
                                                float2* out, float* psd)
{
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nReq * numRb) return;
    const u32 r = idx / numRb;
    const u32 rb = idx % numRb;
    const DhMeta m = meta[r];
    const u32 nCluster = m.nCluster & 0xFFu;
    const u32 nRx = max((m.nCluster >> 8u) & 0xFFu, 1u);
    const u32 nTx = (m.nCluster >> 16u) & 0xFFu;
    const u32 rxtx = nTx ? nRx * nTx : rxtxDispatch;
    const float sc = svit[r * numRb + rb];
    const u32 hBase = m.hOff + rb * rxtx;
    float pw = 0.f;
    for (u32 s0 = 0; s0 < rxtx; s0 += DH_MAX_RXTX)
    {
        const u32 sn = min(rxtx - s0, DH_MAX_RXTX);
        float2 acc[DH_MAX_RXTX];
        for (u32 i = 0; i < sn; i++) acc[i] = make_float2(0.f, 0.f);
        for (u32 c = 0; c < nCluster; c++)
        {
            const float2 dl = delay[m.dtOff + c];
            const float ph = -6.283185307179586f * (dl.x + rbf[rb] * dl.y);
            float sn_, cs_;
            sincosf(ph, &sn_, &cs_);
            const float2 ds = make_float2(cs_, sn_);
            const float2 dp = dop[m.dtOff + c];
            const float2 d = cmul(ds, dp);
            const u32 ltBase = m.ltOff + c * rxtx + s0;
            for (u32 i = 0; i < sn; i++)
            {
                const float2 a = lt[ltBase + i];
                const float2 p = cmul(a, d);
                acc[i].x += p.x; acc[i].y += p.y;
            }
        }
        for (u32 i = 0; i < sn; i++)
        {
            out[hBase + s0 + i] = make_float2(acc[i].x * sc, acc[i].y * sc);
            if (psdMode != 0u)
            {
                // Without precoding the ports add without a common phase.
                pw += acc[i].x * acc[i].x + acc[i].y * acc[i].y;
            }
        }
    }
    if (psdMode != 0u)
    {
        const float invNTx = float(nRx) / float(rxtx);
        psd[r * numRb + rb] = pw * invNTx * sc * sc;
    }
}

// gather for the resident covariance input: spec = (srcElems, dstElems) pairs
// into one source wave, `elems` complex per spec.
extern "C" __global__ void dh_gather_kernel(u32 nSpec, u32 elems, const uint2* spec, const float2* src, float2* dst)
{
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 per = 8u;
    const u32 total = nSpec * ((elems + per - 1u) / per);
    if (idx >= total) return;
    const u32 chunks = (elems + per - 1u) / per;
    const u32 s = idx / chunks;
    const u32 e0 = (idx % chunks) * per;
    const uint2 sp = spec[s];
    for (u32 e = e0; e < min(e0 + per, elems); e++) dst[sp.y + e] = src[sp.x + e];
}

// gen_interf_cov_batch_kernel: thread per (chunk, rxP, rxP', rb).
extern "C" __global__ void gen_interf_cov_batch_kernel(u32 nChunks, u32 nrx, u32 ntx, u32 nrb,
                                                       const float2* chan, const u32* desc,
                                                       const float* noise, float2* out)
{
    const u32 nrx2 = nrx * nrx;
    const u32 perCov = nrx2 * nrb;
    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nChunks * perCov) return;
    const u32 chunk = tid / perCov;
    const u32 local = tid % perCov;
    const u32 rb = local / nrx2;
    const u32 pp = local % nrx2;
    const u32 rxpPrime = pp / nrx;
    const u32 rxp = pp % nrx;
    const u32 chanOff = desc[chunk * 2u];
    const u32 nIntf = desc[chunk * 2u + 1u];
    float2 cov = make_float2(0.f, 0.f);
    if (rxp == rxpPrime) cov = make_float2(noise[chunk * nrb + rb], 0.f);
    const u32 perIntf = nrx * ntx * nrb;
    const u32 page = rb * nrx * ntx;
    for (u32 i = 0; i < nIntf; i++)
    {
        const u32 base = chanOff + i * perIntf + page;
        for (u32 tx = 0; tx < ntx; tx++)
        {
            const float2 h1 = chan[base + tx * nrx + rxp];
            const float2 h2 = chan[base + tx * nrx + rxpPrime];
            cov.x += h1.x * h2.x + h1.y * h2.y;
            cov.y += h1.y * h2.x - h1.x * h2.y;
        }
    }
    out[tid] = cov;
}

// pair_sweep_kernel: thread per (pair, txBeam, rxBeam).
#define PS_MAX_CLUS 24u
extern "C" __global__ void pair_sweep_kernel(u32 nPairs, u32 nTx, u32 nRx, u32 numRb, u32 sE, u32 uE, u32 uPortsIn,
                                             const uint4* meta, const float2* h, const float2* delay,
                                             const float* rbf, const float2* txw, const float2* rxw,
                                             const float2* dop, float* out)
{
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPairs * nTx * nRx) return;
    const u32 br = idx % nRx;
    const u32 bt = (idx / nRx) % nTx;
    const u32 pr = idx / (nRx * nTx);
    const uint4 m = meta[pr];
    const u32 nClus = min(m.z, PS_MAX_CLUS);
    const u32 uPorts = max(uPortsIn, 1u);
    const u32 epp = uE / uPorts;
    float p = 0.f;
    for (u32 up = 0; up < uPorts; up++)
    {
        float2 lt[PS_MAX_CLUS];
        for (u32 c = 0; c < nClus; c++)
        {
            const u32 hb = m.x + c * uE * sE;
            float2 acc = make_float2(0.f, 0.f);
            for (u32 u = up * epp; u < (up + 1u) * epp; u++)
            {
                float2 hbt = make_float2(0.f, 0.f);
                for (u32 e = 0; e < sE; e++)
                {
                    const float2 tw = txw[bt * sE + e];
                    if (tw.x == 0.f && tw.y == 0.f)
                    {
                        continue; // outside the swept transmit port
                    }
                    const float2 hh = h[hb + u + uE * e];
                    const float2 q = cmul(hh, tw);
                    hbt.x += q.x; hbt.y += q.y;
                }
                const float2 rw = rxw[br * uE + u];
                const float2 q = cmul(hbt, rw);
                acc.x += q.x; acc.y += q.y;
            }
            lt[c] = cmul(acc, dop[m.y + c]);
        }
        for (u32 rb = 0; rb < numRb; rb++)
        {
            float2 a = make_float2(0.f, 0.f);
            for (u32 c = 0; c < nClus; c++)
            {
                const float2 dl = delay[m.y + c];
                const float ph = -6.283185307179586f * (dl.x + rbf[rb] * dl.y);
                float sn_, cs_;
                sincosf(ph, &sn_, &cs_);
                const float2 q = cmul(lt[c], make_float2(cs_, sn_));
                a.x += q.x; a.y += q.y;
            }
            p += a.x * a.x + a.y * a.y;
        }
    }
    out[(pr * nTx + bt) * nRx + br] = p;
}

// pair_sweep_tx_kernel: pair_sweep_kernel with a block per (pair, group of txPerBlock tx
// beams) and a thread per (tx beam of the group, rx beam). H * txW and the delay
// phasors do not depend on the rx beam, so the block computes them once into shared
// memory; each sum keeps the order of pair_sweep_kernel. Needs txPerBlock * nRx <=
// blockDim.x, uE <= PS_MAX_UE and txPerBlock * PS_MAX_CLUS * uE float2 of dynamic shared.
#define PS_MAX_UE 32u
#define PS_RB_CHUNK 32u
extern "C" __global__ void pair_sweep_tx_kernel(u32 nPairs, u32 nTx, u32 nRx, u32 numRb, u32 sE, u32 uE,
                                                u32 uPortsIn, const uint4* meta, const float2* h,
                                                const float2* delay, const float* rbf, const float2* txw,
                                                const float2* rxw, const float2* dop, float* out,
                                                u32 txPerBlock)
{
    extern __shared__ float2 sHbt[]; // [txLocal][c][u]
    __shared__ float2 sDs[PS_RB_CHUNK * PS_MAX_CLUS];
    const u32 nGroups = (nTx + txPerBlock - 1u) / txPerBlock;
    const u32 pr = blockIdx.x / nGroups;
    const u32 btBase = (blockIdx.x % nGroups) * txPerBlock;
    const u32 tl = threadIdx.x / nRx;
    const u32 br = threadIdx.x % nRx;
    const u32 bt = btBase + tl;
    const bool active = tl < txPerBlock && bt < nTx;
    const uint4 m = meta[pr];
    const u32 nClus = min(m.z, PS_MAX_CLUS);
    const u32 uPorts = max(uPortsIn, 1u);
    const u32 epp = uE / uPorts;
    const u32 perTx = nClus * uE;
    for (u32 k = threadIdx.x; k < txPerBlock * perTx; k += blockDim.x)
    {
        const u32 kt = k / perTx;
        const u32 c = (k % perTx) / uE;
        const u32 u = k % uE;
        const u32 b = btBase + kt;
        if (b >= nTx)
        {
            continue;
        }
        const u32 hb = m.x + c * uE * sE;
        float2 hbt = make_float2(0.f, 0.f);
        for (u32 e = 0; e < sE; e++)
        {
            const float2 tw = txw[b * sE + e];
            if (tw.x == 0.f && tw.y == 0.f)
            {
                continue; // outside the swept transmit port
            }
            const float2 hh = h[hb + u + uE * e];
            const float2 q = cmul(hh, tw);
            hbt.x += q.x; hbt.y += q.y;
        }
        sHbt[kt * perTx + c * uE + u] = hbt;
    }
    __syncthreads();
    const float2* myHbt = sHbt + tl * perTx;
    float p = 0.f;
    for (u32 up = 0; up < uPorts; up++)
    {
        float2 lt[PS_MAX_CLUS];
        if (active)
        {
            for (u32 c = 0; c < nClus; c++)
            {
                float2 acc = make_float2(0.f, 0.f);
                for (u32 u = up * epp; u < (up + 1u) * epp; u++)
                {
                    const float2 q = cmul(myHbt[c * uE + u], rxw[br * uE + u]);
                    acc.x += q.x; acc.y += q.y;
                }
                lt[c] = cmul(acc, dop[m.y + c]);
            }
        }
        for (u32 rb0 = 0; rb0 < numRb; rb0 += PS_RB_CHUNK)
        {
            const u32 nChunk = min(PS_RB_CHUNK, numRb - rb0);
            __syncthreads();
            for (u32 k = threadIdx.x; k < nChunk * nClus; k += blockDim.x)
            {
                const u32 r = k / nClus;
                const u32 c = k % nClus;
                const float2 dl = delay[m.y + c];
                const float ph = -6.283185307179586f * (dl.x + rbf[rb0 + r] * dl.y);
                float sn_, cs_;
                sincosf(ph, &sn_, &cs_);
                sDs[r * PS_MAX_CLUS + c] = make_float2(cs_, sn_);
            }
            __syncthreads();
            if (active)
            {
                for (u32 r = 0; r < nChunk; r++)
                {
                    float2 a = make_float2(0.f, 0.f);
                    for (u32 c = 0; c < nClus; c++)
                    {
                        const float2 q = cmul(lt[c], sDs[r * PS_MAX_CLUS + c]);
                        a.x += q.x; a.y += q.y;
                    }
                    p += a.x * a.x + a.y * a.y;
                }
            }
        }
    }
    if (active)
    {
        out[(pr * nTx + bt) * nRx + br] = p;
    }
}
)CUDA";

struct GatherSrcHost
{
    uint64_t cir;
    uint64_t dstElems;
    uint32_t ut, nTaps, uE, sE;
    uint32_t uRows, uCols, uPols, sRows, sCols, sPols;
    uint32_t nUeAnt, nBsAnt, maxTaps, pad;
};

struct CirLinkHost
{
    uint64_t cir;
    uint32_t nTaps;
    uint32_t uRows, uCols, uPols, sRows, sCols, sPols;
    uint32_t uPorts, sPorts, uPe, sPe;
    uint32_t mapOff, wOff, ltOff;
    uint32_t nBsAnt, maxTaps;
};

struct DhMetaHost
{
    uint32_t ltOff, dtOff, nCluster, hOff;
};

bool
Check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
    {
        std::fprintf(stderr, "[sls-chan-cuda] %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

/// MEZ_UC_TIME=1: wall time per plane entry point, printed at destruction.
struct PlaneTimers
{
    bool on{std::getenv("MEZ_UC_TIME") && std::getenv("MEZ_UC_TIME")[0] == '1'};
    double ltGen{0}, ltUp{0}, contract{0}, contractSync{0}, slabs{0}, cov{0}, sweep{0};
    uint64_t nContract{0}, nCov{0}, nSweep{0}, nLtGen{0}, nAlloc{0};

    ~PlaneTimers()
    {
        if (on)
        {
            std::fprintf(
                stderr,
                "[MEZ_UC_TIME] cuda plane: contract %.1f s (%llu waves, sync %.1f s) "
                "ltGen %.1f s (%llu) ltUp %.1f s slabs %.1f s cov %.1f s (%llu) sweep %.1f s "
                "(%llu) wave allocs %llu\n",
                contract,
                (unsigned long long)nContract,
                contractSync,
                ltGen,
                (unsigned long long)nLtGen,
                ltUp,
                slabs,
                cov,
                (unsigned long long)nCov,
                sweep,
                (unsigned long long)nSweep,
                (unsigned long long)nAlloc);
        }
    }
};

struct Scoped
{
    double& acc;
    std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};

    explicit Scoped(double& a)
        : acc(a)
    {
    }

    ~Scoped()
    {
        acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

/// Device buffer that grows on demand (never shrinks).
struct DevBuf
{
    void* p{nullptr};
    uint64_t bytes{0};

    ~DevBuf()
    {
        if (p)
        {
            cudaFree(p);
        }
    }

    bool Ensure(uint64_t need)
    {
        if (need == 0)
        {
            need = 256;
        }
        if (p && bytes >= need)
        {
            return true;
        }
        if (p)
        {
            cudaFree(p);
            p = nullptr;
            bytes = 0;
        }
        if (!Check(cudaMalloc(&p, need), "cudaMalloc"))
        {
            p = nullptr;
            return false;
        }
        bytes = need;
        return true;
    }

    template <typename T>
    bool Upload(const std::vector<T>& v)
    {
        const uint64_t n = v.size() * sizeof(T);
        if (!Ensure(n))
        {
            return false;
        }
        return n == 0 || Check(cudaMemcpy(p, v.data(), n, cudaMemcpyHostToDevice), "upload");
    }
};

} // namespace

struct SlsChanCuda::Impl
{
    PlaneTimers tm;
    bool ready{false};
    cudaLibrary_t lib{nullptr};
    cudaKernel_t kGather{nullptr};
    cudaKernel_t kLtGen{nullptr};
    cudaKernel_t kCirLt{nullptr};
    cudaKernel_t kDeferred{nullptr};
    cudaKernel_t kDhGather{nullptr};
    cudaKernel_t kCovBatch{nullptr};
    cudaKernel_t kPairSweep{nullptr};
    cudaKernel_t kPairSweepTx{nullptr};

    // Generator CIR blocks (device), for slot gathers.
    std::vector<const void*> cellCir;
    uint32_t genUeAnt{0};
    uint32_t genBsAnt{0};
    uint32_t genMaxTaps{0};

    DevBuf chanRing;
    DevBuf ltCache;
    DevBuf lgMeta, lgMaps, lgW, gatherSrc;
    DevBuf lpLinks, lpMaps, lpW, lpLt, lpMeta, lpDelay, lpDop, lpRbf, lpSvit, lpH, lpPsd;
    DevBuf dhMeta, dhLt, dhDelay, dhDop, dhRbf, dhSvit, dhPsd, dhOut;
    DevBuf covChan, covDesc, covNoise, covOut, covSpec;
    DevBuf psMeta, psH, psDelay, psRbf, psTxw, psRxw, psDop, psOut;
    /// Generator links the next pairSweepDeviceH gathers into psH
    std::vector<SlsChanDataPlane::ChanSlotSource> sweepSrc;
    uint64_t rbfStamp{0};

    // Resident output waves: FIFO under a byte budget, with a bounded free
    // list of recycled buffers (bucketed sizes), as in the WebGPU plane.
    struct Wave
    {
        void* p{nullptr};
        uint64_t bytes{0};
    };

    std::map<uint64_t, Wave> waves;
    std::deque<uint64_t> waveOrder;
    std::vector<Wave> waveFree;
    uint64_t waveBytes{0};
    uint64_t nextWaveId{1};
    uint64_t poolBudget{768ull << 20};

    ~Impl()
    {
        for (auto& [id, w] : waves)
        {
            cudaFree(w.p);
        }
        for (auto& w : waveFree)
        {
            cudaFree(w.p);
        }
        if (lib)
        {
            cudaLibraryUnload(lib);
        }
    }

    /// Gather generator links from their CIR blocks into dst, in the ring
    /// layout: page c of a link at dstOffset + c * uE * sE, element u + uE * s.
    bool GatherCir(const std::vector<SlsChanDataPlane::ChanSlotSource>& sources, void* dst)
    {
        std::vector<GatherSrcHost> gs;
        gs.reserve(sources.size());
        uint32_t perSrc = 0;
        for (const auto& s : sources)
        {
            if (s.cell >= cellCir.size() || !cellCir[s.cell])
            {
                return false;
            }
            GatherSrcHost g{};
            g.cir = reinterpret_cast<uint64_t>(cellCir[s.cell]);
            g.dstElems = s.dstOffset / sizeof(std::complex<float>);
            g.ut = s.ut;
            g.nTaps = s.nTaps;
            g.uE = s.uE;
            g.sE = s.sE;
            g.uRows = s.uRows;
            g.uCols = s.uCols;
            g.uPols = s.uPols;
            g.sRows = s.sRows;
            g.sCols = s.sCols;
            g.sPols = s.sPols;
            g.nUeAnt = genUeAnt;
            g.nBsAnt = genBsAnt;
            g.maxTaps = genMaxTaps;
            perSrc = std::max(perSrc, s.nTaps * s.uE * s.sE);
            gs.push_back(g);
        }
        if (!gatherSrc.Upload(gs))
        {
            return false;
        }
        uint32_t nSrc = uint32_t(gs.size());
        void* args[] = {&gatherSrc.p, &nSrc, &perSrc, &dst};
        return Launch(kGather, nSrc * perSrc, args);
    }

    /// Run the sweep kernels on the element channels already in psH
    std::vector<float> Sweep(uint32_t nPairs,
                             uint32_t nTx,
                             uint32_t nRx,
                             uint32_t numRb,
                             uint32_t sElems,
                             uint32_t uElems,
                             uint32_t uPorts,
                             const std::vector<std::array<uint32_t, 4>>& meta,
                             const std::vector<float>& delayFlat,
                             const std::vector<float>& rbfRel,
                             const std::vector<std::complex<float>>& txwFlat,
                             const std::vector<std::complex<float>>& rxwFlat,
                             const std::vector<std::complex<float>>& dopFlat)
    {
        if (!psMeta.Upload(meta) || !psDelay.Upload(delayFlat) || !psRbf.Upload(rbfRel) ||
            !psTxw.Upload(txwFlat) || !psRxw.Upload(rxwFlat) || !psDop.Upload(dopFlat))
        {
            return {};
        }
        const uint64_t total = uint64_t(nPairs) * nTx * nRx;
        if (!psOut.Ensure(total * sizeof(float)))
        {
            return {};
        }
        void* args[] = {&nPairs,
                        &nTx,
                        &nRx,
                        &numRb,
                        &sElems,
                        &uElems,
                        &uPorts,
                        &psMeta.p,
                        &psH.p,
                        &psDelay.p,
                        &psRbf.p,
                        &psTxw.p,
                        &psRxw.p,
                        &psDop.p,
                        &psOut.p};
        // A block per (pair, group of tx beams) when the rx beams and elements fit it
        constexpr uint32_t kSweepBlock = 128;
        constexpr uint32_t kSweepMaxUe = 32;
        constexpr uint32_t kSweepMaxClus = 24;
        constexpr uint64_t kSweepSharedBytes = 32 << 10;
        const uint64_t perTxBytes = uint64_t(kSweepMaxClus) * uElems * 8u;
        uint32_t txPerBlock = nRx == 0 ? 0 : std::min<uint32_t>(kSweepBlock / nRx, nTx);
        if (perTxBytes > 0)
        {
            txPerBlock = std::min<uint32_t>(txPerBlock, uint32_t(kSweepSharedBytes / perTxBytes));
        }
        if (txPerBlock > 0 && uElems <= kSweepMaxUe)
        {
            const uint32_t nGroups = (nTx + txPerBlock - 1) / txPerBlock;
            void* txArgs[] = {&nPairs,
                              &nTx,
                              &nRx,
                              &numRb,
                              &sElems,
                              &uElems,
                              &uPorts,
                              &psMeta.p,
                              &psH.p,
                              &psDelay.p,
                              &psRbf.p,
                              &psTxw.p,
                              &psRxw.p,
                              &psDop.p,
                              &psOut.p,
                              &txPerBlock};
            cudaLaunchConfig_t cfg{};
            cfg.blockDim = dim3(kSweepBlock, 1, 1);
            cfg.gridDim = dim3(nPairs * nGroups, 1, 1);
            cfg.dynamicSmemBytes = size_t(txPerBlock) * perTxBytes;
            cfg.stream = nullptr;
            if (!Check(
                    cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(kPairSweepTx), txArgs),
                    "launch"))
            {
                return {};
            }
        }
        else if (!Launch(kPairSweep, uint32_t(total), args))
        {
            return {};
        }
        std::vector<float> out(total);
        if (!Check(cudaMemcpy(out.data(), psOut.p, total * sizeof(float), cudaMemcpyDeviceToHost),
                   "sweep read"))
        {
            return {};
        }
        return out;
    }

    bool Launch(cudaKernel_t k, uint32_t total, void** args)
    {
        if (total == 0)
        {
            return true;
        }
        cudaLaunchConfig_t cfg{};
        cfg.blockDim = dim3(64, 1, 1);
        cfg.gridDim = dim3((total + 63) / 64, 1, 1);
        cfg.stream = nullptr;
        return Check(cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(k), args), "launch");
    }

    bool Compile()
    {
        int dev = 0;
        if (!Check(cudaGetDevice(&dev), "cudaGetDevice"))
        {
            return false;
        }
        int major = 0;
        int minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const std::string arch = "-arch=sm_" + std::to_string(major) + std::to_string(minor);
        nvrtcProgram prog = nullptr;
        if (nvrtcCreateProgram(&prog, kKernelSource, "sls-chan-cuda.cu", 0, nullptr, nullptr) !=
            NVRTC_SUCCESS)
        {
            std::fprintf(stderr, "[sls-chan-cuda] nvrtcCreateProgram failed\n");
            return false;
        }
        const char* opts[] = {arch.c_str(), "--std=c++17", "-default-device"};
        const nvrtcResult rc = nvrtcCompileProgram(prog, 3, opts);
        if (rc != NVRTC_SUCCESS)
        {
            size_t logSize = 0;
            nvrtcGetProgramLogSize(prog, &logSize);
            std::string log(logSize, '\0');
            nvrtcGetProgramLog(prog, log.data());
            std::fprintf(stderr, "[sls-chan-cuda] NVRTC compile failed:\n%s\n", log.c_str());
            nvrtcDestroyProgram(&prog);
            return false;
        }
        size_t cubinSize = 0;
        std::string image;
        if (nvrtcGetCUBINSize(prog, &cubinSize) == NVRTC_SUCCESS && cubinSize > 0)
        {
            image.resize(cubinSize);
            nvrtcGetCUBIN(prog, image.data());
        }
        else
        {
            size_t ptxSize = 0;
            nvrtcGetPTXSize(prog, &ptxSize);
            image.resize(ptxSize);
            nvrtcGetPTX(prog, image.data());
        }
        nvrtcDestroyProgram(&prog);
        if (!Check(
                cudaLibraryLoadData(&lib, image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0),
                "cudaLibraryLoadData"))
        {
            return false;
        }
        auto get = [&](cudaKernel_t& k, const char* name) {
            return Check(cudaLibraryGetKernel(&k, lib, name), name);
        };
        ready = get(kGather, "gather_chan_kernel") && get(kLtGen, "lt_gen_kernel") &&
                get(kCirLt, "cir_lt_kernel") && get(kDeferred, "deferred_spec_kernel") &&
                get(kDhGather, "dh_gather_kernel") &&
                get(kCovBatch, "gen_interf_cov_batch_kernel") &&
                get(kPairSweep, "pair_sweep_kernel") && get(kPairSweepTx, "pair_sweep_tx_kernel");
        std::fprintf(stderr,
                     "[sls-chan-cuda] data plane on device %d (sm_%d%d): %s\n",
                     dev,
                     major,
                     minor,
                     ready ? "OK" : "FAILED");
        return ready;
    }

    bool EnsureLtCache()
    {
        return ltCache.Ensure(SlsLtCacheBytes());
    }
};

SlsChanCuda::SlsChanCuda()
    : m_impl(std::make_unique<Impl>())
{
    const char* e = std::getenv("MEZ_DH_POOL_MB");
    const long v = e ? std::atol(e) : 0;
    if (v > 0)
    {
        m_impl->poolBudget = uint64_t(v) << 20;
    }
    m_impl->Compile();
}

SlsChanCuda::~SlsChanCuda() = default;

bool
SlsChanCuda::IsReady() const
{
    return m_impl->ready;
}

void
SlsChanCuda::SetGeneratorCir(const std::vector<const void*>& cellCir,
                             uint32_t nUeAnt,
                             uint32_t nBsAnt,
                             uint32_t maxTaps)
{
    m_impl->cellCir = cellCir;
    m_impl->genUeAnt = nUeAnt;
    m_impl->genBsAnt = nBsAnt;
    m_impl->genMaxTaps = maxTaps;
}

std::vector<float>
SlsChanCuda::LinkPowerPerRb(const std::vector<PowerLink>& links,
                            const std::vector<uint32_t>& maps,
                            const std::vector<std::complex<float>>& weights,
                            const std::vector<float>& delayFlat,
                            const std::vector<float>& rbfRel)
{
    Impl& im = *m_impl;
    const auto nLinks = uint32_t(links.size());
    const auto numRb = uint32_t(rbfRel.size());
    if (!im.ready || nLinks == 0 || numRb == 0)
    {
        return {};
    }
    std::vector<CirLinkHost> cirLinks;
    std::vector<DhMetaHost> meta;
    cirLinks.reserve(nLinks);
    meta.reserve(nLinks);
    uint32_t ltElems = 0;
    uint32_t hElems = 0;
    uint32_t maxTaps = 0;
    for (const auto& l : links)
    {
        const uint32_t ports = l.uPorts * l.sPorts;
        if (l.cell >= im.cellCir.size() || !im.cellCir[l.cell] || l.uPorts > 0xFF ||
            l.sPorts > 0xFF || l.nTaps > 0xFF)
        {
            return {};
        }
        const uint64_t perLink = uint64_t(im.genUeAnt) * im.genBsAnt * im.genMaxTaps;
        cirLinks.push_back({reinterpret_cast<uint64_t>(im.cellCir[l.cell]) +
                                l.ut * perLink * sizeof(std::complex<float>),
                            l.nTaps,
                            l.uRows,
                            l.uCols,
                            l.uPols,
                            l.sRows,
                            l.sCols,
                            l.sPols,
                            l.uPorts,
                            l.sPorts,
                            l.uPe,
                            l.sPe,
                            l.mapOff,
                            l.wOff,
                            ltElems,
                            im.genBsAnt,
                            im.genMaxTaps});
        meta.push_back({ltElems, l.delayOff, l.nTaps | (l.uPorts << 8) | (l.sPorts << 16), hElems});
        ltElems += l.nTaps * ports;
        hElems += numRb * ports;
        maxTaps = std::max(maxTaps, l.nTaps);
    }
    const uint64_t psdBytes = uint64_t(nLinks) * numRb * sizeof(float);
    if (!im.lpLinks.Upload(cirLinks) || !im.lpMaps.Upload(maps) || !im.lpW.Upload(weights) ||
        !im.lpMeta.Upload(meta) || !im.lpDelay.Upload(delayFlat) || !im.lpRbf.Upload(rbfRel) ||
        !im.lpDop.Upload(std::vector<std::complex<float>>(delayFlat.size() / 2, {1.0F, 0.0F})) ||
        !im.lpSvit.Upload(std::vector<float>(size_t(nLinks) * numRb, 1.0F)) ||
        !im.lpLt.Ensure(ltElems * sizeof(std::complex<float>)) ||
        !im.lpH.Ensure(hElems * sizeof(std::complex<float>)) || !im.lpPsd.Ensure(psdBytes))
    {
        return {};
    }
    uint32_t nLinksArg = nLinks;
    void* ltArgs[] = {&im.lpLinks.p, &nLinksArg, &maxTaps, &im.lpMaps.p, &im.lpW.p, &im.lpLt.p};
    if (!im.Launch(im.kCirLt, nLinks * maxTaps, ltArgs))
    {
        return {};
    }
    uint32_t numRbArg = numRb;
    uint32_t rxtx = 0; // the links carry their own port counts
    uint32_t psdMode = 1;
    void* args[] = {&nLinksArg,
                    &numRbArg,
                    &rxtx,
                    &psdMode,
                    &im.lpMeta.p,
                    &im.lpLt.p,
                    &im.lpDelay.p,
                    &im.lpDop.p,
                    &im.lpRbf.p,
                    &im.lpSvit.p,
                    &im.lpH.p,
                    &im.lpPsd.p};
    if (!im.Launch(im.kDeferred, nLinks * numRb, args))
    {
        return {};
    }
    std::vector<float> power(size_t(nLinks) * numRb);
    if (!Check(cudaMemcpy(power.data(), im.lpPsd.p, psdBytes, cudaMemcpyDeviceToHost),
               "link power read"))
    {
        return {};
    }
    // The kernel splits the transmit power among the ports
    for (uint32_t k = 0; k < nLinks; ++k)
    {
        for (uint32_t rb = 0; rb < numRb; ++rb)
        {
            power[size_t(k) * numRb + rb] *= float(links[k].sPorts);
        }
    }
    return power;
}

uint64_t
SlsChanCuda::chanRingCapElems()
{
    if (!m_impl->ready)
    {
        return 0;
    }
    static const uint64_t capBytes = []() -> uint64_t {
        const char* e = std::getenv("MEZ_CHAN_CACHE_MB");
        const long v = e ? std::atol(e) : 0;
        return (v > 0 ? uint64_t(v) : 192ull) << 20;
    }();
    return capBytes / sizeof(std::complex<float>);
}

uint64_t
SlsChanCuda::getMaxStorageBufferBindingSize() const
{
    return 1ull << 31;
}

uint64_t
SlsChanCuda::ltCacheBytes() const
{
    return m_impl->ltCache.bytes;
}

bool
SlsChanCuda::ltGenDispatch(const std::vector<uint64_t>& chanUpOffsets,
                           const std::vector<uint32_t>& chanUpLens,
                           const std::vector<std::complex<float>>& chanUpArena,
                           const std::vector<uint32_t>& meta,
                           const std::vector<uint32_t>& maps,
                           const std::vector<std::complex<float>>& weights,
                           uint32_t nReq,
                           uint32_t maxClus,
                           const std::vector<ChanSlotSource>* devSources)
{
    Scoped _t(m_impl->tm.ltGen);
    ++m_impl->tm.nLtGen;
    Impl& im = *m_impl;
    if (!im.ready || nReq == 0 || maxClus == 0)
    {
        return false;
    }
    if (!im.chanRing.Ensure(chanRingCapElems() * sizeof(std::complex<float>)) ||
        !im.EnsureLtCache())
    {
        return false;
    }
    auto* ring = static_cast<char*>(im.chanRing.p);
    size_t src = 0;
    for (size_t k = 0; k < chanUpOffsets.size(); ++k)
    {
        const uint64_t n = uint64_t(chanUpLens[k]) * sizeof(std::complex<float>);
        if (!Check(cudaMemcpy(ring + chanUpOffsets[k],
                              chanUpArena.data() + src,
                              n,
                              cudaMemcpyHostToDevice),
                   "chan slot upload"))
        {
            return false;
        }
        src += chanUpLens[k];
    }
    if (devSources && !devSources->empty() && !im.GatherCir(*devSources, im.chanRing.p))
    {
        return false;
    }
    if (!im.lgMeta.Upload(meta) || !im.lgMaps.Upload(maps) || !im.lgW.Upload(weights))
    {
        return false;
    }
    void* args[] =
        {&nReq, &maxClus, &im.lgMeta.p, &im.chanRing.p, &im.lgMaps.p, &im.lgW.p, &im.ltCache.p};
    return im.Launch(im.kLtGen, nReq * maxClus, args);
}

bool
SlsChanCuda::uploadLtSlotsFlat(const std::vector<uint64_t>& offsets,
                               const std::vector<uint32_t>& lens,
                               const std::vector<std::complex<float>>& arena)
{
    Scoped _t(m_impl->tm.ltUp);
    Impl& im = *m_impl;
    if (!im.ready || !im.EnsureLtCache())
    {
        return false;
    }
    auto* base = static_cast<char*>(im.ltCache.p);
    size_t src = 0;
    for (size_t k = 0; k < offsets.size(); ++k)
    {
        const uint64_t n = uint64_t(lens[k]) * sizeof(std::complex<float>);
        if (offsets[k] + n > im.ltCache.bytes ||
            !Check(cudaMemcpy(base + offsets[k], arena.data() + src, n, cudaMemcpyHostToDevice),
                   "LT slot upload"))
        {
            return false;
        }
        src += lens[k];
    }
    return true;
}

bool
SlsChanCuda::readLtSlots(const std::vector<uint64_t>& offsets,
                         const std::vector<uint64_t>& bytes,
                         std::vector<std::complex<float>>& out)
{
    Impl& im = *m_impl;
    if (!im.ready || !im.ltCache.p)
    {
        return false;
    }
    uint64_t total = 0;
    for (uint64_t b : bytes)
    {
        total += b;
    }
    out.resize(total / sizeof(std::complex<float>));
    auto* base = static_cast<const char*>(im.ltCache.p);
    uint64_t dst = 0;
    for (size_t k = 0; k < offsets.size(); ++k)
    {
        if (!Check(cudaMemcpy(reinterpret_cast<char*>(out.data()) + dst,
                              base + offsets[k],
                              bytes[k],
                              cudaMemcpyDeviceToHost),
                   "LT slot read"))
        {
            return false;
        }
        dst += bytes[k];
    }
    return true;
}

bool
SlsChanCuda::deferredContract(uint32_t nReq,
                              uint32_t numRb,
                              uint32_t rxtx,
                              const std::vector<std::array<uint32_t, 4>>& meta,
                              const std::vector<std::complex<float>>& ltFlat,
                              const std::vector<float>& delayFlat,
                              const std::vector<std::complex<float>>& dopFlat,
                              const std::vector<float>& rbFreqs,
                              const std::vector<float>& svitFlat,
                              std::vector<std::complex<float>>& hOut,
                              uint64_t* waveIdOut,
                              bool skipReadback,
                              bool ltResident,
                              std::vector<float>* psdOut)
{
    Scoped _t(m_impl->tm.contract);
    ++m_impl->tm.nContract;
    Impl& im = *m_impl;
    if (!im.ready || nReq == 0 || rxtx == 0 || numRb == 0)
    {
        return false;
    }
    if (ltResident && !im.ltCache.p)
    {
        return false;
    }
    if (!im.dhMeta.Upload(meta) || !im.dhDelay.Upload(delayFlat) || !im.dhDop.Upload(dopFlat) ||
        !im.dhSvit.Upload(svitFlat))
    {
        return false;
    }
    if (!ltResident && !im.dhLt.Upload(ltFlat))
    {
        return false;
    }
    const uint64_t rbfStamp = rbFreqs.size() * 8 + (rbFreqs.empty() ? 0 : uint64_t(rbFreqs[0]));
    if (im.rbfStamp != rbfStamp)
    {
        if (!im.dhRbf.Upload(rbFreqs))
        {
            return false;
        }
        im.rbfStamp = rbfStamp;
    }
    uint64_t outElems = 0;
    for (const auto& m : meta)
    {
        const uint32_t nRx = (m[2] >> 8) & 0xFF;
        const uint32_t nTx = (m[2] >> 16) & 0xFF;
        outElems = std::max<uint64_t>(outElems,
                                      uint64_t(m[3]) + uint64_t(numRb) * (nTx ? nRx * nTx : rxtx));
    }
    const uint64_t outBytes = outElems * sizeof(std::complex<float>);
    const uint64_t psdBytes = uint64_t(nReq) * numRb * sizeof(float);
    if (!im.dhPsd.Ensure(psdBytes))
    {
        return false;
    }
    // Output wave: resident (pooled) when the caller keeps H on the device.
    void* outP = nullptr;
    uint64_t waveId = 0;
    if (skipReadback)
    {
        Impl::Wave w;
        for (size_t fi = 0; fi < im.waveFree.size(); ++fi)
        {
            if (im.waveFree[fi].bytes >= outBytes)
            {
                w = im.waveFree[fi];
                im.waveFree.erase(im.waveFree.begin() + fi);
                break;
            }
        }
        if (!w.p)
        {
            uint64_t bucket = 1ull << 20;
            while (bucket < outBytes)
            {
                bucket <<= 1;
            }
            ++im.tm.nAlloc;
            if (!Check(cudaMalloc(&w.p, bucket), "wave alloc"))
            {
                return false;
            }
            w.bytes = bucket;
        }
        waveId = im.nextWaveId++;
        im.waves.emplace(waveId, w);
        im.waveOrder.push_back(waveId);
        im.waveBytes += w.bytes;
        while (im.waveBytes > im.poolBudget && im.waveOrder.size() > 1)
        {
            releaseWave(im.waveOrder.front());
        }
        outP = w.p;
    }
    else
    {
        if (!im.dhOut.Ensure(outBytes))
        {
            return false;
        }
        outP = im.dhOut.p;
    }
    uint32_t psdMode = psdOut ? 1u : 0u;
    void* ltP = ltResident ? im.ltCache.p : im.dhLt.p;
    void* args[] = {&nReq,
                    &numRb,
                    &rxtx,
                    &psdMode,
                    &im.dhMeta.p,
                    &ltP,
                    &im.dhDelay.p,
                    &im.dhDop.p,
                    &im.dhRbf.p,
                    &im.dhSvit.p,
                    &outP,
                    &im.dhPsd.p};
    if (!im.Launch(im.kDeferred, nReq * numRb, args))
    {
        return false;
    }
    const uint64_t readBytes = skipReadback ? std::min<uint64_t>(outBytes, 256) : outBytes;
    hOut.resize(readBytes / sizeof(std::complex<float>));
    Scoped _ts(im.tm.contractSync);
    if (!Check(cudaMemcpy(hOut.data(), outP, readBytes, cudaMemcpyDeviceToHost), "wave read"))
    {
        return false;
    }
    if (psdOut)
    {
        psdOut->resize(psdBytes / sizeof(float));
        if (!Check(cudaMemcpy(psdOut->data(), im.dhPsd.p, psdBytes, cudaMemcpyDeviceToHost),
                   "psd read"))
        {
            return false;
        }
    }
    if (waveIdOut)
    {
        *waveIdOut = waveId;
    }
    return true;
}

bool
SlsChanCuda::isWaveAlive(uint64_t waveId) const
{
    return m_impl->waves.count(waveId) != 0;
}

void
SlsChanCuda::releaseWave(uint64_t waveId)
{
    Impl& im = *m_impl;
    auto pos = std::find(im.waveOrder.begin(), im.waveOrder.end(), waveId);
    if (pos != im.waveOrder.end())
    {
        im.waveOrder.erase(pos);
    }
    auto it = im.waves.find(waveId);
    if (it == im.waves.end())
    {
        return;
    }
    im.waveBytes -= it->second.bytes;
    if (im.waveFree.size() < 16)
    {
        im.waveFree.push_back(it->second);
    }
    else
    {
        cudaFree(it->second.p);
    }
    im.waves.erase(it);
}

std::vector<uint64_t>
SlsChanCuda::wavesEvictedBy(uint64_t outBytes) const
{
    const Impl& im = *m_impl;
    std::vector<uint64_t> victims;
    // The allocation rule of deferredContract: a free wave that fits, else a
    // power-of-two bucket of at least 1 MB.
    uint64_t allocBytes = 0;
    for (const auto& w : im.waveFree)
    {
        if (w.bytes >= outBytes)
        {
            allocBytes = w.bytes;
            break;
        }
    }
    if (allocBytes == 0)
    {
        allocBytes = 1ull << 20;
        while (allocBytes < outBytes)
        {
            allocBytes <<= 1;
        }
    }
    uint64_t bytes = im.waveBytes + allocBytes;
    size_t remaining = im.waveOrder.size() + 1;
    for (uint64_t id : im.waveOrder)
    {
        if (bytes <= im.poolBudget || remaining <= 1)
        {
            break;
        }
        auto it = im.waves.find(id);
        if (it != im.waves.end())
        {
            bytes -= it->second.bytes;
        }
        victims.push_back(id);
        --remaining;
    }
    return victims;
}

bool
SlsChanCuda::readWaveSlabs(const std::vector<SlabReadSpec>& slabs,
                           std::vector<std::complex<float>>& out)
{
    Scoped _t(m_impl->tm.slabs);
    Impl& im = *m_impl;
    uint64_t total = 0;
    for (const auto& s : slabs)
    {
        if (!im.waves.count(s.waveId))
        {
            return false;
        }
        total += s.bytes;
    }
    out.resize(total / sizeof(std::complex<float>));
    uint64_t dst = 0;
    for (const auto& s : slabs)
    {
        const auto* src = static_cast<const char*>(im.waves[s.waveId].p) + s.srcOffset;
        if (!Check(cudaMemcpyAsync(reinterpret_cast<char*>(out.data()) + dst,
                                   src,
                                   s.bytes,
                                   cudaMemcpyDeviceToHost,
                                   nullptr),
                   "slab read"))
        {
            return false;
        }
        dst += s.bytes;
    }
    return Check(cudaStreamSynchronize(nullptr), "slab sync");
}

std::vector<float>
SlsChanCuda::computeInterfCovBatchResident(const std::vector<CovCopySpec>& copies,
                                           uint64_t chanBytes,
                                           const std::vector<uint32_t>& desc,
                                           const std::vector<float>& noiseFlat,
                                           uint32_t nChunks,
                                           uint32_t nRxPorts,
                                           uint32_t nTxPorts,
                                           uint32_t nRb)
{
    Scoped _t(m_impl->tm.cov);
    ++m_impl->tm.nCov;
    Impl& im = *m_impl;
    if (!im.ready || copies.empty() || chanBytes == 0 || nChunks == 0)
    {
        return {};
    }
    if (!im.covChan.Ensure(chanBytes))
    {
        return {};
    }
    // One gather per source wave (uniform region size per batch).
    std::map<uint64_t, std::vector<std::array<uint32_t, 2>>> byWave;
    const uint64_t elems = copies.front().bytes / sizeof(std::complex<float>);
    for (const auto& cp : copies)
    {
        if (!im.waves.count(cp.waveId) || cp.bytes != copies.front().bytes)
        {
            return {};
        }
        byWave[cp.waveId].push_back({uint32_t(cp.srcOffset / sizeof(std::complex<float>)),
                                     uint32_t(cp.dstOffset / sizeof(std::complex<float>))});
    }
    for (auto& [wid, specs] : byWave)
    {
        if (!im.covSpec.Upload(specs))
        {
            return {};
        }
        uint32_t nSpec = uint32_t(specs.size());
        uint32_t el = uint32_t(elems);
        void* srcP = im.waves[wid].p;
        void* args[] = {&nSpec, &el, &im.covSpec.p, &srcP, &im.covChan.p};
        if (!im.Launch(im.kDhGather, nSpec * ((el + 7) / 8), args))
        {
            return {};
        }
    }
    if (!im.covDesc.Upload(desc) || !im.covNoise.Upload(noiseFlat))
    {
        return {};
    }
    const uint64_t perCov = uint64_t(nRxPorts) * nRxPorts * nRb;
    const uint64_t outBytes = nChunks * perCov * sizeof(std::complex<float>);
    if (!im.covOut.Ensure(outBytes))
    {
        return {};
    }
    void* args[] = {&nChunks,
                    &nRxPorts,
                    &nTxPorts,
                    &nRb,
                    &im.covChan.p,
                    &im.covDesc.p,
                    &im.covNoise.p,
                    &im.covOut.p};
    if (!im.Launch(im.kCovBatch, uint32_t(nChunks * perCov), args))
    {
        return {};
    }
    std::vector<float> out(outBytes / sizeof(float));
    if (!Check(cudaMemcpy(out.data(), im.covOut.p, outBytes, cudaMemcpyDeviceToHost), "cov read"))
    {
        return {};
    }
    return out;
}

std::vector<float>
SlsChanCuda::computeInterfCov(const std::vector<float>& chanFlat,
                              const std::vector<float>& noisePerRb,
                              uint32_t nRxPorts,
                              uint32_t nTxPorts,
                              uint32_t nRb,
                              uint32_t nInterferers)
{
    Impl& im = *m_impl;
    if (!im.ready || nRxPorts == 0 || nRb == 0)
    {
        return {};
    }
    if (!im.covChan.Upload(chanFlat) || !im.covNoise.Upload(noisePerRb))
    {
        return {};
    }
    const std::vector<uint32_t> desc{0u, nInterferers};
    if (!im.covDesc.Upload(desc))
    {
        return {};
    }
    const uint64_t perCov = uint64_t(nRxPorts) * nRxPorts * nRb;
    const uint64_t outBytes = perCov * sizeof(std::complex<float>);
    if (!im.covOut.Ensure(outBytes))
    {
        return {};
    }
    uint32_t one = 1;
    void* args[] = {&one,
                    &nRxPorts,
                    &nTxPorts,
                    &nRb,
                    &im.covChan.p,
                    &im.covDesc.p,
                    &im.covNoise.p,
                    &im.covOut.p};
    if (!im.Launch(im.kCovBatch, uint32_t(perCov), args))
    {
        return {};
    }
    std::vector<float> out(outBytes / sizeof(float));
    if (!Check(cudaMemcpy(out.data(), im.covOut.p, outBytes, cudaMemcpyDeviceToHost), "cov read"))
    {
        return {};
    }
    return out;
}

std::vector<float>
SlsChanCuda::pairSweep(uint32_t nPairs,
                       uint32_t nTx,
                       uint32_t nRx,
                       uint32_t numRb,
                       uint32_t sElems,
                       uint32_t uElems,
                       uint32_t uPorts,
                       const std::vector<std::array<uint32_t, 4>>& meta,
                       const std::vector<std::complex<float>>& hFlat,
                       const std::vector<float>& delayFlat,
                       const std::vector<float>& rbfRel,
                       const std::vector<std::complex<float>>& txwFlat,
                       const std::vector<std::complex<float>>& rxwFlat,
                       const std::vector<std::complex<float>>& dopFlat)
{
    Scoped _t(m_impl->tm.sweep);
    ++m_impl->tm.nSweep;
    Impl& im = *m_impl;
    if (!im.ready || nPairs == 0 || nTx == 0 || nRx == 0 || !im.psH.Upload(hFlat))
    {
        return {};
    }
    return im.Sweep(nPairs,
                    nTx,
                    nRx,
                    numRb,
                    sElems,
                    uElems,
                    uPorts,
                    meta,
                    delayFlat,
                    rbfRel,
                    txwFlat,
                    rxwFlat,
                    dopFlat);
}

void
SlsChanCuda::SetSweepSources(std::vector<ChanSlotSource> sources)
{
    m_impl->sweepSrc = std::move(sources);
}

std::vector<float>
SlsChanCuda::pairSweepDeviceH(uint32_t nPairs,
                              uint32_t nTx,
                              uint32_t nRx,
                              uint32_t numRb,
                              uint32_t sElems,
                              uint32_t uElems,
                              uint32_t uPorts,
                              const std::vector<std::array<uint32_t, 4>>& meta,
                              const std::vector<float>& delayFlat,
                              const std::vector<float>& rbfRel,
                              const std::vector<std::complex<float>>& txwFlat,
                              const std::vector<std::complex<float>>& rxwFlat,
                              const std::vector<std::complex<float>>& dopFlat)
{
    Scoped _t(m_impl->tm.sweep);
    ++m_impl->tm.nSweep;
    Impl& im = *m_impl;
    if (!im.ready || nPairs == 0 || nTx == 0 || nRx == 0 || im.sweepSrc.empty())
    {
        return {};
    }
    uint64_t elems = 0;
    for (const auto& s : im.sweepSrc)
    {
        elems = std::max<uint64_t>(elems,
                                   s.dstOffset / sizeof(std::complex<float>) +
                                       uint64_t(s.nTaps) * s.uE * s.sE);
    }
    if (!im.psH.Ensure(elems * sizeof(std::complex<float>)) || !im.GatherCir(im.sweepSrc, im.psH.p))
    {
        return {};
    }
    return im.Sweep(nPairs,
                    nTx,
                    nRx,
                    numRb,
                    sElems,
                    uElems,
                    uPorts,
                    meta,
                    delayFlat,
                    rbfRel,
                    txwFlat,
                    rxwFlat,
                    dopFlat);
}

} // namespace ns3
