// This is a mostly AI translated version of the original Nvidia source for GPU compute,
// but ported to WGPU for cross-platform support
// https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/testBenches/chanModels/src/sls_chan_src/sls_chan_large_scale_GPU.cu

// ===========================================================================
// sls_chan.wgsl -- WGSL port of sls_chan.cu (wgpu 0.20+)
// ===========================================================================
// Struct field order/padding MUST match your sls_chan.cuh exactly.
// All uint8_t fields are widened to u32 for alignment.
// ===========================================================================

// -- Constants --------------------------------------------------------------
const PI:           f32 = 3.14159265358979323846;
const SCENARIO_UMA: u32 = 0u;
const SCENARIO_UMI: u32 = 1u;
const SCENARIO_RMA: u32 = 2u;
const SCENARIO_INH_MIXED: u32 = 3u;  // InH-OfficeMixed
const SCENARIO_INH_OPEN:  u32 = 4u;  // InH-OfficeOpen

const SF_IDX:  u32 = 0u;
const K_IDX:   u32 = 1u;
const DS_IDX:  u32 = 2u;
const ASD_IDX: u32 = 3u;
const ASA_IDX: u32 = 4u;
const ZSD_IDX: u32 = 5u;
const ZSA_IDX: u32 = 6u;
const D_T_IDX: u32 = 7u;   // delta_tau CRN column

const LOS_MATRIX_SIZE:  u32 = 7u;
const NLOS_MATRIX_SIZE: u32 = 6u;
const O2I_MATRIX_SIZE:  u32 = 6u;

// Max filter length = 2*floor(3*120)+1 = 721
const MAX_FILTER_LEN: u32 = 721u;

// -- Structs ----------------------------------------------------------------
// Pad every struct to 16-byte multiples so std430 layout matches host-side.

struct Vec3f { x: f32, y: f32, z: f32, _p: f32 }

struct CellParam {
    cid: u32,
    siteId: u32,
    loc: vec3<f32>,
    antPanelIdx: u32,
    antPanelOrientation: vec3<f32>,
    monostaticInd: u32,
    _pad1: u32,
    _pad2: u32,
    secondAntPanelIdx: u32,
    secondAntPanelOrientation: vec3<f32>,
}

struct UtParam {
    loc:                  Vec3f,
    d_2d_in:              f32,
    outdoor_ind:          u32,   // 0 = indoor, 1 = outdoor
    o2i_penetration_loss: f32,
    _p:                   f32,
    // Add remaining UtParam fields here
}

struct SystemLevelConfig {
    scenario:                     u32,
    enable_propagation_delay:     u32,
    o2i_building_penetr_loss_ind: u32,
    o2i_car_penetr_loss_ind:      u32,
    force_los_prob_indoor:        f32,  // force_los_prob[0]
    force_los_prob_outdoor:       f32,  // force_los_prob[1]
    _p:                           vec2<f32>,
}

struct SimConfig {
    center_freq_hz: f32,
    _p0: f32, _p1: f32, _p2: f32,
}

struct CmnLinkParams {
    sqrtCorrMatLos:  array<f32, 49>,  // 7x7 lower-triangular
    sqrtCorrMatNlos: array<f32, 36>,  // 6x6
    sqrtCorrMatO2i:  array<f32, 36>,  // 6x6
    mu_K:            array<f32, 4>,  // [NLOS, LOS, O2I] + pad
    sigma_K:         array<f32, 4>,
    mu_lgDS:         array<f32, 4>,  // [NLOS, LOS, O2I] + pad
    sigma_lgDS:      array<f32, 4>,
    mu_lgASD:        array<f32, 4>,  // [NLOS, LOS, O2I] + pad
    sigma_lgASD:     array<f32, 4>,
    mu_lgASA:        array<f32, 4>,  // [NLOS, LOS, O2I] + pad
    sigma_lgASA:     array<f32, 4>,
    mu_lgZSA:        array<f32, 4>,  // [NLOS, LOS, O2I] + pad
    sigma_lgZSA:     array<f32, 4>,
    mu_lgDT:         array<f32, 4>,  // delta_tau means: [NLOS, LOS, O2I] + pad
    sigma_lgDT:      array<f32, 4>,  // delta_tau sigmas
    lgfc:            f32,
    _pad:            array<u32, 2>,  // pad to 16-byte boundary
}

struct LinkParams {
    d2d: f32, d2d_in: f32, d2d_out: f32, d3d: f32,
    d3d_in: f32, d3d_out: f32,
    phi_LOS_AOD: f32, phi_LOS_AOA: f32,
    theta_LOS_ZOD: f32, theta_LOS_ZOA: f32,
    losInd: u32, pathloss: f32,
    SF: f32, K: f32, DS: f32, ASD: f32, ASA: f32, ZSD: f32, ZSA: f32,
    mu_lgZSD: f32, sigma_lgZSD: f32, mu_offset_ZOD: f32,
    delta_tau: f32,  // Excess delay per 3GPP TR 38.901 Table 7.6.9-1
}

// Uniforms for calLinkParamKernel
struct LinkParamUniforms {
    maxX: f32, minX: f32, maxY: f32, minY: f32,
    nSite: u32, nUT: u32, nSectorPerSite: u32,
    updatePLAndPenetrationLoss: u32,  // bool as u32
    updateAllLSPs: u32,
    updateLosState: u32,
    updateOptionalPl: u32,    // optional PL indicator
    nX: i32, nY: i32,   // pre-computed final CRN grid dimensions
    nearestLsp: u32,    // 1 = sample the nearest CRN pixel (independent LSP draws, no
                        // inter-UE consistency): bilinear mixing of 4 independent pixels
                        // would leave the marginal variance at ~0.44
    sparse: u32,        // 1 = the slots come from slot_desc (dispatch (1, ceil(nUT/256)))
    // Correlation of neighbouring pixels per field (LOS 0-7, NLOS 8-14,
    // O2I 15-21), packed four per vec4 (uniform arrays have a 16-byte stride).
    crnRho: array<vec4<f32>, 6>,
}

// One slot of the link table (SlotDescGpu). ids = (site, ut, crn, seed): the
// cell and terminal of the link, the correlated random field of its site or
// CRN_NONE to hash the large-scale draws per link from seed, and the seed.
// txLoc.w > 0.5 marks a wrapped transmitter position; vTx is the velocity of a
// transmitting terminal (zero for a base station).
struct SlotDesc {
    ids   : vec4<u32>,
    txLoc : vec4<f32>,
    vTx   : vec4<f32>,
}
const SLOT_DEAD : u32 = 0xFFFFFFFFu;
const CRN_NONE  : u32 = 0xFFFFFFFFu;

fn slot_hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

// Standard normal draw for column col of a link's large-scale parameters
// (Box-Muller on two hashed uniforms): a link whose site has no correlated
// random field draws its parameters independently, as the CPU model does
// without inter-UE spatial consistency, and keeps them while the link lives.
fn slot_normal(seed: u32, col: u32) -> f32 {
    let a = slot_hash(seed ^ slot_hash(col * 2u + 1u));
    let b = slot_hash(a ^ 0x9E3779B9u);
    let u1 = (f32(a >> 8u) + 0.5) / 16777216.0;
    let u2 = (f32(b >> 8u) + 0.5) / 16777216.0;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

// Uniforms for generateSingleCRNKernel
struct CRNGenUniforms {
    maxX: f32, minX: f32, maxY: f32, minY: f32,
    corrDist:        f32,
    maxRngStates:    u32,
    outputGridOffset: u32,
    _pad:            u32,
    nX:   u32,   // grid width  in pixels
    nY:   u32,   // grid height in pixels
    step: f32,   // metres per pixel
    _pad2: u32,
    boundX: f32,  // = maxX - minX (for padded grid calc)
    boundY: f32,  // = maxY - minY (for padded grid calc)
    rowOffset:    u32,  // Y-axis offset for chunking (in pixels)
    chunkY:       u32,  // number of rows in this chunk (0 = full grid)
};

// Uniforms for normalizeCRNGridsKernel
struct NormUniforms {
    totalElements: u32,
    gridOffset:    u32,   // element offset within the flat buffer
    _pad0: u32, _pad1: u32,
}

// RNG state -- xoshiro128** (replaces curandState)
struct RngState { s0: u32, s1: u32, s2: u32, s3: u32 }

// -- RNG helpers ------------------------------------------------------------
fn rotl32(x: u32, k: u32) -> u32 { return (x << k) | (x >> (32u - k)); }

fn rng_next(s: ptr<function, RngState>) -> u32 {
    let result = rotl32((*s).s1 * 5u, 7u) * 9u;
    let t = (*s).s1 << 9u;
    (*s).s2 ^= (*s).s0;
    (*s).s3 ^= (*s).s1;
    (*s).s1 ^= (*s).s2;
    (*s).s0 ^= (*s).s3;
    (*s).s2 ^= t;
    (*s).s3 = rotl32((*s).s3, 11u);
    return result;
}

fn rand_uniform(s: ptr<function, RngState>) -> f32 {
    return f32(rng_next(s)) * (1.0 / 4294967296.0);
}

// Box-Muller normal (replaces curand_normal)
fn rand_normal(s: ptr<function, RngState>) -> f32 {
    let u1 = max(rand_uniform(s), 1.175494e-38);
    let u2 = rand_uniform(s);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

// -- Device-equivalent math helpers ----------------------------------------
fn log10(x: f32) -> f32 { return log(x) / log(10.0); }

fn cal_los_prob(scenario: u32, d_2d_out: f32, h_ut: f32,
               force_indoor: f32, force_outdoor: f32,
               outdoor_ind: u32) -> f32 {
    let forced = select(force_indoor, force_outdoor, outdoor_ind == 1u);
    if forced >= 0.0 && forced <= 1.0 { return forced; }
    switch scenario {
        case SCENARIO_UMA: {
            if d_2d_out <= 18.0 { return 1.0; }
            let c = select(0.0, pow((h_ut - 13.0) / 10.0, 1.5), h_ut > 13.0);
            return ((18.0 / d_2d_out) + exp(-d_2d_out / 63.0) * (1.0 - 18.0 / d_2d_out)) *
                   (1.0 + c * 1.25 * pow(d_2d_out / 100.0, 3.0) * exp(-d_2d_out / 150.0));
        }
        case SCENARIO_UMI: {
            if d_2d_out <= 18.0 { return 1.0; }
            return (18.0 / d_2d_out) + exp(-d_2d_out / 36.0) * (1.0 - 18.0 / d_2d_out);
        }
        case SCENARIO_RMA: {
            if d_2d_out <= 10.0 { return 1.0; }
            return exp(-(d_2d_out - 10.0) / 1000.0);
        }
        case SCENARIO_INH_MIXED: {
            // TR 38.901 Table 7.4.2-1, InH-Office Mixed
            if d_2d_out <= 1.2 { return 1.0; }
            if d_2d_out < 6.5 { return exp(-(d_2d_out - 1.2) / 4.7); }
            return exp(-(d_2d_out - 6.5) / 32.6) * 0.32;
        }
        case SCENARIO_INH_OPEN: {
            // TR 38.901 Table 7.4.2-1, InH-Office Open
            if d_2d_out <= 5.0 { return 1.0; }
            if d_2d_out <= 49.0 { return exp(-(d_2d_out - 5.0) / 70.8); }
            return exp(-(d_2d_out - 49.0) / 211.7) * 0.54;
        }
        default: { return 0.0; }
    }
}

fn uma_los_pl(d2d: f32, d3d: f32, h_bs: f32, h_ut: f32, fc: f32,
              s: ptr<function, RngState>) -> f32 {
    let dv = max(d2d, 10.0);
    let g  = select(0.0, 1.25 * pow(dv / 100.0, 3.0) * exp(-dv / 150.0), dv > 18.0);
    let c  = select(0.0, pow((h_ut - 13.0) / 10.0, 1.5) * g, h_ut >= 13.0);
    var h_e: f32;
    if rand_uniform(s) <= 1.0 / (1.0 + c) {
        h_e = 1.0;
    } else {
        let n = i32((h_ut - 1.5 - 12.0) / 3.0) + 1;
        h_e = 12.0 + f32(clamp(i32(rand_uniform(s) * f32(n)), 0, n - 1)) * 3.0;
    }
    let d_bp = 4.0 * (h_bs - h_e) * (h_ut - h_e) * fc * (10.0 / 3.0);
    let pl1  = 28.0 + 22.0 * log10(d3d) + 20.0 * log10(fc);
    let pl2  = 28.0 + 40.0 * log10(d3d) + 20.0 * log10(fc)
             - 9.0  * log10(d_bp * d_bp + (h_bs - h_ut) * (h_bs - h_ut));
    return select(pl2, pl1, dv <= d_bp);
}

fn umi_los_pl(d2d: f32, d3d: f32, h_bs: f32, h_ut: f32, fc: f32) -> f32 {
    let d_bp = 4.0 * h_bs * h_ut * fc * (10.0 / 3.0);
    let pl1  = 32.4 + 21.0 * log10(d3d) + 20.0 * log10(fc);
    let pl2  = 32.4 + 40.0 * log10(d3d) + 20.0 * log10(fc)
             - 9.5  * log10(d_bp * d_bp + (h_bs - h_ut) * (h_bs - h_ut));
    return select(pl2, pl1, d2d <= d_bp);
}

fn rma_los_pl(d2d: f32, d3d: f32, h_bs: f32, h_ut: f32, fc: f32) -> f32 {
    let d_bp = 2.0 * PI * h_bs * h_ut * fc * (10.0 / 3.0);
    let h    = 5.0;
    let pl1  = 20.0 * log10(40.0 * PI * d3d * fc / 3.0)
             + min(0.03  * pow(h, 1.72), 10.0)    * log10(d3d)
             - min(0.044 * pow(h, 1.72), 14.77)
             + 0.002 * log10(h) * d3d;
    return select(pl1 + 40.0 * log10(d3d / d_bp), pl1, d2d <= d_bp);
}

fn cal_pl(cell_loc: Vec3f, ut_loc: Vec3f,
          scenario: u32, fc: f32, is_los: bool, optional_pl: bool,
          s: ptr<function, RngState>) -> f32 {
    let dx = cell_loc.x - ut_loc.x;
    let dy = cell_loc.y - ut_loc.y;
    let dz = cell_loc.z - ut_loc.z;
    let d3d = sqrt(dx*dx + dy*dy + dz*dz);
    let d2d = sqrt(dx*dx + dy*dy);
    let h_bs = cell_loc.z;  let h_ut = ut_loc.z;
    if is_los {
        switch scenario {
            case SCENARIO_UMA: { return uma_los_pl(d2d, d3d, h_bs, h_ut, fc, s); }
            case SCENARIO_UMI: { return umi_los_pl(d2d, d3d, h_bs, h_ut, fc); }
            case SCENARIO_RMA: { return rma_los_pl(d2d, d3d, h_bs, h_ut, fc); }
            default:           { return 0.0; }
        }
    } else if optional_pl {
        switch scenario {
            case SCENARIO_UMA: { return 32.4 + 20.0*log10(fc) + 30.0*log10(d3d); }
            case SCENARIO_UMI: { return 32.4 + 20.0*log10(fc) + 31.9*log10(d3d); }
            case SCENARIO_RMA: { return rma_los_pl(d2d, d3d, h_bs, h_ut, fc); }
            default:           { return 0.0; }
        }
    } else {
        switch scenario {
            case SCENARIO_UMA: {
                let pl1 = uma_los_pl(d2d, d3d, h_bs, h_ut, fc, s);
                let nlos = 13.54 + 39.08*log10(d3d) + 20.0*log10(fc)
                         - 0.6*(h_ut - 1.5);
                return max(pl1, nlos);
            }
            case SCENARIO_UMI: {
                let pl1 = umi_los_pl(d2d, d3d, h_bs, h_ut, fc);
                return max(pl1, 32.4 + 20.0 * log10(fc) + 31.9 * log10(d3d));
            }
            case SCENARIO_RMA: {
                let pl1 = rma_los_pl(d2d, d3d, h_bs, h_ut, fc);
                let W = 20.0; let h = 5.0;
                let nlos = 161.04 - 7.1*log10(W) + 7.5*log10(h)
                         - (24.37 - 3.7*pow(h/h_bs, 2.0)) * log10(h_bs)
                         + (43.42 - 3.1*log10(h_bs)) * (log10(d3d) - 3.0)
                         + 20.0*log10(fc)
                         - (3.2*pow(log10(11.75*h_ut), 2.0) - 4.97);
                return max(pl1, nlos);
            }
            default: { return 0.0; }
        }
    }
}

fn cal_sf_std(scenario: u32, is_los: bool, is_indoor: bool,
              fc: f32, d2d: f32, h_bs: f32, h_ut: f32, optionalPl: u32) -> f32 {
    if is_los {
        switch scenario {
            case SCENARIO_UMA: {
                // TR 36.777 Table B-3: UMa-AV LOS
                if (h_ut > 22.5) { return 4.64 * exp(-0.0066 * h_ut); }
                return select(7.0, 4.0, fc < 6e9f);
            }
            case SCENARIO_UMI: {
                // TR 36.777 Table B-3: UMi-AV LOS
                if (h_ut > 22.5) { return max(5.0 * exp(-0.01 * h_ut), 2.0); }
                return select(7.0, 4.0, fc < 6e9f);
            }
            case SCENARIO_RMA: {
                // TR 36.777 Table B-3: RMa-AV LOS
                if is_indoor { return 8.0; }
                let d_bp = 2.0 * PI * h_bs * h_ut * fc / 3.0e8;
                return select(6.0, 4.0, d2d <= d_bp);
            }
            default: { return 4.0; }
        }
    } else {
        switch scenario {
            case SCENARIO_UMA: {
                // TR 36.777 Table B-3: UMa-AV NLOS
                if (h_ut > 22.5) { return 6.0; }
                return select(7.0, select(7.8, 6.0, optionalPl != 0u), fc < 6e9f);
            }
            case SCENARIO_UMI: {
                // TR 36.777 Table B-3: UMi-AV NLOS
                if (h_ut > 22.5) { return 8.0; }
                return select(7.0, select(8.2, 7.82, optionalPl != 0u), fc < 6e9f);
            }
            default:           { return 6.0; }
        }
    }
}

// -- fill_crn_kernel: group 0 ----------------------------------------------
@group(0) @binding(0) var<uniform>             fill_uni:    CRNGenUniforms;
@group(0) @binding(1) var<storage, read_write> fill_temp:   array<f32>;
@group(0) @binding(2) var<storage, read_write> fill_rng:    array<RngState>;

var<workgroup> wg_filter: array<f32, MAX_FILTER_LEN>;

@compute @workgroup_size(256, 1, 1)
fn fill_crn_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let uni      = fill_uni;
    // step = metres per grid cell. The filter pad and grid extent are both in
    // *pixels*, so divide the metre-valued corrDist / bound by step.
    let step     = max(uni.step, 1.0);
    // Correlation distance and pad expressed in pixels.
    let corr_px  = uni.corrDist / step;
    let D        = select(3.0 * corr_px, 0.0, corr_px == 0.0);
    let iD       = u32(D);
    // EVERY channel produces a FULL uni.nX x uni.nY output grid (the slot
    // dimensions the sampler maps the deployment extent onto). Previously
    // each channel produced its own smaller bound-derived rectangle inside
    // the slot while lsp_at_loc_* sampled the full slot: positions
    // compressed/landed on unwritten cells and the effective per-channel
    // sigma collapsed by ~corr_max/corr (measured SF sigma 0.94 dB vs the
    // spec's 4 dB). The white-noise fill is padded by this channel's own
    // filter support; tempBuf is sized for the max-corr pad, so every
    // channel fits.
    let padded_nx = uni.nX + 2u * iD;
    let padded_ny = uni.nY + 2u * iD;
    let total_pad = padded_nx * padded_ny;

    // Use chunkY to compute total elements for this chunk
    let chunk_ny = select(padded_ny, uni.chunkY, uni.chunkY > 0u);
    let chunk_total = padded_nx * chunk_ny;

    let tid = gid.x + uni.rowOffset;
    let total_threads = 128u * 256u;
    let pad_per_thr   = (chunk_total + total_threads - 1u) / total_threads;
    let rng_id        = tid % uni.maxRngStates;
    var rng           = fill_rng[rng_id];

    for (var e = 0u; e < pad_per_thr; e++) {
        let idx = tid * pad_per_thr + e;
        if idx < chunk_total { fill_temp[idx] = rand_normal(&rng); }
    }
    fill_rng[rng_id] = rng;
}

// -- convolve_crn_kernel: group 1 ------------------------------------------
@group(0) @binding(3) var<storage, read_write> conv_output: array<f32>;

// -- Entry point 2: convolve fill_temp -> conv_output ------------------------
@compute @workgroup_size(256, 1, 1)
fn convolve_crn_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id)  lid: vec3<u32>,
) {
    let uni      = fill_uni;
    // Pixel-domain correlation length: corrDist (m) / step (m/px). All
    // sizing below works in pixels.
    let step     = max(uni.step, 1.0);
    let corr_px  = select(uni.corrDist / step, 0.0, uni.corrDist == 0.0);
    let D        = 3.0 * corr_px;
    let iD       = u32(D);
    let L        = select(2u * iD + 1u, 1u, corr_px == 0.0);
    // EVERY channel emits the FULL uni.nX x uni.nY slot (see the matching
    // comment in fill_crn_kernel): the sampler maps the deployment extent
    // onto [0, nX-1] x [0, nY-1], so the whole slot must hold valid field.
    // Orientation matches the sampler's `y * nX + x` indexing: ci = y row,
    // cj = x column.
    let final_nx = uni.nX;
    let final_ny = uni.nY;
    let padded_nx = final_nx + L - 1u;
    let padded_ny = final_ny + L - 1u;
    let stride_nx = uni.nX;
    let chunk_ny  = select(final_ny, uni.chunkY, uni.chunkY > 0u);
    let valid_total = final_nx * chunk_ny;

    let total_threads = 128u * 256u;
    let elems_per_thr = (valid_total + total_threads - 1u) / total_threads;
    let tid = gid.x + gid.y * 256u + uni.rowOffset;

    if lid.x == 0u {
        if corr_px == 0.0 {
            wg_filter[0] = 1.0;
        } else {
            // L2 normalization (divide by sqrt(sum w^2) per axis): a
            // weighted sum of iid N(0,1) then has EXACTLY unit variance,
            // so the filtered field is marginally N(0,1) by construction.
            // The previous sum-normalization (divide by sum w) collapsed
            // the variance to ~(sum w^2)^2 in 2D -- the LSP draws came out
            // 2-6x under-dispersed and normalize_crn's empirical
            // standardization could not reliably restore it (its sample
            // std over a spatially-correlated field is itself biased).
            var wsum2 = 0.0;
            for (var k = 0u; k < L; k++) {
                wg_filter[k] = exp(-abs(f32(k) - f32(iD)) / corr_px);
                wsum2 += wg_filter[k] * wg_filter[k];
            }
            let inv = 1.0 / sqrt(wsum2);
            for (var k = 0u; k < L; k++) {
                wg_filter[k] *= inv;
            }
        }
    }
    workgroupBarrier();

    for (var e = 0u; e < elems_per_thr; e++) {
        let lin = tid * elems_per_thr + e;
        if lin >= valid_total { break; }
        // ci = y row [0, chunk_ny), cj = x column [0, final_nx): the write
        // index ci*nX + cj matches lsp_at_loc_*'s `y0*nx + x0`.
        let ci = lin / final_nx;
        let cj = lin % final_nx;
        var s  = 0.0;
        if corr_px == 0.0 {
            s = fill_temp[ci * padded_nx + cj];
        } else {
            for (var di = 0u; di < L; di++) {
                for (var dj = 0u; dj < L; dj++) {
                    let pi = ci + di; let pj = cj + dj;
                    if pi < padded_ny && pj < padded_nx {
                        s += wg_filter[di] * wg_filter[dj] *
                             fill_temp[pi * padded_nx + pj];
                    }
                }
            }
        }
        conv_output[uni.outputGridOffset + ci * stride_nx + cj] = s;
    }
}

// -- Bindings -- normalize_crn_kernel  (4, 5) ----------------------------
@group(0) @binding(4) var<uniform>             norm_uni:    NormUniforms;
@group(0) @binding(5) var<storage, read_write> norm_buffer: array<f32>;

var<workgroup> wg_sum:  array<f32, 256>;
var<workgroup> wg_sum2: array<f32, 256>;

// normalizeCRNGridsKernel
// Dispatch: grid = (1, 1, 1),  workgroup = (256, 1, 1)
// One dispatch per grid; set gridOffset in the uniform.
// Note: normalize uses a single workgroup that loops internally, so no 2D change needed.
@compute @workgroup_size(256, 1, 1)
fn normalize_crn_kernel(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid   = lid.x;
    let total = norm_uni.totalElements;
    let base  = norm_uni.gridOffset;

    // Pass 1: accumulate sum and sum-of-squares
    var local_sum  = 0.0;
    var local_sum2 = 0.0;
    for (var i = tid; i < total; i += 256u) {
        let v = norm_buffer[base + i];
        local_sum  += v;
        local_sum2 += v * v;
    }
    wg_sum[tid]  = local_sum;
    wg_sum2[tid] = local_sum2;
    workgroupBarrier();

    var s = 128u;
    while (s > 0u) {
        if tid < s {
            wg_sum[tid]  += wg_sum[tid + s];
            wg_sum2[tid] += wg_sum2[tid + s];
        }
        workgroupBarrier();
        s >>= 1u;
    }

    if tid == 0u {
        let mean     = wg_sum[0] / f32(total);
        let variance = wg_sum2[0] / f32(total) - mean * mean;
        wg_sum[0] = mean;
        let safeVariance = max(variance, 1e-10);
        wg_sum[1] = 1.0 / sqrt(safeVariance);
    }
    workgroupBarrier();

    let mean    = wg_sum[0];
    let inv_std = wg_sum[1];
    for (var i = tid; i < total; i += 256u) {
        norm_buffer[base + i] = (norm_buffer[base + i] - mean) * inv_std;
    }
}

// -- Bindings -- calLinkParamKernel ------------------------------------------
@group(0) @binding(6)  var<uniform>            link_uni:         LinkParamUniforms;
@group(0) @binding(7)  var<storage, read>       cell_params:      array<CellParam>;
@group(0) @binding(8)  var<storage, read>       ut_params:        array<UtParam>;
@group(0) @binding(9)  var<storage, read>       sys_config:       array<SystemLevelConfig>;
@group(0) @binding(10)  var<storage, read>       sim_config:       array<SimConfig>;
@group(0) @binding(11)  var<storage, read>       cmn_link:         array<CmnLinkParams>;
@group(0) @binding(12)  var<storage, read_write> link_params:      array<LinkParams>;
@group(0) @binding(13)  var<storage, read_write> rng_states_lp:    array<RngState>;
// Combined CRN buffer: concat(LOS data | NLOS data | O2I data) along the
// element axis. `crn_offsets` is similarly concat(losOffs | nlosOffs |
// o2iOffs) -- losOffs has nSite*8 entries pointing into the LOS region,
// nlosOffs has nSite*7 pointing into the NLOS region, etc. The host
// pre-bakes the per-section base offset into the values so a single
// indexed lookup `crn_data[crn_offsets[idx] + xy]` finds the right
// sample without per-call section arithmetic.
//
// Why: the previous layout used 6 separate storage bindings
// (3 data + 3 offsets), which together with the other LSP inputs put
// cal_link_param_kernel at 13 storage buffers per stage -- over the
// WebGPU spec default of 10. Folding to 2 bindings (1 data + 1
// offsets) brings the kernel to 9 SSBOs/stage, which is the limit
// Dawn enforces by default.
@group(0) @binding(14)  var<storage, read>       crn_data:         array<f32>;
@group(0) @binding(15)  var<storage, read>       crn_offsets:      array<u32>; // nSite*(8+7+7)
// The link table, indexed like link_params. In the dense grid it only carries
// per-link transmitter positions: wraparound gives a link a transmitter placed
// at a virtual, receiver-relative position, so the geometry of a link is not a
// property of its cell alone and cell_params cannot carry it. txLoc.w > 0.5
// marks an entry the host filled in; the buffer is one dummy element when the
// host has nothing to say, and the cell's own position is used. A sparse table
// (link_uni.sparse) also names each slot's site, terminal and random field.
@group(0) @binding(16)  var<storage, read>       slot_desc:        array<SlotDesc>;

// Seed of the hashed large-scale draws of this invocation's link, 0 when the
// link reads the correlated random fields.
var<private> lsp_hash_seed: u32 = 0u;

// Sample a random field at (gx, gy) pixels. The bilinear interpolant of four
// correlated N(0,1) pixels has a variance below one between the pixels; it is
// divided by its standard deviation, which separates per axis because the field
// does, so the field is continuous and stays N(0,1) everywhere. Sampling the
// nearest pixel instead left blocks of one pixel (about 10 m) in every map.
fn crn_sample(base: u32, gx: f32, gy: f32, nx: i32, ny: i32, rhoIdx: u32) -> f32 {
    if link_uni.nearestLsp == 1u {
        return crn_data[base + u32(i32(round(gy)) * nx + i32(round(gx)))];
    }
    let rho = link_uni.crnRho[rhoIdx / 4u][rhoIdx % 4u];
    let x0 = i32(floor(gx));       let y0 = i32(floor(gy));
    let x1 = min(x0 + 1, nx - 1);  let y1 = min(y0 + 1, ny - 1);
    let dx = gx - f32(x0);         let dy = gy - f32(y0);
    let v00 = crn_data[base + u32(y0 * nx + x0)];
    let v10 = crn_data[base + u32(y0 * nx + x1)];
    let v01 = crn_data[base + u32(y1 * nx + x0)];
    let v11 = crn_data[base + u32(y1 * nx + x1)];
    let v = mix(mix(v00, v10, dx), mix(v01, v11, dx), dy);
    let varX = (1.0 - dx) * (1.0 - dx) + dx * dx + 2.0 * dx * (1.0 - dx) * rho;
    let varY = (1.0 - dy) * (1.0 - dy) + dy * dy + 2.0 * dy * (1.0 - dy) * rho;
    return v / sqrt(varX * varY);
}

// Bilinear interpolation into the combined CRN buffer. `grid_idx` is
// the index WITHIN that section's offsets table (0..nSite*8 for LOS,
// 0..nSite*7 for NLOS/O2I); the section base added below maps it to
// the correct slot in the concatenated `crn_offsets` array.
fn lsp_at_loc_los(grid_idx: u32, x: f32, y: f32, n_x: i32, n_y: i32) -> f32 {
    let uni = link_uni;
    if lsp_hash_seed != 0u { return slot_normal(lsp_hash_seed, grid_idx + 0u); }
    // LOS section starts at index 0 in crn_offsets.
    let base = crn_offsets[grid_idx];
    let nx = n_x; let ny = n_y;
    let norm_x = clamp((x - uni.minX) / (uni.maxX - uni.minX), 0.0, 1.0);
    let norm_y = clamp((y - uni.minY) / (uni.maxY - uni.minY), 0.0, 1.0);
    let gx = norm_x * f32(nx - 1);  let gy = norm_y * f32(ny - 1);
    return crn_sample(base, gx, gy, nx, ny, grid_idx % 8u);
}

fn lsp_at_loc_nlos(grid_idx: u32, x: f32, y: f32, n_x: i32, n_y: i32) -> f32 {
    let uni = link_uni;
    if lsp_hash_seed != 0u { return slot_normal(lsp_hash_seed, grid_idx + 8u); }
    // NLOS section in crn_offsets starts at nSite*8.
    let base = crn_offsets[grid_idx + uni.nSite * 8u];
    let nx = n_x; let ny = n_y;
    let norm_x = clamp((x - uni.minX) / (uni.maxX - uni.minX), 0.0, 1.0);
    let norm_y = clamp((y - uni.minY) / (uni.maxY - uni.minY), 0.0, 1.0);
    let gx = norm_x * f32(nx - 1); let gy = norm_y * f32(ny - 1);
    return crn_sample(base, gx, gy, nx, ny, 8u + grid_idx % 7u);
}

fn lsp_at_loc_o2i(grid_idx: u32, x: f32, y: f32, n_x: i32, n_y: i32) -> f32 {
    let uni = link_uni;
    if lsp_hash_seed != 0u { return slot_normal(lsp_hash_seed, grid_idx + 15u); }
    // O2I section in crn_offsets starts at nSite*(8+7) = nSite*15.
    let base = crn_offsets[grid_idx + uni.nSite * 15u];
    let nx = n_x; let ny = n_y;
    let norm_x = clamp((x - uni.minX) / (uni.maxX - uni.minX), 0.0, 1.0);
    let norm_y = clamp((y - uni.minY) / (uni.maxY - uni.minY), 0.0, 1.0);
    let gx = norm_x * f32(nx - 1); let gy = norm_y * f32(ny - 1);
    return crn_sample(base, gx, gy, nx, ny, 15u + grid_idx % 7u);
}

// -- calLinkParamKernel -----------------------------------------------------
// Dispatch: grid = (nSite, ceil(nUT/256), 1), workgroup = (256, 1, 1)
@compute @workgroup_size(256, 1, 1)
fn cal_link_param_kernel(
    @builtin(workgroup_id)       wg_id:  vec3<u32>,
    @builtin(local_invocation_id) li_id: vec3<u32>,
    @builtin(num_workgroups)     n_wg:   vec3<u32>,
) {
    let uni       = link_uni;
    var site_idx  = wg_id.x;
    var ue_idx    = wg_id.y * 256u + li_id.x;
    if ue_idx >= uni.nUT { return; }

    let link_idx  = site_idx * uni.nUT + ue_idx;
    // Random-field site of the link; a sparse table names it per slot.
    var crn_site  = site_idx;
    if uni.sparse != 0u {
        let ids = slot_desc[link_idx].ids;
        if ids.x == SLOT_DEAD { return; }
        site_idx = ids.x;
        ue_idx   = ids.y;
        crn_site = ids.z;
        if crn_site == CRN_NONE {
            crn_site = 0u;
            lsp_hash_seed = max(ids.w, 1u);
        }
    }
    let first_sec = site_idx * u32(uni.nSectorPerSite);   // sector-0 of this site
    var cell      = cell_params[first_sec];
    let ut        = ut_params[ue_idx];
    if link_idx < arrayLength(&slot_desc) {
        let tx = slot_desc[link_idx].txLoc;
        if tx.w > 0.5 { cell.loc = vec3<f32>(tx.x, tx.y, tx.z); }
    }

    // -- Distances --------------------------------------------------------
    let dx = cell.loc.x - ut.loc.x;  let dy = cell.loc.y - ut.loc.y;
    let d2d     = sqrt(dx*dx + dy*dy);
    let d2d_in  = ut.d_2d_in;
    let d2d_out = d2d - d2d_in;
    let vert    = cell.loc.z - ut.loc.z;
    let d3d     = sqrt(d2d*d2d + vert*vert);
    let d3d_in  = select(0.0, d3d * d2d_in / d2d, d2d > 0.0);
    let d3d_out = d3d - d3d_in;

    link_params[link_idx].d2d     = d2d;
    link_params[link_idx].d2d_in  = d2d_in;
    link_params[link_idx].d2d_out = d2d_out;
    link_params[link_idx].d3d     = d3d;
    link_params[link_idx].d3d_in  = d3d_in;
    link_params[link_idx].d3d_out = d3d_out;

    // -- LOS angles -------------------------------------------------------
    let phi_aod = atan2(ut.loc.y - cell.loc.y, ut.loc.x - cell.loc.x) * (180.0 / PI);
    var phi_aoa = phi_aod + 180.0;
    if phi_aoa > 180.0 { phi_aoa -= 360.0; }
    // atan2 rather than PI - acos(h_diff / d3d): the f32 acos of some back-ends
    // is off by 1e-4 rad, which tilts the LOS steering vector across a large array.
    let h_diff    = cell.loc.z - ut.loc.z;
    let theta_zod = atan2(d2d, -h_diff) * (180.0 / PI);

    link_params[link_idx].phi_LOS_AOD   = phi_aod;
    link_params[link_idx].phi_LOS_AOA   = phi_aoa;
    link_params[link_idx].theta_LOS_ZOD = theta_zod;
    link_params[link_idx].theta_LOS_ZOA = 180.0 - theta_zod;

    // -- RNG state --------------------------------------------------------
    //let global_tid = wg_id.x * n_wg.y * 256u + wg_id.y * 256u + li_id.x;
    //var rng = rng_states_lp[global_tid];
    var rng = rng_states_lp[link_idx];

    let sc = sys_config[0];
    let fc = sim_config[0].center_freq_hz;

    // -- LOS indicator ----------------------------------------------------
    if uni.updateLosState != 0u {
        let p = cal_los_prob(sc.scenario, d2d_out, ut.loc.z,
                             sc.force_los_prob_indoor, sc.force_los_prob_outdoor,
                             ut.outdoor_ind);
        link_params[link_idx].losInd = select(0u, 1u, rand_uniform(&rng) <= p);
    }

    let is_los    = link_params[link_idx].losInd != 0u;
    let is_indoor = ut.outdoor_ind == 0u;
    let lsp_idx   = select(select(1u, 0u, is_los), 2u, is_indoor); // LOS=0,NLOS=1,O2I=2

    // -- Path loss --------------------------------------------------------
    if uni.updatePLAndPenetrationLoss != 0u || uni.updateAllLSPs != 0u {
        var pl = cal_pl(Vec3f(cell.loc.x, cell.loc.y, cell.loc.z, 0.0),
                        Vec3f(ut.loc.x, ut.loc.y, ut.loc.z, 0.0), sc.scenario,
                        fc / 1e9, is_los, false, &rng);
        if ut.outdoor_ind == 0u {
            pl += ut.o2i_penetration_loss;
        }
        link_params[link_idx].pathloss = pl;
    }

    // -- LSPs -------------------------------------------------------------
    if uni.updateAllLSPs != 0u || uni.updatePLAndPenetrationLoss != 0u {
        let cl = cmn_link[0];
        let nx = uni.nX;  let ny = uni.nY;
        let ux = ut.loc.x;  let uy = ut.loc.y;
        // The dispatch is (nSite, ceil(nUT/256), 1) -- wg_id.x is already a
        // site index, not a cell index. Dividing by nSectorPerSite was a bug
        // left over from a per-cell dispatch: it (a) made sites 0/1/2 all
        // read CRN-site-0, sites 3/4/5 share CRN-site-1, etc., and (b) had
        // the upper-third of sites reading uninitialised slots, producing
        // extreme cv[K_IDX] values that underflow K to 0 for ~5 % of links.
        let true_site = crn_site;
        let s7 = true_site * 7u;
        let s8 = true_site * 8u;
        let s6 = true_site * 6u;

        var ucv: array<f32, 8>;  // uncorrelated vars [SF,K,DS,ASD,ASA,ZSD,ZSA,DT]
        if is_indoor {
            // O2I grid: nSite * 7 cols (stride-7 contiguous) -- cols 0-5 are SF/DS/ASD/ASA/ZSD/ZSA.
            // The O2I LSP set in TR 38.901 covers SF/DS/ASD/ASA/ZSD/ZSA (no K), so we draw those
            // from the O2I grid. The K-factor on indoor-LOS links comes from the OUTDOOR LOS path
            // that penetrates the building -- draw cv[K_IDX] from the LOS grid when is_los, and
            // leave it 0 otherwise. The Cholesky pass below uses O2I_MATRIX_SIZE = 7 and doesn't
            // touch K_IDX, so the raw LOS draw flows through unchanged.
            ucv[SF_IDX]  = lsp_at_loc_o2i(s7+0u, ux, uy, nx, ny);
            ucv[K_IDX]   = select(0.0, lsp_at_loc_los(s8+1u, ux, uy, nx, ny), is_los);
            ucv[DS_IDX]  = lsp_at_loc_o2i(s7+1u, ux, uy, nx, ny);
            ucv[ASD_IDX] = lsp_at_loc_o2i(s7+2u, ux, uy, nx, ny);
            ucv[ASA_IDX] = lsp_at_loc_o2i(s7+3u, ux, uy, nx, ny);
            ucv[ZSD_IDX] = lsp_at_loc_o2i(s7+4u, ux, uy, nx, ny);
            ucv[ZSA_IDX] = lsp_at_loc_o2i(s7+5u, ux, uy, nx, ny);
            ucv[D_T_IDX] = lsp_at_loc_o2i(s7+6u, ux, uy, nx, ny);   // delta_tau CRN (O2I col 6)
        } else if is_los {
            ucv[SF_IDX]  = lsp_at_loc_los(s8+0u, ux, uy, nx, ny);
            ucv[K_IDX]   = lsp_at_loc_los(s8+1u, ux, uy, nx, ny);
            ucv[DS_IDX]  = lsp_at_loc_los(s8+2u, ux, uy, nx, ny);
            ucv[ASD_IDX] = lsp_at_loc_los(s8+3u, ux, uy, nx, ny);
            ucv[ASA_IDX] = lsp_at_loc_los(s8+4u, ux, uy, nx, ny);
            ucv[ZSD_IDX] = lsp_at_loc_los(s8+5u, ux, uy, nx, ny);
            ucv[ZSA_IDX] = lsp_at_loc_los(s8+6u, ux, uy, nx, ny);
            // delta_tau CRN (LOS col 7) -- contiguous stride 8 grid
            ucv[D_T_IDX] = lsp_at_loc_los(s8+7u, ux, uy, nx, ny);
        } else {
            // NLOS grid: nSite * 7 cols (stride-7 contiguous) -- cols 0-5 are SF/DS/ASD/ASA/ZSD/ZSA
            ucv[SF_IDX]  = lsp_at_loc_nlos(s7+0u, ux, uy, nx, ny);
            ucv[K_IDX]   = 0.0;
            ucv[DS_IDX]  = lsp_at_loc_nlos(s7+1u, ux, uy, nx, ny);
            ucv[ASD_IDX] = lsp_at_loc_nlos(s7+2u, ux, uy, nx, ny);
            ucv[ASA_IDX] = lsp_at_loc_nlos(s7+3u, ux, uy, nx, ny);
            ucv[ZSD_IDX] = lsp_at_loc_nlos(s7+4u, ux, uy, nx, ny);
            ucv[ZSA_IDX] = lsp_at_loc_nlos(s7+5u, ux, uy, nx, ny);
            ucv[D_T_IDX] = lsp_at_loc_nlos(s7+6u, ux, uy, nx, ny);   // delta_tau CRN (NLOS col 6)
        }

        // Cholesky multiply: corr_px = sqrtCorrMat * uncorr  (lower-triangular)
        var cv: array<f32, 7>;
        if is_indoor {
            for (var i = 0u; i < O2I_MATRIX_SIZE; i++) {
                for (var j = 0u; j <= i; j++) {
                    let si = select(i, i+1u, i >= K_IDX);
                    let sj = select(j, j+1u, j >= K_IDX);
                    cv[si] += cl.sqrtCorrMatO2i[i*O2I_MATRIX_SIZE + j] * ucv[sj];
                }
            }
            // K-factor isn't part of the O2I correlation matrix (only
            // SF/DS/ASD/ASA/ZSD/ZSA), so the loop above skips K_IDX and
            // leaves cv[K_IDX] = 0 even when ucv[K_IDX] holds the LOS
            // draw we filled in for is_los. Pass it through so the
            // K-factor lookup downstream sees a randomised value
            // instead of the constant pow(10, mu_K/10) every link gets.
            cv[K_IDX] = ucv[K_IDX];
        } else if is_los {
            for (var i = 0u; i < LOS_MATRIX_SIZE; i++) {
                for (var j = 0u; j <= i; j++) {
                    cv[i] += cl.sqrtCorrMatLos[i*LOS_MATRIX_SIZE + j] * ucv[j];
                }
            }
        } else {
            for (var i = 0u; i < NLOS_MATRIX_SIZE; i++) {
                for (var j = 0u; j <= i; j++) {
                    let si = select(i, i+1u, i >= K_IDX);
                    let sj = select(j, j+1u, j >= K_IDX);
                    cv[si] += cl.sqrtCorrMatNlos[i*NLOS_MATRIX_SIZE + j] * ucv[sj];
                }
            }
            cv[K_IDX] = 0.0;
        }

        // Heights needed for SF std and ZSD calculations
        let h_ut = ut.loc.z;
        let h_bs = cell.loc.z;

        // Shadow fading
        link_params[link_idx].SF = cv[SF_IDX] *
            cal_sf_std(sc.scenario, is_los, is_indoor, fc, d2d, h_bs, h_ut, link_uni.updateOptionalPl);

        if uni.updateAllLSPs != 0u {
            // K-factor (Rician), linear, for the links with a LOS ray: LOS
            // and not O2I (TR 38.901 Table 7.5-6 has no K-factor for O2I).
            // K = 0 removes the LOS term of the matrix and ray kernels.
            if is_los && !is_indoor {
                let K_lin = pow(10.0,
                    (cl.mu_K[lsp_idx] + cv[K_IDX] * cl.sigma_K[lsp_idx]) / 10.0);
                link_params[link_idx].K = K_lin;
            } else {
                link_params[link_idx].K = 0.0;
            }

            // DS (convert s -> ns via +9)
            link_params[link_idx].DS = pow(10.0,
                cv[DS_IDX] * cl.sigma_lgDS[lsp_idx] + cl.mu_lgDS[lsp_idx] + 9.0);

            // ASD / ASA
            link_params[link_idx].ASD = min(
                pow(10.0, cv[ASD_IDX]*cl.sigma_lgASD[lsp_idx] + cl.mu_lgASD[lsp_idx]), 104.0);
            link_params[link_idx].ASA = min(
                pow(10.0, cv[ASA_IDX]*cl.sigma_lgASA[lsp_idx] + cl.mu_lgASA[lsp_idx]), 104.0);

            // ZSD -- scenario-specific mu/sigma
            let h_ut = ut.loc.z;
            let h_bs = cell.loc.z;
            var mu_zsd: f32;  var sigma_zsd: f32;  var mu_off: f32;
            switch sc.scenario {
                case SCENARIO_UMA: {
                    if is_los {  // an O2I link takes the LOS state of its outdoor part (Table 7.5-7 note 5)
                        mu_zsd    = max(-0.5, -2.1*(d2d/1000.0) - 0.01*(h_ut-1.5) + 0.75);
                        sigma_zsd = 0.4;  mu_off = 0.0;
                    } else {
                        mu_zsd    = max(-0.5, -2.1*(d2d/1000.0) - 0.01*(h_ut-1.5) + 0.9);
                        sigma_zsd = 0.49;
                        // TR 38.901 Table 7.5-7 UMa NLOS mu_offset,ZOD =
                        //   e_fc - 10^(a_fc*log10(max(25,d2d)) + c_fc - 0.07*(h_ut-1.5)),
                        // e_fc = 7.66*log10(fc) - 5.96. Matches the Aerial CUDA source;
                        // the -0.07*(h_ut-1.5) height term is 0 for h_ut=1.5 (where it
                        // also equals ns-3's ThreeGppChannelModel, which omits it).
                        mu_off    = (7.66*cl.lgfc - 5.96)
                                    - pow(10.0, (0.208*cl.lgfc - 0.782) * log10(max(25.0, d2d))
                                                - 0.13*cl.lgfc + 2.03 - 0.07*(h_ut - 1.5));
                    }
                }
                case SCENARIO_UMI: {
                    if is_los {  // an O2I link takes the LOS state of its outdoor part (Table 7.5-8 note 5)
                        mu_zsd    = max(-0.21, -14.8*(d2d/1000.0) + 0.01*abs(h_ut-h_bs) + 0.83);
                        sigma_zsd = 0.35;  mu_off = 0.0;
                    } else {
                        mu_zsd    = max(-0.5, -3.1*(d2d/1000.0) + 0.01*max(h_ut-h_bs,0.0) + 0.2);
                        sigma_zsd = 0.35;
                        mu_off    = -pow(10.0, -1.5*log10(max(10.0,d2d)) + 3.3);
                    }
                }
                case SCENARIO_RMA: {
                    if is_los && !is_indoor {  // O2I links take the NLOS/O2I ZSD column (ns-3 GetThreeGppTable)
                        mu_zsd    = max(-1.0, -0.17*(d2d/1000.0) - 0.01*(h_ut-1.5) + 0.22);
                        sigma_zsd = 0.34;  mu_off = 0.0;
                    } else {
                        mu_zsd    = max(-1.0, -0.19*(d2d/1000.0) - 0.01*(h_ut-1.5) + 0.28);
                        sigma_zsd = 0.30;
                        // Table 7.5-9 gives the offset through arctangents, in radians
                        mu_off    = degrees(atan((35.0-3.5)/d2d) - atan((35.0-1.5)/d2d));
                    }
                }
                case SCENARIO_INH_MIXED, SCENARIO_INH_OPEN: {
                    // TR 38.901 Table 7.5-10 (InH-Office). Frequency term
                    // needs log10(1 + fc_GHz); cl.lgfc carries log10(fc_GHz).
                    let lg1fc = log(1.0 + pow(10.0, cl.lgfc)) / log(10.0);
                    if is_los {
                        mu_zsd    = -1.43 * lg1fc + 2.228;
                        sigma_zsd = 0.13 * lg1fc + 0.30;
                        mu_off    = 0.0;
                    } else {
                        mu_zsd    = 1.08;
                        sigma_zsd = 0.36;
                        mu_off    = 0.0;
                    }
                }
                default: { mu_zsd = 0.0; sigma_zsd = 0.5; mu_off = 0.0; }
            }
            link_params[link_idx].mu_lgZSD     = mu_zsd;
            link_params[link_idx].sigma_lgZSD  = sigma_zsd;
            link_params[link_idx].mu_offset_ZOD = mu_off;
            link_params[link_idx].ZSD = min(pow(10.0, cv[ZSD_IDX]*sigma_zsd + mu_zsd), 52.0);

            // ZSA
            link_params[link_idx].ZSA = min(
                pow(10.0, cv[ZSA_IDX]*cl.sigma_lgZSA[lsp_idx] + cl.mu_lgZSA[lsp_idx]), 52.0);

            // Excess delay delta_tau per 3GPP TR 38.901 Table 7.6.9-1
            // LOS: delta_tau = 0 (Eq. 7.6-44). NLOS: lognormal from table values.
            // mu/sigma arrays are indexed by scenario: [UMi=0, UMa=1, RMa=2].
    // delta_tau access: mu_lgDT / sigma_lgDT are in SsCmnParams (scenario-level), not in cluster params
            if uni.updateAllLSPs != 0u && sys_config[0].enable_propagation_delay != 0u {
                if !is_los {
                    // NLOS: lg(Delta Tau) = mu_lgDT[i] + sigma_lgDT[i] * r_DT
                    // Per CUDA reference: r_DT = curand_normal(&localState) i.e. N(0,1)
                    let mu = cl.mu_lgDT[lsp_idx];
                    let sigma = cl.sigma_lgDT[lsp_idx];
                    let r_DT = rand_normal(&rng);  // i.i.d. standard normal
                    let lg_delta_tau = mu + sigma * r_DT;
                    link_params[link_idx].delta_tau = pow(10.0, lg_delta_tau);
                } else {
                    // LOS: delta_tau = 0 (no excess delay per 3GPP Eq. 7.6-44)
                    link_params[link_idx].delta_tau = 0.0;
                }
            }
            // When disabled (sys_config[0].enable_propagation_delay == 0), delta_tau stays 0.
        }
    }

    // Write RNG state back
    //rng_states_lp[global_tid] = rng;
    rng_states_lp[link_idx] = rng;
}


// =============================================================================
// sls_small_scale.wgsl
// Port of NVIDIA sls_chan_small_scale_GPU-10.cu  (Apache-2.0)
// Kernels: cal_cluster_ray_kernel * generate_cir_kernel * generate_cfr_kernel_mode1
// Constants: MAX_CLUSTERS=20  MAX_RAYS=20  NMAXTAPS=24  MAX_UE_ANT_ELEMENTS=8
// =============================================================================

// ---------------------------------------------------------------------------
// Compile-time constants
// ---------------------------------------------------------------------------
const MAX_CLUSTERS          : u32 = 20u;
const MAX_RAYS              : u32 = 20u;
const MAX_CR                : u32 = 400u;   // MAX_CLUSTERS * MAX_RAYS
const MAX_CR4               : u32 = 1600u;  // MAX_CLUSTERS * MAX_RAYS * 4
const NMAXTAPS              : u32 = 24u;
const MAX_UE_ANT            : u32 = 8u;
const ANT_THETA_SIZE        : u32 = 181u;
const ANT_PHI_SIZE          : u32 = 360u;
const N_SUB_CLUSTER         : u32 = 3u;
const GMAX                  : f32 = 8.0;
const TWO_PI                : f32 = 6.28318530717958647692;
const DEG2RAD               : f32 = 0.01745329251994329577;
const RAD2DEG               : f32 = 57.29577951308232087;

// ---------------------------------------------------------------------------
// Structs (must match host C++ layout)
// ---------------------------------------------------------------------------

struct SmallScaleSimConfig {
    sc_spacing_hz              : f32,
    fft_size                   : u32,
    n_prb                      : u32,
    n_prbg                     : u32,
    n_snapshot_per_slot        : u32,
    enable_propagation_delay   : u32,
    disable_small_scale_fading : u32,
    disable_pl_shadowing       : u32,
    optional_cfr_dim           : u32,
    lambda0                    : f32,
    _pad0                      : f32,
    _pad1                      : f32,
}

struct SmallScaleSysConfig {
    enable_propagation_delay : u32,
    disable_small_scale_fading : u32,
    disable_pl_shadowing : u32,
    _pad0 : u32,
}

// Antenna panel config - pattern tables are in separate bindings (arrays too large for inline struct)
struct AntPanelConfig {
    nAnt          : u32,
    antModel      : u32,
    antSize       : array<u32, 5>,   // antSize[0..4]: [nPanels, unused, M, N, P]
    antSpacing    : array<f32, 4>,   // antSpacing[0..3]: [unused, unused, d_h, d_v]
    antPolarAngles: array<f32, 2>,   // antPolarAngles per polarization (max 2)
    // offsets into the flat antTheta / antPhi texture arrays
    thetaOffset   : u32,
    phiOffset     : u32,
    bearing_deg   : f32,             // panel bearing (alpha); azimuth rotation
    gMax          : f32,             // element boresight gain G_E,max (dBi)
    aMaxCombined  : f32,             // combined-attenuation clamp A_max (dB)
    downtilt_deg  : f32,             // panel downtilt (beta); TR 38.901 7.1-4 rotation
    pad1          : f32,
}

// SspCellParam: tail-padded to 32 B to match the C++ host struct's 16-byte
// alignment. The natural WGSL std430 size would be 20 B, but the host's
// `alignas(16)` rounds it up to 32 B; without the matching padding here,
// the reader sees every (32/20)-th cell shifted into the prior cell's
// orientation field, producing a garbage `antPanelIdx` whose `nAnt` lookup
// returns zero and silently skips the BS antenna loop for those links.
struct SspCellParam {
    antPanelIdx         : u32,
    antPanelOrientation : array<f32, 3>,  // [theta_tilt, phi_tilt, zeta_offset]
    _pad0               : u32,
    _pad1               : u32,
    _pad2               : u32,
    _pad3               : u32,
}

// Same story: WGSL std430 layout is 36 B (4+4+12+12+4), but the host pads
// to 48 B via `alignas(16)`. Match it explicitly here.
struct SspUtParam {
    antPanelIdx         : u32,
    outdoor_ind         : u32,            // 1 = outdoor, 0 = indoor (O2I)
    antPanelOrientation : array<f32, 3>,
    velocity            : array<f32, 3>,
    _pad0               : u32,
    scX                 : f32,            // terminal x (m), for the small-scale fields
    scY                 : f32,            // terminal y (m)
    _pad3               : u32,
}

// Common link parameters (scenario-level, 3 entries: NLOS=0, LOS=1, O2I=2)
struct SsCmnParams {
    mu_lgDS        : array<f32, 3>,
    sigma_lgDS     : array<f32, 3>,
    mu_lgASD       : array<f32, 3>,
    sigma_lgASD    : array<f32, 3>,
    mu_lgASA       : array<f32, 3>,
    sigma_lgASA    : array<f32, 3>,
    mu_lgZSA       : array<f32, 3>,
    sigma_lgZSA    : array<f32, 3>,
    mu_K           : array<f32, 3>,
    sigma_K        : array<f32, 3>,
    r_tao          : array<f32, 3>,
    mu_XPR         : array<f32, 3>,
    sigma_XPR      : array<f32, 3>,
    nCluster       : array<u32, 3>,
    nRayPerCluster : array<u32, 3>,
    C_DS           : array<f32, 3>,
    C_ASD          : array<f32, 3>,
    C_ASA          : array<f32, 3>,
    C_ZSA          : array<f32, 3>,
    xi             : array<f32, 3>,
    C_phi_LOS      : f32,
    C_phi_NLOS     : f32,
    C_phi_O2I      : f32,
    C_theta_LOS    : f32,
    C_theta_NLOS   : f32,
    C_theta_O2I    : f32,
    lgfc           : f32,
    lambda_0       : f32,
    mu_lgDT        : array<f32, 3>,  // delta_tau means: NLOS=0, LOS=1, O2I=2
    sigma_lgDT     : array<f32, 3>,  // delta_tau sigmas
    // 3GPP Table 7.5-5 subcluster ray indices (flat, padded to 10 each)
    raysInSubCluster0    : array<u32, 10>,
    raysInSubCluster1    : array<u32, 10>,
    raysInSubCluster2    : array<u32, 10>,
    raysInSubClusterSizes: array<u32, 3>,
    nSubCluster          : u32,
    nUeAnt               : u32,
    nBsAnt               : u32,
    RayOffsetAngles      : array<f32, 20>,
}

// Cluster parameters - one per link
struct ClusterParams {
    nCluster       : u32,
    nRayPerCluster : u32,
    delays         : array<f32, 20>,
    powers         : array<f32, 20>,
    strongest2     : array<u32, 2>,
    phi_n_AoA      : array<f32, 20>,
    phi_n_AoD      : array<f32, 20>,
    theta_n_ZOA    : array<f32, 20>,
    theta_n_ZOD    : array<f32, 20>,
}

// Active link descriptor (replaces pointer-based activeLink<Tcomplex>)
struct ActiveLink {
    cid         : u32,
    uid         : u32,
    linkIdx     : u32,
    lspReadIdx  : u32,
    // Flat buffer offsets (elements, not bytes) into the respective storage arrays
    cirCoeOffset      : u32,   // into buf_cirCoe
    cirNormDelayOffset: u32,   // into buf_cirNormDelay (NMAXTAPS u32 per link)
    cirNtapsOffset    : u32,   // into buf_cirNtaps (1 u32 per link)
    freqChanPrbgOffset: u32,   // into buf_freqChanPrbg
}

// Dispatch-time push constants (WGSL uniform alternative)
struct DispatchUniforms {
    nSite        : u32,
    nUT          : u32,
    nActiveLinks : u32,
    refTime      : f32,
    cfr_norm     : f32,
    // u32 offsets to the cirNormDelay / cirNtaps regions of the
    // packed CIR output buffer. The CIR kernel uses them to compute
    // absolute write positions; CFR sees the regions as bound
    // sub-ranges and never reads these fields.
    cirNormDelayRegionBase : u32,
    cirNtapsRegionBase     : u32,
    // 1 = cal_cluster_ray_kernel takes each slot's terminal from cray_slots.
    sparseSlots  : u32,
}

// -- group 1: cal_cluster_ray_kernel --------------------------------------
@group(1) @binding(0) var<storage, read_write> cray_buf_link    : array<LinkParams>;
@group(1) @binding(1) var<storage, read>       cray_buf_ut      : array<SspUtParam>;
@group(1) @binding(2) var<storage, read>       cray_buf_cmn     : SsCmnParams;
@group(1) @binding(3) var<storage, read_write> cray_buf_cluster : array<ClusterParams>;
@group(1) @binding(4) var<storage, read_write> cray_buf_rng     : array<RngState>;
// DispatchUniforms plus the small-scale fields of TR 38.901 Sec. 7.6.3.1,
// read by cal_cluster_ray_kernel only.
struct ClusterDispatchUniforms {
    nSite        : u32,
    nUT          : u32,
    nActiveLinks : u32,
    refTime      : f32,
    cfr_norm     : f32,
    cirNormDelayRegionBase : u32,
    cirNtapsRegionBase     : u32,
    sparseSlots  : u32,
    scActive     : u32,           // 1 = cluster/ray draws from spatial fields
    scSeed       : u32,           // run seed of the fields
    scCorrLos    : f32,           // correlation distance (m), LOS
    scCorrNlos   : f32,           // NLOS
    scCorrO2i    : f32,           // O2I
    _p3 : u32, _p4 : u32, _p5 : u32,
}
@group(1) @binding(5) var<uniform>             cray_disp        : ClusterDispatchUniforms;
// Combined cluster-ray output buffer. Packs 6 logically-separate
// f32 arrays (xpr, randomPhases, phi_nm_AoA/AoD, theta_nm_ZOA/ZOD)
// into a single binding so the cal_cluster_ray_kernel fits Dawn-D3D12's
// hard limit of 10 storage buffers per shader stage (was 11). Per-link
// stride and per-array sub-offsets are defined as constants below.
@group(1) @binding(6) var<storage, read_write> cray_packed_out:       array<f32>;
// PACKED_OFF_* are f32 offsets within each link's 3600-entry slab.
// MAX_CR  = MAX_CLUSTERS * MAX_RAYS = 20 * 20 = 400 (xpr / angles)
// MAX_CR4 = 4 * MAX_CR             = 1600         (randomPhases)
// Sum = 400 + 1600 + 4 * 400 = 3600 f32 / link.
const PACKED_LINK_STRIDE : u32 = 3600u;
const PACKED_OFF_XPR     : u32 = 0u;
const PACKED_OFF_RNDP    : u32 = 400u;
const PACKED_OFF_AOA     : u32 = 2000u;
const PACKED_OFF_AOD     : u32 = 2400u;
const PACKED_OFF_ZOA     : u32 = 2800u;
const PACKED_OFF_ZOD     : u32 = 3200u;
// Spatial-consistency (TR 38.901 7.6.3.2 procedure A) support:
// cray_skip[link] = 1 preserves that link's cluster/ray realization in
// place (no redraw, no RNG advance); the host drifts its cluster-level
// values and then shifts the preserved per-ray angles by per-cluster
// deltas via drift_packed_angles_kernel below. cray_skip[link] = 2 preserves
// the realization of a link whose endpoints did not move, without a drift.
@group(1) @binding(7) var<storage, read> cray_skip : array<u32>;

struct DriftEntry {
    linkIdx : u32,
    _p0 : u32,
    _p1 : u32,
    _p2 : u32,
    dAOA : array<f32, 20>,
    dAOD : array<f32, 20>,
    dZOA : array<f32, 20>,
    dZOD : array<f32, 20>,
}

@group(1) @binding(8) var<storage, read> cray_drift : array<DriftEntry>;

// GPU-resident procedure-A state (one per link, persists across refreshes):
// un-normalised consistency delays (ns, absolute: includes the propagation
// delay), the per-cluster shadowing Z_n (dB) the powers were drawn with, the
// shared +-1 NLOS angle-update sign, and the time of the last update. Written
// by cal_cluster_ray_kernel at generation and by drift_cluster_kernel.
struct DriftState {
    tauCons : array<f32, 20>,
    zeta    : array<f32, 20>,
    xn      : array<f32, 20>,
    genTime : f32,
    valid   : u32,
    DS      : f32, // delay spread (ns) the realization was drawn with (fixed for the link's life, as on the CPU)
    rTau    : f32, // delay scaling factor of the scenario table
    d3d     : f32, // 3D distance the LOS ray phase was drawn at (m); the Doppler term carries the motion since
    cTau    : f32, // LOS delay scaling (7.5-3) the delays carry; 1 without a LOS ray
    // Per-ray Doppler state (MEZ_RAY_DOPPLER=1, TR 38.901 7.6.6): entries 0..399 are
    // the cluster-rays, 400 the LOS ray; the phase of a ray at time t is
    // rayPhase + rayRate * (t - rayTime), with rayTime the last refresh.
    rayPhase : array<f32, 401>, // rad, at the last refresh
    rayRate  : array<f32, 401>, // rad/s, from the ray angles of the last refresh
    rayTime  : f32,             // s
}
@group(1) @binding(9)  var<storage, read_write> cray_state : array<DriftState>;
struct DriftUniforms {
    nowSec : f32,
    nUT    : u32,
    nLinks : u32,
    sparse : u32, // 1 = take each slot's terminal and transmitter velocity from cray_slots
    dcor   : vec4f, // per-cluster shadowing decorrelation distance (m): [LOS, NLOS, O2I, -]
}
@group(1) @binding(10) var<uniform>             cray_drift_uni : DriftUniforms;
// Per-cluster angle deltas of the last drift (deg), 80 f32 per link:
// [dAOA 0..19 | dAOD 20..39 | dZOA 40..59 | dZOD 60..79], consumed on-device
// by drift_packed_angles_all_kernel.
@group(1) @binding(11) var<storage, read_write> cray_delta : array<f32>;
// The link table (SlotDesc), see slot_desc.
@group(1) @binding(12) var<storage, read> cray_slots : array<SlotDesc>;
const RAYDOP_LOS : u32 = 400u; // index of the LOS ray in DriftState.rayPhase / rayRate

// Doppler rate of a ray, 2 pi (r_rx . v_rx + r_tx . v_tx) / lambda0 (7.6-45), with
// the velocities in the horizontal plane; angles in degrees.
fn ray_dop_rate(tZOA: f32, pAOA: f32, tZOD: f32, pAOD: f32, vRx: vec2f, vTx: vec2f, lambda0: f32) -> f32 {
    let a = tZOA * DEG2RAD; let b = pAOA * DEG2RAD;
    let c = tZOD * DEG2RAD; let d = pAOD * DEG2RAD;
    let rRx = vec2f(sin(a) * cos(b), sin(a) * sin(b));
    let rTx = vec2f(sin(c) * cos(d), sin(c) * sin(d));
    return TWO_PI * (dot(rRx, vRx) + dot(rTx, vTx)) / lambda0;
}

// -- group 2: generate_cir_kernel -----------------------------------------
// Small uniform-layout struct holding ONLY the SsCmnParams fields the
// CIR kernel actually reads. Moving cir_buf_cmn from a full storage
// SsCmnParams binding (binding 2) to this tiny uniform frees one
// storage slot toward Dawn's 10-per-stage limit. All array fields
// are sized as vec4<T> chunks because uniform-buffer arrays need
// 16-byte element strides; CirCmn fields use the .x/.y/.z lanes
// for the 3-element NLOS/LOS/O2I sets and the first 10 of the 12
// available lanes for the 10-element raysInSubCluster arrays.
struct CirCmn {
    lambda_0:                 f32,
    nSubCluster:              u32,
    _pad0:                    u32,
    _pad1:                    u32,
    C_DS:                     vec4<f32>,                // .xyz used (NLOS/LOS/O2I)
    raysInSubClusterSizes:    vec4<u32>,                // .xyz used (sub0/sub1/sub2 sizes)
    raysInSubCluster0:        array<vec4<u32>, 3>,      // 10 used of 12 slots
    raysInSubCluster1:        array<vec4<u32>, 3>,
    raysInSubCluster2:        array<vec4<u32>, 3>,
}

@group(2) @binding(0)  var<uniform>             cir_uni_sim          : SmallScaleSimConfig;
@group(2) @binding(1)  var<uniform>             cir_uni_sys          : SmallScaleSysConfig;
@group(2) @binding(2)  var<uniform>             cir_buf_cmn          : CirCmn;
@group(2) @binding(3)  var<storage, read>       cir_buf_cell         : array<SspCellParam>;
@group(2) @binding(4)  var<storage, read>       cir_buf_ut           : array<SspUtParam>;
@group(2) @binding(5)  var<storage, read>       cir_buf_link         : array<LinkParams>;
@group(2) @binding(6)  var<storage, read_write> cir_buf_cluster      : array<ClusterParams>;
@group(2) @binding(7)  var<storage, read>       cir_buf_antCfg       : array<AntPanelConfig>;
@group(2) @binding(8)  var<storage, read>       cir_buf_antTheta     : array<f32>;
@group(2) @binding(9)  var<storage, read>       cir_buf_antPhi       : array<f32>;
@group(2) @binding(10) var<storage, read>       cir_buf_activeLink   : array<ActiveLink>;
// Packed output buffer: per-link [cirCoe (nSnap * nUeAnt * nBsAnt * 24
// vec2f = 2 u32 each) | cirNormDelay (24 u32) | cirNtaps (1 u32)],
// flat array<u32>. cirCoe writes go through bitcast<u32>(f32) so the
// layout matches what readCirCoe/readCirNormDelay/readCirNtaps slice
// back on the host side.
@group(2) @binding(11) var<storage, read_write> cir_buf_packed_out   : array<u32>;
@group(2) @binding(14) var<uniform>             cir_disp             : DispatchUniforms;
// Read-only view of the cluster-ray packed output buffer. Same layout
// as cray_packed_out (see PACKED_LINK_STRIDE + PACKED_OFF_* constants).
@group(2) @binding(15) var<storage, read>      cir_packed_in        : array<f32>;
// cir_dbg removed to fit Dawn's 10 SSBO/stage limit -- was a
// diagnostic-only read_write storage buffer.

// -- group 3: generate_cfr_kernel_mode1 -----------------------------------
@group(3) @binding(0) var<uniform>             cfr_uni_sim          : SmallScaleSimConfig;
@group(3) @binding(1) var<storage, read>       cfr_buf_cell         : array<SspCellParam>;
@group(3) @binding(2) var<storage, read>       cfr_buf_ut           : array<SspUtParam>;
@group(3) @binding(3) var<storage, read>       cfr_buf_antCfg       : array<AntPanelConfig>;
@group(3) @binding(4) var<storage, read>       cfr_buf_activeLink   : array<ActiveLink>;
@group(3) @binding(5) var<storage, read>       cfr_buf_cirCoe       : array<vec2f>;
@group(3) @binding(6) var<storage, read>       cfr_buf_cirNormDelay : array<u32>;
@group(3) @binding(7) var<storage, read>       cfr_buf_cirNtaps     : array<u32>;
@group(3) @binding(8) var<storage, read_write> cfr_buf_freqChanPrbg : array<vec2f>;
@group(3) @binding(9) var<uniform>             cfr_disp             : DispatchUniforms;

// ---------------------------------------------------------------------------
// RNG helpers  (xoshiro128+)
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Spatially consistent small-scale draws (TR 38.901 Sec. 7.6.3.1).
//
// With inter-UE spatial consistency the cluster and ray variables of a link
// are drawn from per-site fields sampled at the terminal position, so nearby
// terminals of a site see correlated realizations. Each draw of the cluster
// kernel samples its own field, keyed by the site, the condition and the draw
// index. A field is the CPU construction (SpatialGaussianField): five Gaussian
// kernels over 6x6 windows of hashed N(0,1) cells, weighted to fit the
// exponential correlation exp(-d / corrDist), so every sample is N(0,1). The
// window weights depend only on the position and the correlation distance,
// so they are computed once per link and reused by every draw.
// ---------------------------------------------------------------------------
const SC_SCALES = 5u;
const SC_CELLS  = 6u;
const SC_WIDTH  = array<f32, 5>(0.0153703, 0.0765684, 0.2429810, 0.6088690, 1.2953600);
const SC_WEIGHT = array<f32, 5>(0.0362651, 0.1118550, 0.2667510, 0.3906800, 0.1944489);

var<private> sc_active : u32;
var<private> sc_key    : u32;
var<private> sc_ctr    : u32;
var<private> sc_ix     : array<i32, 5>;
var<private> sc_iy     : array<i32, 5>;
var<private> sc_gain   : array<f32, 5>;
var<private> sc_wx     : array<f32, 30>;
var<private> sc_wy     : array<f32, 30>;

fn sc_hash(v: u32) -> u32 {
    var x = v;
    x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// N(0,1) cell from the standardized sum of four 16-bit chunks (Irwin-Hall).
fn sc_cell(prefix: u32, ix: i32, iy: i32) -> f32 {
    let h1 = sc_hash(prefix ^ sc_hash(bitcast<u32>(ix) ^ sc_hash(bitcast<u32>(iy) + 0x9e3779b9u)));
    let h2 = sc_hash(h1 ^ 0x85ebca6bu);
    let sum = f32(h1 & 0xffffu) + f32(h1 >> 16u) + f32(h2 & 0xffffu) + f32(h2 >> 16u);
    return (sum - 131070.0) * (1.0 / 37837.2267);
}

fn sc_setup(x: f32, y: f32, corrDist: f32, key: u32) {
    sc_active = 1u;
    sc_key = key;
    sc_ctr = 0u;
    for (var s = 0u; s < SC_SCALES; s++) {
        let width = SC_WIDTH[s] * corrDist;
        sc_ix[s] = i32(floor(x / width)) - 2;
        sc_iy[s] = i32(floor(y / width)) - 2;
        let inv = 1.0 / (2.0 * width * width);
        var sx = 0.0;
        var sy = 0.0;
        for (var k = 0u; k < SC_CELLS; k++) {
            let dx = f32(sc_ix[s] + i32(k)) * width - x;
            let dy = f32(sc_iy[s] + i32(k)) * width - y;
            let wx = exp(-dx * dx * inv);
            let wy = exp(-dy * dy * inv);
            sc_wx[s * SC_CELLS + k] = wx;
            sc_wy[s * SC_CELLS + k] = wy;
            sx += wx * wx;
            sy += wy * wy;
        }
        sc_gain[s] = sqrt(SC_WEIGHT[s] / (sx * sy));
    }
}

fn sc_normal() -> f32 {
    let draw = sc_hash(sc_key ^ sc_hash(sc_ctr + 0x632be5abu));
    sc_ctr += 1u;
    var acc = 0.0;
    for (var s = 0u; s < SC_SCALES; s++) {
        let prefix = sc_hash(draw ^ (0xa24baed4u * (s + 1u)));
        var scaleAcc = 0.0;
        for (var j = 0u; j < SC_CELLS; j++) {
            var rowAcc = 0.0;
            for (var i = 0u; i < SC_CELLS; i++) {
                rowAcc += sc_wx[s * SC_CELLS + i] *
                          sc_cell(prefix, sc_ix[s] + i32(i), sc_iy[s] + i32(j));
            }
            scaleAcc += sc_wy[s * SC_CELLS + j] * rowAcc;
        }
        acc += sc_gain[s] * scaleAcc;
    }
    return acc;
}

// Standard normal CDF (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7): the
// probability integral transform of a field sample is a correlated uniform.
fn sc_phi(z: f32) -> f32 {
    let x = abs(z) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let erf = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                      - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
    return 0.5 * (1.0 + select(-erf, erf, z >= 0.0));
}

fn rng_uniform(s: ptr<function, RngState>) -> f32 {
    if sc_active == 1u {
        return clamp(sc_phi(sc_normal()), 1e-7, 1.0 - 1e-7);
    }
    // [0, 1)
    return f32(rng_next(s) >> 8u) * (1.0 / 16777216.0);
}

// Box-Muller normal sample (returns one normal, discards second)
fn rng_normal(s: ptr<function, RngState>) -> f32 {
    if sc_active == 1u {
        return sc_normal();
    }
    let u1 = max(rng_uniform(s), 1e-10);
    let u2 = rng_uniform(s);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

// ---------------------------------------------------------------------------
// Angle wrapping
// ---------------------------------------------------------------------------
fn wrap_azimuth(phi: f32) -> f32 {
    var w = (phi + 180.0) % 360.0;
    if w < 0.0 { w += 360.0; }
    return w - 180.0;
}

fn wrap_zenith(theta: f32) -> f32 {
    var w = theta % 360.0;
    if w < 0.0 { w += 360.0; }
    if w > 180.0 { w = 360.0 - w; }
    return w;
}

// Ray-level wrap, matching ThreeGppChannelModel::WrapAngles on the CPU: a
// zenith outside [0, 180] is mirrored through the pole AND the azimuth is
// rotated by 180, which is the same direction (a ray just past the nadir
// stays near the nadir, on the opposite azimuth). Cluster means keep the
// TR 38.901 step-7 wrap (wrap_zenith alone), as the CPU does.
fn wrap_ray(phi: f32, theta: f32) -> vec2f {
    var t = theta % 360.0;
    if t < 0.0 { t += 360.0; }
    var p = phi;
    if t > 180.0 { t = 360.0 - t; p += 180.0; }
    return vec2f(wrap_azimuth(p), t);
}

// ---------------------------------------------------------------------------
// Complex arithmetic helpers
// ---------------------------------------------------------------------------
fn cmul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}

fn cadd(a: vec2f, b: vec2f) -> vec2f {
    return a + b;
}

fn cexp_j(phase: f32) -> vec2f {
    return vec2f(cos(phase), sin(phase));
}

// exp(j 2 pi c) for a phase given in cycles. GPU sin/cos are specified on
// [-pi, pi] only; a phase of thousands of cycles (a LOS distance over the
// wavelength) is reduced to [-1/2, 1/2) cycle first.
fn cexp_cyc(c: f32) -> vec2f {
    return cexp_j(TWO_PI * (c - round(c)));
}

// ---------------------------------------------------------------------------
// Antenna field pattern
// ---------------------------------------------------------------------------
fn calc_field_components(cfg: AntPanelConfig, theta: f32, phi: f32, zeta: f32) -> vec2f {
    // theta_idx in [0,180], phi_idx in [0,359]. The azimuth is rotated by
    // the panel bearing first so the directional pattern is evaluated in
    // the panel local frame (downtilt assumed 0; full TR 38.901 7.1 rotation
    // is a follow-up). NOTE: the GPU pipeline azimuth convention is mirrored
    // vs ns-3? NO - the earlier plus-sign 'validation' measured a DEAD GPU
    // module (BOM-broken WGSL, CPU fallback). Minus is the live-GPU state.
    var ti = i32(round(theta));
    var pi_ = i32(round(phi - cfg.bearing_deg));
    if ti < 0 || ti >= 360 {
        ti = ti % 360;
        if ti < 0 { ti += 360; }
    }
    if ti > 180 { ti = 360 - ti; }
    if pi_ < 0 || pi_ > 359 {
        pi_ = pi_ % 360;
        if pi_ < 0 { pi_ += 360; }
    }
    // TR 38.901 Table 7.3-1: A(theta,phi) = -min(-(A_v + A_h), A_max) with
    // A_max = 30 dB -- the COMBINED attenuation is clamped, otherwise far
    // off-axis links get up to -60 dB and interference is underestimated.
    let att  = min(-(cir_buf_antTheta[cfg.thetaOffset + u32(ti)] +
                     cir_buf_antPhi[cfg.phiOffset + u32(pi_)]),
                   cfg.aMaxCombined);
    let A_db = -att + select(0.0, cfg.gMax, cfg.antModel == 1u);
    let A_sqrt = pow(10.0, A_db / 20.0);
    let z_rad  = zeta * DEG2RAD;
    return vec2f(A_sqrt * cos(z_rad), A_sqrt * sin(z_rad));   // {F_theta, F_phi}
}

// ---------------------------------------------------------------------------
// NLOS ray coefficient  (3GPP 38.901 Eq 7.5-22)
// ---------------------------------------------------------------------------
fn calc_ray_coeff(
    utCfg   : AntPanelConfig, ueAntIdx: u32,
    tZOA: f32, pAOA: f32, zetaUt: f32,
    bsCfg   : AntPanelConfig, bsAntIdx: u32,
    tZOD: f32, pAOD: f32, zetaBs: f32,
    xpr: f32, rph_off: u32,   // offset into cluster's randomPhases flat array
    cluster_link_idx: u32,
    t: f32, vel: vec2f, lambda0: f32
) -> vec2f {
    // --- antenna element positions ---
    // Rx position  (utCfg)
    let Mu  = utCfg.antSize[2];
    let Nu  = utCfg.antSize[3];
    let Pu  = utCfg.antSize[4];
    let p_rx = ueAntIdx % Pu;
    let d_rx = vec2f(
        f32((ueAntIdx / (Nu * Pu)) % Mu) * utCfg.antSpacing[2],
        f32((ueAntIdx / Pu) % Nu)        * utCfg.antSpacing[3]
    );
    // Tx position  (bsCfg)
    let Mb  = bsCfg.antSize[2];
    let Nb  = bsCfg.antSize[3];
    let Pb  = bsCfg.antSize[4];
    let p_tx = bsAntIdx % Pb;
    let d_tx = vec2f(
        f32((bsAntIdx / (Nb * Pb)) % Mb) * bsCfg.antSpacing[2],
        f32((bsAntIdx / Pb) % Nb)        * bsCfg.antSpacing[3]
    );

    // --- field patterns ---
    let Frx = calc_field_components(utCfg, tZOA, pAOA, utCfg.antPolarAngles[p_rx] + zetaUt);
    let Ftx = calc_field_components(bsCfg, tZOD, pAOD, bsCfg.antPolarAngles[p_tx] + zetaBs);

    // angles -> radians
    let tZOA_r = tZOA * DEG2RAD;
    let pAOA_r = pAOA * DEG2RAD;
    let tZOD_r = tZOD * DEG2RAD;
    let pAOD_r = pAOD * DEG2RAD;

    // --- spherical unit vectors ---
    let rRx = vec3f(sin(tZOA_r)*cos(pAOA_r), sin(tZOA_r)*sin(pAOA_r), cos(tZOA_r));
    let rTx = vec3f(sin(tZOD_r)*cos(pAOD_r), sin(tZOD_r)*sin(pAOD_r), cos(tZOD_r));

    // --- array steering phases ---
    let dot_rx = rRx.x*d_rx.x + rRx.y*d_rx.y;      // d_bar_rx.z = 0
    let dot_tx = rTx.x*d_tx.x + rTx.y*d_tx.y;
    let term4 = cexp_j(TWO_PI * dot_rx);
    let term5 = cexp_j(TWO_PI * dot_tx);

    // --- Doppler ---
    let v_speed = length(vel);
    let v_dir   = select(vec2f(0.0), vel / v_speed, v_speed > 0.0);
    let doppler = TWO_PI * (rRx.x*v_dir.x + rRx.y*v_dir.y) * v_speed / lambda0 * t;
    let term6   = cexp_j(doppler);

    // --- polarisation matrix (NLOS) ---
    let sqrt_kappa = sqrt(max(xpr, 1e-10));
    // rph_off is already a fully-resolved offset into cir_packed_in
    // (caller computed it as link_base + PACKED_OFF_RNDP + ...).
    let ph0 = cir_packed_in[rph_off    ] * DEG2RAD;
    let ph1 = cir_packed_in[rph_off + 1u] * DEG2RAD;
    let ph2 = cir_packed_in[rph_off + 2u] * DEG2RAD;
    let ph3 = cir_packed_in[rph_off + 3u] * DEG2RAD;

    // term2[i][j]
    let t200 = cexp_j(ph0);
    let t201 = vec2f(cos(ph1)/sqrt_kappa, sin(ph1)/sqrt_kappa);
    let t210 = vec2f(cos(ph2)/sqrt_kappa, sin(ph2)/sqrt_kappa);
    let t211 = cexp_j(ph3);

    // term1 = {Frx.x+0j, Frx.y+0j}  (vec2f reinterpreted as complex)
    // term3 = {Ftx.x+0j, Ftx.y+0j}
    let t1_0 = vec2f(Frx.x, 0.0);
    let t1_1 = vec2f(Frx.y, 0.0);
    let t3_0 = vec2f(Ftx.x, 0.0);
    let t3_1 = vec2f(Ftx.y, 0.0);

    // result = sum_{i,j} term1[i] * term2[i][j] * term3[j] * term4 * term5 * term6
    var result = vec2f(0.0);
    // (i=0, j=0)
    result = cadd(result, cmul(cmul(cmul(cmul(cmul(t1_0, t200), t3_0), term4), term5), term6));
    // (i=0, j=1)
    result = cadd(result, cmul(cmul(cmul(cmul(cmul(t1_0, t201), t3_1), term4), term5), term6));
    // (i=1, j=0)
    result = cadd(result, cmul(cmul(cmul(cmul(cmul(t1_1, t210), t3_0), term4), term5), term6));
    // (i=1, j=1)
    result = cadd(result, cmul(cmul(cmul(cmul(cmul(t1_1, t211), t3_1), term4), term5), term6));
    return result;
}

// ---------------------------------------------------------------------------
// LOS ray coefficient  (3GPP 38.901 Eq 7.5-22, LOS term)
// ---------------------------------------------------------------------------
fn calc_los_coeff(
    utCfg   : AntPanelConfig, ueAntIdx: u32,
    tZOA: f32, pAOA: f32, zetaUt: f32,
    bsCfg   : AntPanelConfig, bsAntIdx: u32,
    tZOD: f32, pAOD: f32, zetaBs: f32,
    t: f32, vel: vec2f, lambda0: f32, d3d: f32
) -> vec2f {
    let Mu  = utCfg.antSize[2]; let Nu = utCfg.antSize[3]; let Pu = utCfg.antSize[4];
    let p_rx = ueAntIdx % Pu;
    let d_rx = vec2f(
        f32((ueAntIdx / (Nu * Pu)) % Mu) * utCfg.antSpacing[2],
        f32((ueAntIdx / Pu) % Nu)        * utCfg.antSpacing[3]
    );
    let Mb  = bsCfg.antSize[2]; let Nb = bsCfg.antSize[3]; let Pb = bsCfg.antSize[4];
    let p_tx = bsAntIdx % Pb;
    let d_tx = vec2f(
        f32((bsAntIdx / (Nb * Pb)) % Mb) * bsCfg.antSpacing[2],
        f32((bsAntIdx / Pb) % Nb)        * bsCfg.antSpacing[3]
    );

    let Frx = calc_field_components(utCfg, tZOA, pAOA, utCfg.antPolarAngles[p_rx] + zetaUt);
    let Ftx = calc_field_components(bsCfg, tZOD, pAOD, bsCfg.antPolarAngles[p_tx] + zetaBs);

    let tZOA_r = tZOA * DEG2RAD;
    let pAOA_r = pAOA * DEG2RAD;
    let tZOD_r = tZOD * DEG2RAD;
    let pAOD_r = pAOD * DEG2RAD;

    let rRx = vec3f(sin(tZOA_r)*cos(pAOA_r), sin(tZOA_r)*sin(pAOA_r), cos(tZOA_r));
    let rTx = vec3f(sin(tZOD_r)*cos(pAOD_r), sin(tZOD_r)*sin(pAOD_r), cos(tZOD_r));

    let dot_rx = rRx.x*d_rx.x + rRx.y*d_rx.y;
    let dot_tx = rTx.x*d_tx.x + rTx.y*d_tx.y;
    let term4  = cexp_j(TWO_PI * dot_rx);
    let term5  = cexp_j(TWO_PI * dot_tx);

    let v_speed = length(vel);
    let v_dir   = select(vec2f(0.0), vel / v_speed, v_speed > 0.0);
    let doppler = TWO_PI * (rRx.x*v_dir.x + rRx.y*v_dir.y) * v_speed / lambda0 * t;
    let term6   = cexp_j(doppler);

    // LOS path phase (term7)
    let term7 = cexp_cyc(-d3d / lambda0);

    // LOS polarisation matrix [1 0; 0 -1]
    let t1_0 = vec2f(Frx.x, 0.0);
    let t1_1 = vec2f(Frx.y, 0.0);
    let t3_0 = vec2f(Ftx.x, 0.0);
    let t3_1 = vec2f(Ftx.y, 0.0);

    var result = vec2f(0.0);
    // (i=0,j=0): t2=1+0j
    result = cadd(result, cmul(cmul(cmul(cmul(cmul(t1_0, vec2f(1.0,0.0)), t3_0), term7), term4), cmul(term5, term6)));
    // (i=1,j=1): t2=-1+0j
    result = cadd(result, cmul(cmul(cmul(cmul(cmul(t1_1, vec2f(-1.0,0.0)), t3_1), term7), term4), cmul(term5, term6)));
    return result;
}

// ---------------------------------------------------------------------------
// =====================   KERNEL 1: cal_cluster_ray_kernel   ===================
// Dispatch: grid(nSite, ceil(nUT/256)), block(256,1,1)
// ---------------------------------------------------------------------------

@compute @workgroup_size(256, 1, 1)
fn cal_cluster_ray_kernel(
    @builtin(workgroup_id)       wg : vec3<u32>,
    @builtin(local_invocation_id) li: vec3<u32>
) {
    let site_idx = wg.x;
    var ue_idx   = wg.y * 256u + li.x;
    if ue_idx >= cray_disp.nUT { return; }

    let link_idx = site_idx * cray_disp.nUT + ue_idx;
    var field_site = site_idx;
    if cray_disp.sparseSlots != 0u {
        let ids = cray_slots[link_idx].ids;
        if ids.x == SLOT_DEAD { return; }
        ue_idx = ids.y;
        field_site = ids.x;
    }
    // Spatial-consistency drift: preserve this link's realization (cluster
    // params, packed rays, RNG stream position) -- the host applies the
    // procedure-A update instead of a redraw.
    if (link_idx < arrayLength(&cray_skip) && cray_skip[link_idx] != 0u) {
        return;
    }
    let lk       = cray_buf_link[link_idx];
    let ut       = cray_buf_ut[ue_idx];

    let is_o2i   = u32(ut.outdoor_ind == 0u);
    let lsp_idx  = select(select(1u, 0u, lk.losInd != 0u), 2u, is_o2i != 0u);
    // The fast fading of an O2I link has no LOS ray, whatever its LOS state.
    let has_los_ray = lk.losInd != 0u && is_o2i == 0u;

    // per-thread RNG state
    var rng = cray_buf_rng[link_idx];
    if cray_disp.scActive != 0u {
        let corr = select(select(cray_disp.scCorrNlos, cray_disp.scCorrLos, lsp_idx == 0u),
                          cray_disp.scCorrO2i, lsp_idx == 2u);
        let key = sc_hash(cray_disp.scSeed ^ sc_hash(field_site * 3u + lsp_idx + 1u));
        sc_setup(ut.scX, ut.scY, corr, key);
    }

    // --------------- 1. Cluster delays & powers ---------------
    let r_tau     = cray_buf_cmn.r_tao[lsp_idx];
    let xi_       = cray_buf_cmn.xi[lsp_idx];
    var n_cluster = cray_buf_cmn.nCluster[lsp_idx];
    let n_ray     = cray_buf_cmn.nRayPerCluster[lsp_idx];

    var delays : array<f32, 20>;
    var powers : array<f32, 20>;

    // Generate raw delays
    for (var n = 0u; n < n_cluster; n++) {
        if lk.DS > 0.0 {
            let u = max(rng_uniform(&rng), 1e-10);
            delays[n] = -r_tau * lk.DS * log(u);
        } else {
            delays[n] = 0.0;
        }
    }

    // Normalise delays (subtract min)
    var min_d = delays[0];
    for (var n = 1u; n < n_cluster; n++) { if delays[n] < min_d { min_d = delays[n]; } }
    for (var n = 0u; n < n_cluster; n++) { delays[n] -= min_d; }

    // Sort delays (bubble sort, max 20 elements)
    for (var i = 0u; i < n_cluster - 1u; i++) {
        for (var j = 0u; j < n_cluster - 1u - i; j++) {
            if delays[j] > delays[j+1u] {
                let tmp = delays[j]; delays[j] = delays[j+1u]; delays[j+1u] = tmp;
            }
        }
    }

    // Unscaled powers: exp(-delay*(r_tau-1)/(r_tau*DS)) * 10^(-xi*N(0,1)/10)
    var p_sum = 0.0;
    var zeta : array<f32, 20>;
    for (var n = 0u; n < n_cluster; n++) {
        let xi_rand = rng_normal(&rng);
        zeta[n] = xi_ * xi_rand; // per-cluster shadowing Z_n (dB), kept for the drift
        powers[n] = exp(-delays[n] * (r_tau - 1.0) / (r_tau * max(lk.DS, 1e-30)))
                  * pow(10.0, -zeta[n] / 10.0);
        p_sum += powers[n];
    }
    // Normalise
    for (var n = 0u; n < n_cluster; n++) { powers[n] /= p_sum; }

    // Delays are already in nanoseconds here: lk.DS is stored as 10^(mu+9)
    // (3GPP TR 38.901 gives mu_lgDS in log10(seconds); the +9 in
    // cal_link_param_kernel pre-converts to log10(nanoseconds)). The previous
    // `delays[n] *= 1e9` second-to-ns conversion was a leftover from CUDA where
    // lk.DS is in seconds, and it bloated tap_idx by 1e9 (and made delays in
    // the cluster_buf nonsensically large for downstream consumers).

    // Remove the clusters more than 25 dB below the strongest one (TR 38.901
    // Step 6). The powers with the LOS component of (7.5-8) are used only in
    // (7.5-9) and (7.5-14), so the threshold applies to the powers of (7.5-6),
    // as in ns-3's RemoveWeakClusters.
    var max_p = powers[0];
    for (var n = 1u; n < n_cluster; n++) { if powers[n] > max_p { max_p = powers[n]; } }
    let threshold = max_p * pow(10.0, -2.5);
    var valid = 0u;
    for (var i = 0u; i < n_cluster; i++) {
        if powers[i] >= threshold {
            if valid != i {
                delays[valid] = delays[i];
                powers[valid] = powers[i];
                zeta[valid]   = zeta[i];
            }
            valid++;
        }
    }
    n_cluster = valid;
    // LOS delay scaling, TR 38.901 (7.5-3)/(7.5-4), AFTER the powers (7.5-5
    // uses the unscaled delays) and for every LOS link with its own K (0 dB
    // on indoor LOS), exactly as ns-3's AdjustClusterDelaysForLosCondition.
    // It was missing: LOS links carried 2.4x shorter cluster delays than the
    // CPU at K = 9 dB (chanparam-20260920, tauMax/DS 2.6 vs 6.4).
    var c_tau = 1.0;
    if has_los_ray {
        let kdb = 10.0 * log10(max(lk.K, 1e-10));
        c_tau   = 0.7705 - 0.0433 * kdb + 2e-4 * kdb * kdb + 17e-6 * kdb * kdb * kdb;
        for (var n = 0u; n < n_cluster; n++) { delays[n] = delays[n] / c_tau; }
    }
    // Find two strongest
    var s0 = 0u; var s1 = 1u;
    if n_cluster >= 2u {
        if powers[1] > powers[0] { s0 = 1u; s1 = 0u; }
        for (var n = 2u; n < n_cluster; n++) {
            if powers[n] > powers[s0] { s1 = s0; s0 = n; }
            else if powers[n] > powers[s1] { s1 = n; }
        }
    } else { s0 = 0u; s1 = 0u; }

    // Apply K-factor (LOS) -- lk.K is already linear from cal_link_param.
    // TR 38.901 7.5-8: this K-adjustment feeds ANGLE generation (7.5-9..13)
    // only. The EXPORTED cluster powers stay UN-adjusted: Eq 7.5-29/30 in
    // the matrix kernel applies the Rician split at coefficient level, and
    // applying K in both places double-counted it -- cluster 0 carried 99%+
    // of the power instead of ~K/(K+1), which collapsed in-lobe NLOS
    // scatter and deepened the same-site interference floor by ~9 dB.
    var powers_exp : array<f32, 20>;
    for (var n = 0u; n < n_cluster; n++) { powers_exp[n] = powers[n]; }
    if has_los_ray {
        let K_lin = lk.K;
        let sc    = 1.0 / (1.0 + K_lin);
        for (var n = 1u; n < n_cluster; n++) { powers[n] *= sc; }
        powers[0] = K_lin / (1.0 + K_lin) + powers[0] * sc;
    }

    // --------------- 2. Cluster angles (genClusterAngleGPU) ---------------
    var phi_n_AoA   : array<f32, 20>;
    var phi_n_AoD   : array<f32, 20>;
    var theta_n_ZOA : array<f32, 20>;
    var theta_n_ZOD : array<f32, 20>;

    let C_ASA = cray_buf_cmn.C_ASA[lsp_idx];
    let C_ASD = cray_buf_cmn.C_ASD[lsp_idx];
    let C_ZSA = cray_buf_cmn.C_ZSA[lsp_idx];

    // C_ZSD is computed per-link from mu_lgZSD: (3/8) * 10^(mu_lgZSD) -- not a cluster array
    let C_ZSD = (3.0 / 8.0) * pow(10.0, lk.mu_lgZSD);

    // Select C_phi, C_theta based on scenario
    let C_phi   = select(select(cray_buf_cmn.C_phi_NLOS,   cray_buf_cmn.C_phi_LOS,   lk.losInd != 0u), cray_buf_cmn.C_phi_O2I,   is_o2i != 0u);
    let C_theta = select(select(cray_buf_cmn.C_theta_NLOS, cray_buf_cmn.C_theta_LOS, lk.losInd != 0u), cray_buf_cmn.C_theta_O2I, is_o2i != 0u);

    // Scale C_phi for LOS K-factor (3GPP 38.901 Eq 7.5-10) -- lk.K is linear
    // Azimuth uses 3GPP 38.901 Eq 7.5-10; zenith uses the DISTINCT Eq 7.5-15
    // polynomial. The previous code reused the azimuth Kfac for both, mis-scaling
    // LOS zenith spread. Matches CalculateCphi / CalculateCtheta.
    var C_phi_scaled   = C_phi;
    var C_theta_scaled = C_theta;
    // The links with a LOS ray only (LOS and not O2I), as ns-3's
    // CalculateCphi / CalculateCtheta.
    if has_los_ray {
        let K_dB = 10.0 * log10(max(lk.K, 1e-10));
        let KfacPhi   = 1.1035 - 0.028 * K_dB - 0.002 * K_dB * K_dB + 0.0001 * K_dB * K_dB * K_dB;
        let KfacTheta = 1.3086 + 0.0339 * K_dB - 0.0077 * K_dB * K_dB + 0.0002 * K_dB * K_dB * K_dB;
        C_phi_scaled   = C_phi   * KfacPhi;
        C_theta_scaled = C_theta * KfacTheta;
    }

    // Eq 7.5-9 / 7.5-14: phi_n = 2*(ASA/1.4)*invCDF * sign * eps + phi_LOS
    // Use lookup of the 3GPP per-cluster sign and coupling from RayOffsetAngles
    var max_abs_power = 0.0;
    for (var n = 0u; n < n_cluster; n++) { max_abs_power = max(max_abs_power, abs(powers[n])); }

    // TR 38.901 Eq 7.5-9 (azimuth) / 7.5-14 (zenith). The previous code
    // computed -ln(r)/(2*C/1.4): it dropped the sqrt, dropped the
    // ASA/ASD spread factor, inverted the 2/1.4 grouping, and the AoD
    // branch divided by cASD (the INTRA-cluster ray-offset constant)
    // instead of C_phi. Net result: cluster angles ~30-60x too narrow,
    // so NLOS links lost their wide-angle scatter and far-off-axis
    // interference sat on the element-pattern floor (~16 dB below the
    // CPU reference).
    // Cluster mean angles, matching the ns-3 CPU model's
    // GenerateClusterAngles (three-gpp-channel-model.cc) exactly:
    // - ONE magnitude term per cluster (angle = 2*sqrt(-ln r)/1.4/C_phi for
    //   azimuth, -ln(r)/C_theta for zenith) scales AoA/AoD (resp. ZoA/ZoD)
    //   jointly, and ONE random sign Xn is SHARED by all four dimensions of
    //   a cluster (the previous code drew four independent signs, which
    //   broke the joint departure/arrival angle structure the CPU model
    //   produces and cost ~5 dB of beamformed gain on multi-cluster pages).
    // - The per-dimension Y_n jitter (sigma = spread/7) stays independent.
    for (var n = 0u; n < n_cluster; n++) {
        let neg_ln = max(-log(powers[n] / max(max_abs_power, 1e-30)), 0.0);
        let az_mag = 2.0 * sqrt(neg_ln) / (1.4 * C_phi_scaled);
        let ze_mag = neg_ln / C_theta_scaled;
        let xn = select(-1.0, 1.0, rng_uniform(&rng) >= 0.5); // shared sign
        cray_state[link_idx].xn[n] = xn; // reused by the procedure-A angle update

        phi_n_AoA[n] = wrap_azimuth(lk.ASA * az_mag * xn +
                                    rng_normal(&rng) * lk.ASA / 7.0 + lk.phi_LOS_AOA);
        phi_n_AoD[n] = wrap_azimuth(lk.ASD * az_mag * xn +
                                    rng_normal(&rng) * lk.ASD / 7.0 + lk.phi_LOS_AOD);
        // ZoA centers on the LOS inclination for outdoor UEs and on 90 deg
        // for O2I (Eq 7.5-16), matching the CPU model's branch.
        let zoa_base = select(lk.theta_LOS_ZOA, 90.0, is_o2i != 0u);
        theta_n_ZOA[n] = wrap_zenith(lk.ZSA * ze_mag * xn +
                                     rng_normal(&rng) * lk.ZSA / 7.0 + zoa_base);
        theta_n_ZOD[n] = wrap_zenith(lk.ZSD * ze_mag * xn +
                                     rng_normal(&rng) * lk.ZSD / 7.0 +
                                     lk.theta_LOS_ZOD + lk.mu_offset_ZOD);
    }

    // LOS recentering (Eq 7.5-12/7.5-17): rigidly shift ALL clusters by the
    // offset of cluster 0 from the LOS direction, computed from the ORIGINAL
    // cluster-0 draw. The previous code overwrote angle[0] first and then
    // subtracted the already-recentered value for n >= 1, which made the
    // recentering a NO-OP for every cluster but the first: LOS links' non-c0
    // clusters stayed scattered around the un-shifted random center, costing
    // ~7 dB of beamformed gain on those pages vs the CPU model.
    if has_los_ray {
        let d_aoa = phi_n_AoA[0]   - lk.phi_LOS_AOA;
        let d_aod = phi_n_AoD[0]   - lk.phi_LOS_AOD;
        let d_zoa = theta_n_ZOA[0] - lk.theta_LOS_ZOA;
        let d_zod = theta_n_ZOD[0] - lk.theta_LOS_ZOD;
        for (var n = 0u; n < n_cluster; n++) {
            phi_n_AoA[n]   = wrap_azimuth(phi_n_AoA[n] - d_aoa);
            phi_n_AoD[n]   = wrap_azimuth(phi_n_AoD[n] - d_aod);
            theta_n_ZOA[n] = wrap_zenith(theta_n_ZOA[n] - d_zoa);
            theta_n_ZOD[n] = wrap_zenith(theta_n_ZOD[n] - d_zod);
        }
    }

    // --------------- 3. Ray angles (genRayAngleGPU) ---------------
    // phi_nm_* / theta_nm_* written directly to flat storage -- no private staging
    let alpha_m = cray_buf_cmn.RayOffsetAngles;

    for (var c = 0u; c < n_cluster; c++) {
        for (var r = 0u; r < n_ray; r++) {
            let idx = c * MAX_RAYS + r;
            let s_asa = select(-1.0, 1.0, rng_uniform(&rng) >= 0.5);
            let s_asd = select(-1.0, 1.0, rng_uniform(&rng) >= 0.5);
            let s_zsa = select(-1.0, 1.0, rng_uniform(&rng) >= 0.5);
            let s_zsd = select(-1.0, 1.0, rng_uniform(&rng) >= 0.5);

            let link_base = link_idx * PACKED_LINK_STRIDE;
            // ZOD: 3/8 * 10^mu_lgZSD offset (3GPP Eq 7.5-20)
            let zsd_offset = (3.0 / 8.0) * pow(10.0, lk.mu_lgZSD) * alpha_m[r] * s_zsd;
            let ra = wrap_ray(phi_n_AoA[c] + C_ASA * alpha_m[r] * s_asa,
                              theta_n_ZOA[c] + C_ZSA * alpha_m[r] * s_zsa);
            let rd = wrap_ray(phi_n_AoD[c] + C_ASD * alpha_m[r] * s_asd,
                              theta_n_ZOD[c] + zsd_offset);
            cray_packed_out[link_base + PACKED_OFF_AOA + idx] = ra.x;
            cray_packed_out[link_base + PACKED_OFF_ZOA + idx] = ra.y;
            cray_packed_out[link_base + PACKED_OFF_AOD + idx] = rd.x;
            cray_packed_out[link_base + PACKED_OFF_ZOD + idx] = rd.y;
        }
    }

    // --------------- 4. XPR and random phases ---------------
    // xpr / randomPhases written directly to flat storage -- no private staging
    for (var c = 0u; c < n_cluster; c++) {
        for (var r = 0u; r < n_ray; r++) {
            let idx = c * n_ray + r;
            let link_base = link_idx * PACKED_LINK_STRIDE;
            cray_packed_out[link_base + PACKED_OFF_XPR + idx] =
                pow(10.0, (cray_buf_cmn.mu_XPR[lsp_idx]
                           + cray_buf_cmn.sigma_XPR[lsp_idx] * rng_normal(&rng)) / 10.0);
            for (var p = 0u; p < 4u; p++) {
                cray_packed_out[link_base + PACKED_OFF_RNDP + idx * 4u + p] =
                    (rng_uniform(&rng) - 0.5) * 360.0;
            }
        }
    }

    // --------------- 4b. Per-ray Doppler state: phase 0 at the draw, rate from the ray angles ---------------
    {
        let vRxD = vec2f(ut.velocity[0], ut.velocity[1]);
        var vTxD = vec2f(0.0, 0.0);
        if cray_disp.sparseSlots != 0u { vTxD = cray_slots[link_idx].vTx.xy; }
        let lam = cray_buf_cmn.lambda_0;
        let link_base = link_idx * PACKED_LINK_STRIDE;
        for (var c = 0u; c < n_cluster; c++) {
            for (var r = 0u; r < n_ray; r++) {
                let idx = c * MAX_RAYS + r;
                let rate = ray_dop_rate(cray_packed_out[link_base + PACKED_OFF_ZOA + idx],
                                        cray_packed_out[link_base + PACKED_OFF_AOA + idx],
                                        cray_packed_out[link_base + PACKED_OFF_ZOD + idx],
                                        cray_packed_out[link_base + PACKED_OFF_AOD + idx],
                                        vRxD, vTxD, lam);
                cray_state[link_idx].rayPhase[idx] = 0.0;
                cray_state[link_idx].rayRate[idx] = rate;
            }
        }
        cray_state[link_idx].rayPhase[RAYDOP_LOS] = 0.0;
        cray_state[link_idx].rayRate[RAYDOP_LOS] = ray_dop_rate(lk.theta_LOS_ZOA, lk.phi_LOS_AOA,
                                                                lk.theta_LOS_ZOD, lk.phi_LOS_AOD,
                                                                vRxD, vTxD, lam);
        cray_state[link_idx].rayTime = cray_disp.refTime;
    }

    // --------------- 5. Write output ---------------
    cray_buf_cluster[link_idx].nCluster        = n_cluster;
    cray_buf_cluster[link_idx].nRayPerCluster  = n_ray;
    cray_buf_cluster[link_idx].strongest2[0]   = s0;
    cray_buf_cluster[link_idx].strongest2[1]   = s1;

    for (var n = 0u; n < n_cluster; n++) {
        cray_buf_cluster[link_idx].delays[n]      = delays[n];
        // Un-K-adjusted powers (see the K-factor comment above): the
        // matrix/CIR consumers and the host m_clusterPower expect 7.5-5
        // powers; the Rician split happens at coefficient level.
        cray_buf_cluster[link_idx].powers[n]      = powers_exp[n];
        cray_buf_cluster[link_idx].phi_n_AoA[n]   = phi_n_AoA[n];
        cray_buf_cluster[link_idx].phi_n_AoD[n]   = phi_n_AoD[n];
        cray_buf_cluster[link_idx].theta_n_ZOA[n] = theta_n_ZOA[n];
        cray_buf_cluster[link_idx].theta_n_ZOD[n] = theta_n_ZOD[n];
    }
    // xpr / randomPhases / phi_nm_* / theta_nm_* already written element-by-element above

    // Procedure-A state for this realization: absolute consistency delays
    // (TR 38.901 7.6.3.2, k=0: normalised delay + propagation delay) and the
    // shadowing the powers were drawn with. genTime = this refresh.
    for (var n = 0u; n < n_cluster; n++) {
        cray_state[link_idx].tauCons[n] = delays[n] + lk.d3d / 3e8 * 1e9;
        cray_state[link_idx].zeta[n]    = zeta[n];
    }
    cray_state[link_idx].genTime = cray_disp.refTime;
    cray_state[link_idx].valid   = 1u;
    cray_state[link_idx].DS      = lk.DS;
    cray_state[link_idx].rTau    = r_tau;
    cray_state[link_idx].d3d     = lk.d3d;
    cray_state[link_idx].cTau    = c_tau;

    // Persist RNG state
    cray_buf_rng[link_idx] = rng;
}

// ---------------------------------------------------------------------------
// drift_cluster_kernel -- TR 38.901 7.6.3.2 procedure A on the GPU.
//
// One thread per drifted (cray_skip = 1) link. Mirrors
// ThreeGppChannelModel::UpdateChannelParameters: delay update (7.6-9/10) on
// the absolute consistency delays, angle update (7.6-11..14) with the
// velocity rotation and the shared +-1 sign for NLOS, power recompute
// (7.5-5/6) from the drifted delays with the ORIGINAL per-cluster shadowing,
// strongest-2 re-selection. Writes the drifted cluster params in place, the
// per-cluster angle deltas for the ray shift, and the new state. A base station
// is static (tx velocity 0); a transmitting terminal of a sparse link table
// brings its velocity in cray_slots.
// ---------------------------------------------------------------------------
fn rotate_velocity(alpha: f32, beta: f32, gamma: f32, eta: f32, v: vec2f, xn: f32) -> vec2f {
    let sa = sin(alpha); let ca = cos(alpha);
    let sb = sin(beta);  let cb = cos(beta);
    let sg = sin(gamma); let cg = cos(gamma);
    let se = sin(eta);   let ce = cos(eta);
    let x = (ca * cb * cg * ce - sa * se * xn - ca * sb * sg * ce) * v.x +
            (-ca * cb * cg * se - sa * ce * xn + ca * sb * sg * se) * v.y;
    let y = (sa * cb * cg * ce + ca * se * xn - sa * sb * sg * ce) * v.x +
            (-sa * cb * cg * se + ca * ce * xn + sa * sb * sg * se) * v.y;
    return vec2f(x, y);
}

// Sine of a zenith angle as the divisor of the azimuth rates (7.6-11, 7.6-13),
// kept away from zero: at a zenith of exactly 0 or 180 degrees the f32 sine is
// 0 on some devices, and the division would turn the azimuth, and with it the
// whole channel of the link, into inf and NaN. The floor only touches zenith
// angles within the last few f32 steps of a pole, where the azimuth is
// undefined anyway.
fn pole_safe_sin(s: f32) -> f32 {
    return select(s, select(-1e-6, 1e-6, s >= 0.0), abs(s) < 1e-6);
}

@compute @workgroup_size(64)
fn drift_cluster_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let link = gid.x;
    if (link >= cray_drift_uni.nLinks) { return; }
    if (link >= arrayLength(&cray_skip) || cray_skip[link] != 1u) { return; }
    if (cray_state[link].valid == 0u) { return; }
    let nowSec = cray_drift_uni.nowSec;
    let dt = nowSec - cray_state[link].genTime;
    if (dt <= 0.0) { return; }
    let nc = min(cray_buf_cluster[link].nCluster, 20u);
    if (nc == 0u) { return; }
    let lk  = cray_buf_link[link];
    var ue  = link % cray_drift_uni.nUT;
    var vTx = vec2f(0.0, 0.0);
    if (cray_drift_uni.sparse != 0u) {
        ue  = cray_slots[link].ids.y;
        vTx = cray_slots[link].vTx.xy;
    }
    let ut  = cray_buf_ut[ue];
    let is_o2i  = u32(ut.outdoor_ind == 0u);
    let lsp_idx = select(select(1u, 0u, lk.losInd != 0u), 2u, is_o2i != 0u);
    // The LSP kernel re-evaluates lk.DS at every refresh (spatially correlated
    // with the UE position); the CPU model keeps the generation DS for the
    // life of a drifted link, so use the frozen copy from the state.
    let r_tau = cray_state[link].rTau;
    let DS_s  = max(cray_state[link].DS, 1e-30) * 1e-9;
    let vRx = vec2f(ut.velocity[0], ut.velocity[1]);
    let los = lk.losInd != 0u && is_o2i == 0u; // has a LOS ray

    // Per-cluster shadowing update (CPU UpdateClusterShadowingTerm): a
    // correlated random walk with the UE displacement since the last update
    // (|v| dt = the straight-line displacement unless the UE turned mid-step),
    // drawn from the link's persisted RNG stream.
    var rng = cray_buf_rng[link];
    let xi_  = cray_buf_cmn.xi[lsp_idx];
    let dcor = max(cray_drift_uni.dcor[lsp_idx], 1e-6);
    let R = exp(-length(vRx) * dt / dcor);
    let Rc = sqrt(max(1.0 - R * R, 0.0));
    for (var n = 0u; n < nc; n++) {
        cray_state[link].zeta[n] = R * cray_state[link].zeta[n] + Rc * rng_normal(&rng) * xi_;
    }
    cray_buf_rng[link] = rng;

    // previous cluster-level state
    var aoa : array<f32, 20>; var aod : array<f32, 20>;
    var zoa : array<f32, 20>; var zod : array<f32, 20>;
    var tau : array<f32, 20>;
    for (var n = 0u; n < nc; n++) {
        aoa[n] = cray_buf_cluster[link].phi_n_AoA[n];
        aod[n] = cray_buf_cluster[link].phi_n_AoD[n];
        zoa[n] = cray_buf_cluster[link].theta_n_ZOA[n];
        zod[n] = cray_buf_cluster[link].theta_n_ZOD[n];
        tau[n] = cray_state[link].tauCons[n]; // ns, absolute
    }

    // (7.6-9/10) delay update on the absolute consistency delays
    var minTau = 1e30;
    for (var n = 0u; n < nc; n++) {
        let sZoa = sin(zoa[n] * DEG2RAD); let cAoa = cos(aoa[n] * DEG2RAD); let sAoa = sin(aoa[n] * DEG2RAD);
        let sZod = sin(zod[n] * DEG2RAD); let cAod = cos(aod[n] * DEG2RAD); let sAod = sin(aod[n] * DEG2RAD);
        let dTau_s = (sZoa * cAoa * vRx.x + sZoa * sAoa * vRx.y +
                      sZod * cAod * vTx.x + sZod * sAod * vTx.y) / 3e8 * dt;
        tau[n] = tau[n] - dTau_s * 1e9;
        minTau = min(minTau, tau[n]);
    }

    // (7.6-11..14) angle update, using the PREVIOUS absolute delays and angles
    var nAoa : array<f32, 20>; var nAod : array<f32, 20>;
    var nZoa : array<f32, 20>; var nZod : array<f32, 20>;
    for (var n = 0u; n < nc; n++) {
        let xn = cray_state[link].xn[n];
        var vpRx = vRx - vTx;
        var vpTx = vTx - vRx;
        if (!los) {
            let beta  = 0.5 * PI - zod[n] * DEG2RAD;
            let gamma = 0.5 * PI - zoa[n] * DEG2RAD;
            let rxP = rotate_velocity(PI + aod[n] * DEG2RAD, beta, gamma, -aoa[n] * DEG2RAD, vRx, xn);
            let txP = rotate_velocity(-aod[n] * DEG2RAD, beta, gamma, PI + aoa[n] * DEG2RAD, vTx, xn);
            vpRx = rxP - vTx;
            vpTx = txP - vRx;
        }
        let prevTau_s = cray_state[link].tauCons[n] * 1e-9; // before this update
        let sAod = sin(aod[n] * DEG2RAD); let cAod = cos(aod[n] * DEG2RAD);
        let sZod = sin(zod[n] * DEG2RAD); let cZod = cos(zod[n] * DEG2RAD);
        let sAoa = sin(aoa[n] * DEG2RAD); let cAoa = cos(aoa[n] * DEG2RAD);
        let sZoa = sin(zoa[n] * DEG2RAD); let cZoa = cos(zoa[n] * DEG2RAD);
        let den = 3e8 * prevTau_s;
        nAod[n] = aod[n] + ((-sAod * vpRx.x + cAod * vpRx.y) / (den * pole_safe_sin(sZod)) * dt) * RAD2DEG;
        nZod[n] = zod[n] + ((cZod * cAod * vpRx.x + cZod * -sAod * vpRx.y) / den * dt) * RAD2DEG;
        nAoa[n] = aoa[n] + ((-sAoa * vpTx.x + cAoa * vpTx.y) / (den * pole_safe_sin(sZoa)) * dt) * RAD2DEG;
        nZoa[n] = zoa[n] + ((cZoa * cAoa * vpTx.x + cZoa * sAoa * vpTx.y) / den * dt) * RAD2DEG;
    }

    // (7.5-5/6) powers from the drifted normalised delays, unscaled for a LOS
    // ray as at the draw
    var pw : array<f32, 20>;
    var psum = 0.0;
    for (var n = 0u; n < nc; n++) {
        let d_s = (tau[n] - minTau) * 1e-9 * cray_state[link].cTau;
        pw[n] = exp(-d_s * (r_tau - 1.0) / (r_tau * DS_s)) * pow(10.0, -cray_state[link].zeta[n] / 10.0);
        psum += pw[n];
    }
    var s0 = 0u; var s1 = 0u;
    if (nc > 1u) {
        var mp = pw[0];
        for (var n = 1u; n < nc; n++) { if (mp < pw[n]) { mp = pw[n]; s0 = n; } }
        s1 = select(0u, 1u, s0 == 0u);
        mp = pw[s1];
        for (var n = 0u; n < nc; n++) { if (n != s0 && mp < pw[n]) { mp = pw[n]; s1 = n; } }
    }

    // write back: cluster params, deltas, state
    let dbase = link * 80u;
    for (var n = 0u; n < nc; n++) {
        cray_buf_cluster[link].delays[n]      = tau[n] - minTau;
        cray_buf_cluster[link].powers[n]      = pw[n] / max(psum, 1e-30);
        cray_buf_cluster[link].phi_n_AoA[n]   = nAoa[n];
        cray_buf_cluster[link].phi_n_AoD[n]   = nAod[n];
        cray_buf_cluster[link].theta_n_ZOA[n] = nZoa[n];
        cray_buf_cluster[link].theta_n_ZOD[n] = nZod[n];
        cray_delta[dbase + n]       = nAoa[n] - aoa[n];
        cray_delta[dbase + 20u + n] = nAod[n] - aod[n];
        cray_delta[dbase + 40u + n] = nZoa[n] - zoa[n];
        cray_delta[dbase + 60u + n] = nZod[n] - zod[n];
        cray_state[link].tauCons[n] = tau[n];
    }
    cray_buf_cluster[link].strongest2[0] = s0;
    cray_buf_cluster[link].strongest2[1] = s1;
    // Per-ray Doppler state (7.6.6): the phase accumulates the old rate over
    // the interval, then the rate follows the shifted ray angles.
    {
        let lam = cray_buf_cmn.lambda_0;
        let pbase = link * PACKED_LINK_STRIDE;
        let rdt = nowSec - cray_state[link].rayTime;
        for (var n = 0u; n < nc; n++) {
            for (var m = 0u; m < 20u; m++) {
                let cr = n * 20u + m;
                let ra = wrap_ray(cray_packed_out[pbase + PACKED_OFF_AOA + cr] + (nAoa[n] - aoa[n]),
                                  cray_packed_out[pbase + PACKED_OFF_ZOA + cr] + (nZoa[n] - zoa[n]));
                let rdd = wrap_ray(cray_packed_out[pbase + PACKED_OFF_AOD + cr] + (nAod[n] - aod[n]),
                                   cray_packed_out[pbase + PACKED_OFF_ZOD + cr] + (nZod[n] - zod[n]));
                cray_state[link].rayPhase[cr] = cray_state[link].rayPhase[cr] + cray_state[link].rayRate[cr] * rdt;
                cray_state[link].rayRate[cr] = ray_dop_rate(ra.y, ra.x, rdd.y, rdd.x, vRx, vTx, lam);
            }
        }
        cray_state[link].rayPhase[RAYDOP_LOS] = cray_state[link].rayPhase[RAYDOP_LOS] + cray_state[link].rayRate[RAYDOP_LOS] * rdt;
        cray_state[link].rayRate[RAYDOP_LOS] = ray_dop_rate(lk.theta_LOS_ZOA, lk.phi_LOS_AOA,
                                                            lk.theta_LOS_ZOD, lk.phi_LOS_AOD,
                                                            vRx, vTx, lam);
        cray_state[link].rayTime = nowSec;
    }
    cray_state[link].genTime = nowSec;
    // The link parameters were re-evaluated at the current distance; the LOS
    // ray keeps the phase it was drawn with.
    cray_buf_link[link].d3d = cray_state[link].d3d;
}

// Ray shift for every preserved link from the on-device deltas (rays move
// with their cluster; XPR / phases / offsets preserved).
@compute @workgroup_size(64)
fn drift_packed_angles_all_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    // One thread per (link, cluster), rays in a loop: 20 threads per link
    // keep a one-dimensional dispatch under the workgroup limit for any link
    // count the buffers can hold.
    let total = cray_drift_uni.nLinks * 20u;
    if (gid.x >= total) { return; }
    let link = gid.x / 20u;
    if (link >= arrayLength(&cray_skip) || cray_skip[link] != 1u) { return; }
    if (cray_state[link].valid == 0u) { return; }
    let c  = gid.x % 20u;
    if (c >= cray_buf_cluster[link].nCluster) { return; }
    let base  = link * PACKED_LINK_STRIDE;
    let dbase = link * 80u;
    for (var m = 0u; m < 20u; m++) {
        let cr = c * 20u + m;
        let ra = wrap_ray(cray_packed_out[base + PACKED_OFF_AOA + cr] + cray_delta[dbase + c],
                          cray_packed_out[base + PACKED_OFF_ZOA + cr] + cray_delta[dbase + 40u + c]);
        let rd = wrap_ray(cray_packed_out[base + PACKED_OFF_AOD + cr] + cray_delta[dbase + 20u + c],
                          cray_packed_out[base + PACKED_OFF_ZOD + cr] + cray_delta[dbase + 60u + c]);
        cray_packed_out[base + PACKED_OFF_AOA + cr] = ra.x;
        cray_packed_out[base + PACKED_OFF_ZOA + cr] = ra.y;
        cray_packed_out[base + PACKED_OFF_AOD + cr] = rd.x;
        cray_packed_out[base + PACKED_OFF_ZOD + cr] = rd.y;
    }
}

// ---------------------------------------------------------------------------
// drift_packed_angles_kernel
//
// Spatial-consistency procedure A (TR 38.901 7.6.3.2): rays move WITH their
// cluster -- intra-cluster offsets, coupling, XPR and initial phases are
// preserved. The host computes per-cluster mean-angle deltas (drifted minus
// previous, degrees) and this kernel shifts the preserved packed per-ray
// angles in place. One thread per (driftLink, cluster, ray).
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn drift_packed_angles_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = arrayLength(&cray_drift) * 400u;
    if (gid.x >= total) { return; }
    let d    = gid.x / 400u;
    let cr   = gid.x % 400u;
    let c    = cr / 20u;
    let link = cray_drift[d].linkIdx;
    let base = link * PACKED_LINK_STRIDE;
    let ra = wrap_ray(cray_packed_out[base + PACKED_OFF_AOA + cr] + cray_drift[d].dAOA[c],
                      cray_packed_out[base + PACKED_OFF_ZOA + cr] + cray_drift[d].dZOA[c]);
    let rd = wrap_ray(cray_packed_out[base + PACKED_OFF_AOD + cr] + cray_drift[d].dAOD[c],
                      cray_packed_out[base + PACKED_OFF_ZOD + cr] + cray_drift[d].dZOD[c]);
    cray_packed_out[base + PACKED_OFF_AOA + cr] = ra.x;
    cray_packed_out[base + PACKED_OFF_ZOA + cr] = ra.y;
    cray_packed_out[base + PACKED_OFF_AOD + cr] = rd.x;
    cray_packed_out[base + PACKED_OFF_ZOD + cr] = rd.y;
}

// ---------------------------------------------------------------------------
// =====================   KERNEL 2: generate_cir_kernel   ====================
// Dispatch: grid(nActiveLinks, nSnapshots), block(NMAXTAPS,1,1)
// Each workgroup processes one (link, snapshot) pair.
// The outer BS-antenna loop is serial inside the workgroup (like CUDA).
// ---------------------------------------------------------------------------

var<workgroup> wg_Hlink  : array<vec2f, 192>;   // NMAXTAPS(24) * MAX_UE_ANT(8)
var<workgroup> wg_tapIdx : array<u32,   24>;
var<workgroup> wg_tapCnt : atomic<u32>;

// Per-cluster parallelization scaffolding: each of the 24 workgroup
// threads handles one cluster of the link. Strongest clusters expand
// into N_SUB_CLUSTER(=3) sub-taps; regular clusters produce a single
// tap. wg_clusterTapOffset[c] = starting slot in wg_Hlink/wg_tapIdx
// for cluster c; wg_clusterTapCount[c] = number of taps (1 or 3).
// wg_tapCountTotal = sum over active clusters (capped at NMAXTAPS).
var<workgroup> wg_clusterTapOffset : array<u32, 24>;
var<workgroup> wg_clusterTapCount  : array<u32, 24>;
var<workgroup> wg_tapCountTotal    : u32;

// Packed-buffer helpers for cir_buf_packed_out. The buffer is a flat
// array<u32>; cirCoe entries (vec2f = 2 floats) are stored as 2 u32
// via bitcast. cirNormDelay and cirNtaps entries are u32 directly.
fn pack_write_vec2f(idx_u32: u32, v: vec2f) {
    cir_buf_packed_out[idx_u32]      = bitcast<u32>(v.x);
    cir_buf_packed_out[idx_u32 + 1u] = bitcast<u32>(v.y);
}
fn pack_read_vec2f(idx_u32: u32) -> vec2f {
    return vec2f(bitcast<f32>(cir_buf_packed_out[idx_u32]),
                 bitcast<f32>(cir_buf_packed_out[idx_u32 + 1u]));
}

@compute @workgroup_size(24, 1, 1)      // NMAXTAPS threads
fn generate_cir_kernel(
    @builtin(workgroup_id)       wg : vec3<u32>,
    @builtin(local_invocation_id) li: vec3<u32>
) {
    let active_link_idx = wg.x;
    let snapshot_idx    = wg.y;

    if active_link_idx >= cir_disp.nActiveLinks { return; }

    let al  = cir_buf_activeLink[active_link_idx];
    let cid = al.cid; let uid = al.uid;
    let lk  = cir_buf_link[al.lspReadIdx];

    let ut       = cir_buf_ut[uid];
    let cell     = cir_buf_cell[cid];
    let is_o2i   = u32(ut.outdoor_ind == 0u);
    let lsp_idx  = select(select(1u, 0u, lk.losInd != 0u), 2u, is_o2i != 0u);

    let utCfg   = cir_buf_antCfg[ut.antPanelIdx];
    let bsCfg   = cir_buf_antCfg[cell.antPanelIdx];
    let nUtAnt  = utCfg.nAnt;
    let nCellAnt = bsCfg.nAnt;

    let vel = vec2f(ut.velocity[0], ut.velocity[1]);

    // Snapshot time
    let time_offset  = 1e-3 / (cir_uni_sim.sc_spacing_hz * 15e3 * f32(cir_uni_sim.n_snapshot_per_slot));
    var snap_time    = cir_disp.refTime + f32(snapshot_idx) * time_offset;
    if cir_uni_sys.enable_propagation_delay == 1u {
        snap_time += lk.d3d / 3.0e8;
    }

    // CIR snapshot offset in the packed output buffer. al.cirCoeOffset
    // is kept in vec2f-units (= linkIdx * nSnap*nUe*nBs*NMAXTAPS) so
    // CFR can use it unchanged via its sub-range view of the packed
    // buffer. The packed buffer's u32 layout starts with the entire
    // cirCoe region at offset 0, so the kernel multiplies the
    // vec2f-units offset by 2 to get u32-units.
    let snap_off_vec2f = al.cirCoeOffset
                       + snapshot_idx * nUtAnt * nCellAnt * NMAXTAPS;
    let snap_off_u32 = snap_off_vec2f * 2u;

    // ---- disabled fading path ----
    if cir_uni_sys.disable_small_scale_fading == 1u {
        if li.x == 0u {
            let path_gain = -(lk.pathloss - lk.SF);
            let ps        = pow(10.0, path_gain / 20.0);
            let tZOD = wrap_zenith (lk.theta_LOS_ZOD - cell.antPanelOrientation[0]);
            let pAOD = wrap_azimuth(lk.phi_LOS_AOD   - cell.antPanelOrientation[1]);
            let tZOA = wrap_zenith (lk.theta_LOS_ZOA - ut.antPanelOrientation[0]);
            let pAOA = wrap_azimuth(lk.phi_LOS_AOA   - ut.antPanelOrientation[1]);
            let zetaBs = cell.antPanelOrientation[2];
            let zetaUt = ut.antPanelOrientation[2];
            for (var ua = 0u; ua < nUtAnt; ua++) {
                for (var ba = 0u; ba < nCellAnt; ba++) {
                    let coeff = calc_los_coeff(
                        utCfg, ua, tZOA, pAOA, zetaUt,
                        bsCfg, ba, tZOD, pAOD, zetaBs,
                        snap_time, vel, cir_buf_cmn.lambda_0, lk.d3d
                    );
                    let dst_u32 = snap_off_u32 + ((ua * nCellAnt + ba) * NMAXTAPS) * 2u;
                    pack_write_vec2f(dst_u32, coeff * ps);
                }
            }
            if snapshot_idx == 0u {
                cir_buf_packed_out[cir_disp.cirNormDelayRegionBase + al.cirNormDelayOffset] = 0u;
                cir_buf_packed_out[cir_disp.cirNtapsRegionBase     + al.cirNtapsOffset]     = 1u;
            }
        }
        return;
    }

    let cp     = cir_buf_cluster[al.lspReadIdx];
    let n_cl   = cp.nCluster;
    let n_ray  = cp.nRayPerCluster;

    // K-factor (Rician). lk.K is stored in *linear* units by cal_link_param.
    var KR       = 0.0;
    var los_power = 0.0;
    if lk.losInd != 0u && is_o2i == 0u {
        KR        = lk.K;
        los_power = KR / (KR + 1.0);
    }

    // (Diagnostic cir_dbg block removed in the SSBO-pack refactor --
    // generate_cir_kernel needed to lose 4 storage buffers to fit
    // Dawn's 10/stage limit; cir_dbg was diagnostic-only.)

    let zetaBs = cell.antPanelOrientation[2];
    let zetaUt = ut.antPanelOrientation[2];

    // -----------------------------------------------------------------
    // Per-cluster parallelization scaffolding.
    //
    // The original CUDA port wrapped the cluster loop in an `if tid == 0`
    // gate so all of the ray accumulation ran on lane 0 of a 24-thread
    // workgroup -- the other 23 threads were idle, which is why even a
    // few hundred workgroups per dispatch ran into the D3D12 watchdog.
    //
    // Each of the 24 threads now handles one cluster (li.x = c). Tap
    // indices and per-cluster tap counts are link-level state (don't
    // depend on the BS antenna), so we compute them once on thread 0
    // and broadcast via workgroup memory, then re-use them across the
    // BA loop. Sub-cluster tap_count growth (strongest clusters expand
    // into N_SUB_CLUSTER taps) is folded into a prefix-sum so each
    // thread knows where to write in wg_Hlink/wg_tapIdx without
    // collisions or atomics.
    // -----------------------------------------------------------------

    if li.x == 0u {
        var acc = 0u;
        for (var ci = 0u; ci < n_cl; ci++) {
            let is_strong = (ci == cp.strongest2[0] || ci == cp.strongest2[1]);
            let nTaps = select(1u, N_SUB_CLUSTER, is_strong);
            wg_clusterTapOffset[ci] = acc;
            wg_clusterTapCount[ci]  = nTaps;
            acc += nTaps;
            if acc > NMAXTAPS { acc = NMAXTAPS; break; }
        }
        wg_tapCountTotal = acc;
    }
    workgroupBarrier();

    let my_c            = li.x;
    let my_is_cluster   = my_c < n_cl;
    let my_is_strongest = my_is_cluster && (my_c == cp.strongest2[0] || my_c == cp.strongest2[1]);
    let my_tap_off      = select(0u, wg_clusterTapOffset[my_c], my_is_cluster);
    let my_tap_cnt      = select(0u, wg_clusterTapCount[my_c],  my_is_cluster);
    var my_cl_power     = select(0.0, cp.powers[my_c], my_is_cluster);
    if my_is_cluster && lk.losInd != 0u && is_o2i == 0u && my_c == 0u {
        my_cl_power = max(my_cl_power - los_power, 0.0);
    }
    let my_link_packed_base = al.lspReadIdx * PACKED_LINK_STRIDE;
    let my_cl_delay_base    = select(0.0, cp.delays[my_c], my_is_cluster);
    let C_DS                = cir_buf_cmn.C_DS[lsp_idx];

    // Each thread writes its tap indices once (link-level, shared across
    // BS antennas).
    if my_is_cluster && my_tap_off < NMAXTAPS {
        for (var sc = 0u; sc < my_tap_cnt && (my_tap_off + sc) < NMAXTAPS; sc++) {
            var cl_delay = my_cl_delay_base;
            if my_is_strongest {
                if sc == 1u { cl_delay += 1.28 * C_DS; }
                if sc == 2u { cl_delay += 2.56 * C_DS; }
            }
            var tap_idx = 0u;
            if cir_uni_sys.enable_propagation_delay == 1u {
                tap_idx = u32(round((cl_delay * 1e-9 + lk.d3d / 3.0e8 + lk.delta_tau)
                                    * cir_uni_sim.sc_spacing_hz * f32(cir_uni_sim.fft_size)));
            } else {
                tap_idx = u32(round(cl_delay * 1e-9
                                    * cir_uni_sim.sc_spacing_hz * f32(cir_uni_sim.fft_size)));
            }
            wg_tapIdx[my_tap_off + sc] = tap_idx;
        }
    }
    workgroupBarrier();

    let n_ray_f = f32(n_ray);

    // ---- Outer BS antenna loop (serial) ----
    for (var ba = 0u; ba < nCellAnt; ba++) {

        // Reset workgroup H_link in parallel across threads.
        for (var i = li.x; i < NMAXTAPS * MAX_UE_ANT; i += 24u) { wg_Hlink[i] = vec2f(0.0); }
        workgroupBarrier();

        // ---- parallel cluster work: each thread handles one cluster ----
        if my_is_cluster && my_tap_off < NMAXTAPS {
            if my_is_strongest {
                for (var sc = 0u; sc < N_SUB_CLUSTER && (my_tap_off + sc) < NMAXTAPS; sc++) {
                    var sc_power = 0.0;
                    if      sc == 0u { sc_power = sqrt(10.0 / 20.0); }
                    else if sc == 1u { sc_power = sqrt( 6.0 / 20.0); }
                    else             { sc_power = sqrt( 4.0 / 20.0); }

                    let sc_size = cir_buf_cmn.raysInSubClusterSizes[sc];
                    let power   = sqrt(my_cl_power / n_ray_f);
                    let my_tap  = my_tap_off + sc;

                    for (var ri = 0u; ri < sc_size; ri++) {
                        let ri_vec  = ri / 4u;
                        let ri_lane = ri % 4u;
                        var ray_local_idx = 0u;
                        if sc == 0u { ray_local_idx = my_c * n_ray + cir_buf_cmn.raysInSubCluster0[ri_vec][ri_lane]; }
                        else if sc == 1u { ray_local_idx = my_c * n_ray + cir_buf_cmn.raysInSubCluster1[ri_vec][ri_lane]; }
                        else             { ray_local_idx = my_c * n_ray + cir_buf_cmn.raysInSubCluster2[ri_vec][ri_lane]; }

                        let tZOA = cir_packed_in[my_link_packed_base + PACKED_OFF_ZOA + ray_local_idx]
                                   - ut.antPanelOrientation[0];
                        let pAOA = cir_packed_in[my_link_packed_base + PACKED_OFF_AOA + ray_local_idx]
                                   - ut.antPanelOrientation[1];
                        let tZOD = cir_packed_in[my_link_packed_base + PACKED_OFF_ZOD + ray_local_idx]
                                   - cell.antPanelOrientation[0];
                        let pAOD = cir_packed_in[my_link_packed_base + PACKED_OFF_AOD + ray_local_idx]
                                   - cell.antPanelOrientation[1];
                        let xpr  = cir_packed_in[my_link_packed_base + PACKED_OFF_XPR + ray_local_idx];
                        let rph_off = my_link_packed_base + PACKED_OFF_RNDP + ray_local_idx * 4u;

                        for (var ua = 0u; ua < nUtAnt; ua++) {
                            let rc = calc_ray_coeff(
                                utCfg, ua, tZOA, pAOA, zetaUt,
                                bsCfg, ba, tZOD, pAOD, zetaBs,
                                xpr, rph_off, al.lspReadIdx,
                                snap_time, vel, cir_buf_cmn.lambda_0
                            );
                            let hi = ua * NMAXTAPS + my_tap;
                            wg_Hlink[hi] = cadd(wg_Hlink[hi], rc * power * sc_power);
                        }
                    }
                }
            } else {
                let power = sqrt(my_cl_power / n_ray_f);
                let my_tap = my_tap_off;
                for (var r = 0u; r < n_ray; r++) {
                    let ray_local_idx = my_c * n_ray + r;
                    let tZOA = cir_packed_in[my_link_packed_base + PACKED_OFF_ZOA + ray_local_idx]
                               - ut.antPanelOrientation[0];
                    let pAOA = cir_packed_in[my_link_packed_base + PACKED_OFF_AOA + ray_local_idx]
                               - ut.antPanelOrientation[1];
                    let tZOD = cir_packed_in[my_link_packed_base + PACKED_OFF_ZOD + ray_local_idx]
                               - cell.antPanelOrientation[0];
                    let pAOD = cir_packed_in[my_link_packed_base + PACKED_OFF_AOD + ray_local_idx]
                               - cell.antPanelOrientation[1];
                    let xpr  = cir_packed_in[my_link_packed_base + PACKED_OFF_XPR + ray_local_idx];
                    let rph_off = my_link_packed_base + PACKED_OFF_RNDP + ray_local_idx * 4u;

                    for (var ua = 0u; ua < nUtAnt; ua++) {
                        let rc = calc_ray_coeff(
                            utCfg, ua, tZOA, pAOA, zetaUt,
                            bsCfg, ba, tZOD, pAOD, zetaBs,
                            xpr, rph_off, al.lspReadIdx,
                            snap_time, vel, cir_buf_cmn.lambda_0
                        );
                        let hi = ua * NMAXTAPS + my_tap;
                        wg_Hlink[hi] = cadd(wg_Hlink[hi], rc * power);
                    }
                }
            }
        }

        workgroupBarrier();

        // LOS component (added at tap 0). Single-threaded -- the LOS
        // contribution is small (one calc_los_coeff per UA) and we'd
        // need a barrier+broadcast to parallelize cleanly. Thread 0 is
        // already idle while other threads finished their cluster work
        // identically in the barrier above.
        if lk.losInd != 0u && is_o2i == 0u && li.x == 0u {
            let los_scale = sqrt(KR / (KR + 1.0));
            let tZOA = wrap_zenith (lk.theta_LOS_ZOA - ut.antPanelOrientation[0]);
            let pAOA = wrap_azimuth(lk.phi_LOS_AOA   - ut.antPanelOrientation[1]);
            let tZOD = wrap_zenith (lk.theta_LOS_ZOD - cell.antPanelOrientation[0]);
            let pAOD = wrap_azimuth(lk.phi_LOS_AOD   - cell.antPanelOrientation[1]);

            for (var ua = 0u; ua < nUtAnt; ua++) {
                let H_los = calc_los_coeff(
                    utCfg, ua, tZOA, pAOA, zetaUt,
                    bsCfg, ba, tZOD, pAOD, zetaBs,
                    snap_time, vel, cir_buf_cmn.lambda_0, lk.d3d
                );
                let hi = ua * NMAXTAPS; // tap 0
                wg_Hlink[hi] = cadd(H_los * los_scale, wg_Hlink[hi]);
            }
        }

        workgroupBarrier();

        // Path loss scaling: parallel across (ua, tap) slots; each
        // thread owns a strided slice of wg_Hlink (no overlap, no
        // race).
        if cir_uni_sys.disable_pl_shadowing == 0u {
            let path_gain = -(lk.pathloss - lk.SF);
            let ps        = pow(10.0, path_gain / 20.0);
            for (var idx = li.x; idx < NMAXTAPS * MAX_UE_ANT; idx += 24u) {
                wg_Hlink[idx] = wg_Hlink[idx] * ps;
            }
        }

        workgroupBarrier();

        let buf_len_u32 = arrayLength(&cir_buf_packed_out);

        // Write H_link -> cirCoe for this BS antenna (parallel
        // across taps). Each thread writes one tap; taps beyond
        // wg_tapCountTotal are skipped.
        let total_taps = wg_tapCountTotal;
        if li.x < total_taps {
            let ti = li.x;
            for (var ua = 0u; ua < nUtAnt; ua++) {
                let dst_u32 = snap_off_u32
                            + ((ua * nCellAnt + ba) * NMAXTAPS + ti) * 2u;
                if dst_u32 + 1u < buf_len_u32 {
                    let cur = pack_read_vec2f(dst_u32);
                    pack_write_vec2f(dst_u32, cadd(cur, wg_Hlink[ua * NMAXTAPS + ti]));
                }
            }
        }

        // Barrier before the next BA iteration's wg_Hlink reset:
        // without it some threads can race ahead and start zeroing
        // wg_Hlink while sibling threads are still reading from it
        // for the writeback above.
        workgroupBarrier();
    } // end BS antenna loop

    workgroupBarrier();

    // Sparse tap indexing (only thread 0, only snapshot 0). The
    // per-cluster pre-pass above already wrote tap_count_total values
    // into wg_tapIdx (no UINT_MAX sentinels needed). Sort+dedup in
    // place, then write to packed_out cirNormDelay / cirNtaps regions.
    if li.x == 0u && snapshot_idx == 0u {
        let tc = wg_tapCountTotal;

        // Bubble sort wg_tapIdx[0..tc)
        if tc > 1u {
            for (var i = 0u; i < tc - 1u; i++) {
                for (var j = 0u; j < tc - 1u - i; j++) {
                    if wg_tapIdx[j] > wg_tapIdx[j+1u] {
                        let tmp = wg_tapIdx[j]; wg_tapIdx[j] = wg_tapIdx[j+1u]; wg_tapIdx[j+1u] = tmp;
                    }
                }
            }
        }

        // Deduplicate (into packed_out, cirNormDelay region)
        var n_unique = 0u;
        if tc > 0u {
            cir_buf_packed_out[cir_disp.cirNormDelayRegionBase + al.cirNormDelayOffset] = wg_tapIdx[0];
            n_unique = 1u;
            for (var i = 1u; i < tc; i++) {
                if wg_tapIdx[i] != wg_tapIdx[n_unique - 1u] {
                    cir_buf_packed_out[cir_disp.cirNormDelayRegionBase + al.cirNormDelayOffset + n_unique] = wg_tapIdx[i];
                    n_unique++;
                }
            }
        }
        cir_buf_packed_out[cir_disp.cirNtapsRegionBase + al.cirNtapsOffset] = n_unique;
    }
}

// ---------------------------------------------------------------------------
// ================   KERNEL 3: generate_cfr_kernel_mode1   ===================
// Mode 1: CIR -> CFR per PRBG (one thread per PRBG, serial over ant pairs)
// Dispatch: grid(nActiveLinks, nSnapshots), block(N_Prbg, 1, 1)
// ---------------------------------------------------------------------------

var<workgroup> wg_cirDelayUs2Pi : array<f32, 24>;   // NMAXTAPS

@compute @workgroup_size(64, 1, 1)   // N_Prbg must be <= 64; adjust if needed
fn generate_cfr_kernel_mode1(
    @builtin(workgroup_id)       wg : vec3<u32>,
    @builtin(local_invocation_id) li: vec3<u32>
) {
    let active_link_idx = wg.x;
    let batch_idx       = wg.y;
    if active_link_idx >= cfr_disp.nActiveLinks { return; }

    let al  = cfr_buf_activeLink[active_link_idx];
    let cid = al.cid; let uid = al.uid;

    let ut   = cfr_buf_ut[uid];
    let cell = cfr_buf_cell[cid];
    let utCfg  = cfr_buf_antCfg[ut.antPanelIdx];
    let bsCfg  = cfr_buf_antCfg[cell.antPanelIdx];
    let nUtAnt  = utCfg.nAnt;
    let nCellAnt = bsCfg.nAnt;

    let N_Prbg     = cfr_uni_sim.n_prbg;
    let N_sc_Prbg  = u32(ceil(f32(cfr_uni_sim.n_prb * 12u) / f32(N_Prbg)));
    let N_sc_over2 = cfr_uni_sim.fft_size >> 1u;

    let prbg_idx = li.x;

    // Read CIR tap count and build normalised delay (2pi * delay_us) in shared memory
    let cir_ntaps = min(cfr_buf_cirNtaps[al.cirNtapsOffset], NMAXTAPS);
    if (cir_ntaps == 0u || cir_ntaps > 1000u) { return; }  // sanity cap

    if li.x == 0u {
        for (var i = 0u; i < cir_ntaps; i++) {
            let delay_us = f32(cfr_buf_cirNormDelay[al.cirNormDelayOffset + i]) * 1e6
                         / (cfr_uni_sim.sc_spacing_hz * f32(cfr_uni_sim.fft_size));
            wg_cirDelayUs2Pi[i] = TWO_PI * delay_us;
        }
    }
    workgroupBarrier();

    if prbg_idx >= N_Prbg { return; }

    let optional_dim = (cfr_uni_sim.optional_cfr_dim == 1u);

    // Iterate over all antenna pairs
    for (var ua = 0u; ua < nUtAnt; ua++) {
        for (var ba = 0u; ba < nCellAnt; ba++) {

            // CIR source offset for this (batch, ua, ba)
            let cir_base = al.cirCoeOffset
                         + batch_idx * nUtAnt * nCellAnt * NMAXTAPS
                         + (ua * nCellAnt + ba) * NMAXTAPS;

            // CFR destination offset
            var cfr_dst = 0u;
            if optional_dim {
                cfr_dst = al.freqChanPrbgOffset
                        + ((batch_idx * N_Prbg + prbg_idx) * nUtAnt + ua) * nCellAnt + ba;
            } else {
                cfr_dst = al.freqChanPrbgOffset
                        + ((batch_idx * nUtAnt + ua) * nCellAnt + ba) * N_Prbg + prbg_idx;
            }

            // Frequency of first SC in this PRBG (kHz)
            let local_sc = prbg_idx * N_sc_Prbg;
            let freq_khz = f32(i32(local_sc) - i32(N_sc_over2))
                         * cfr_uni_sim.sc_spacing_hz * 1e-3;

            // calCfrbyCir
            var cfr = vec2f(0.0);
            for (var tap = 0u; tap < cir_ntaps; tap++) {
                let delay = wg_cirDelayUs2Pi[tap];
                let phase = -freq_khz * delay * 1e-3;
                if abs(phase) <= 1e6 {
                    let coeff = cfr_buf_cirCoe[cir_base + tap];
                    cfr = cadd(cfr, cmul(coeff, cexp_j(phase)));
                }
            }
            cfr = cfr * cfr_disp.cfr_norm;
            cfr_buf_freqChanPrbg[cfr_dst] = cfr;
        }
    }
}

// ---------------------------------------------------------------------------
// gen_channel_matrix_kernel
//
// Produces the per-link Complex3DVector(uElem, sElem, numOverallCluster) that
// ThreeGppChannelModel::GetNewChannel returns on CPU. The CPU
// GenerateChannelCoefficients (3GPP TR 38.901 Eq 7.5-22 & 7.5-28) does:
//
//   hUsn(u, s, n) = sqrt(P_n / M) * sum over rays m of:
//       polarisation-weighted field response F_uPolU(rayAoa, rayZoa) * conj-Hermitian-style
//                                        x F_sPolS(rayAod, rayZod)
//       * array-steering rxPhase(u, ray)
//       * array-steering txPhase(s, ray)
//
// where for each ray the polarisation-weighted response uses Phi_thetaTheta /
// Phi_thetaPhi / Phi_phiTheta / Phi_phiPhi (4 random phases + xpr factor).
//
// For the two strongest clusters (cluster1st, cluster2nd) the rays split into
// three subclusters that become three output pages. For LOS links cluster 0
// gets an additional Rician term scaled by sqrt(K/(K+1)).
//
// SCAFFOLD STATUS (this commit): kernel is in place with the correct dispatch
// shape and output layout, but the per-cell math is a placeholder. The next
// commit will replace `compute_cell` with the full ray sum, antenna field
// pattern evaluation, and subcluster / LOS handling. Once the math is in,
// the mezzanine override of GetNewChannel will return the cached matrix and
// the CPU GetNewChannel cost (~5 ms/eval, the 84% bottleneck) collapses.
// ---------------------------------------------------------------------------

struct ChanMatDispatch {
    n_active_links     : u32,
    n_overall_cluster  : u32,
    u_size             : u32,
    s_size             : u32,
    n_rays             : u32,
    _pad0              : u32,
    _pad1              : u32,
    _pad2              : u32,
    lambda0            : f32, // c / frequency
    _pad3              : f32,
    _pad4              : f32,
    _pad5              : f32,
}

// Matrix-kernel bindings live in group(0) at numbers 30+ to avoid
// clashing with the LSP kernels' bindings (0..15).
@group(0) @binding(30) var<uniform>             mat_disp        : ChanMatDispatch;
@group(0) @binding(31) var<storage, read>       mat_buf_link    : array<LinkParams>;
@group(0) @binding(32) var<storage, read>       mat_buf_cluster : array<ClusterParams>;
@group(0) @binding(33) var<storage, read>       mat_packed_in   : array<f32>;
@group(0) @binding(34) var<storage, read>       mat_buf_active  : array<ActiveLink>;
@group(0) @binding(35) var<storage, read>       mat_buf_cell    : array<SspCellParam>;
@group(0) @binding(36) var<storage, read>       mat_buf_ut      : array<SspUtParam>;
@group(0) @binding(37) var<storage, read>       mat_buf_antCfg  : array<AntPanelConfig>;
@group(0) @binding(38) var<storage, read>       mat_buf_antTheta: array<f32>;
@group(0) @binding(39) var<storage, read>       mat_buf_antPhi  : array<f32>;
@group(0) @binding(40) var<storage, read_write> mat_buf_out     : array<vec2f>;
// Precomputed per-(link, cluster-ray) field components, written by
// mat_field_precompute_kernel and consumed by gen_channel_matrix_kernel.
// Fields depend only on (ray angles, polarization slant), NOT on the
// element index, so evaluating them inside the per-(u, s) element loop
// re-derived the same 4 values (rx pol0/pol1, tx pol0/pol1) up to
// numElements^2 times per ray. Layout (vec2f = (F_theta, F_phi)):
//   idx = (link * 481 + cr) * 4 + comp
//   cr   : cluster * MAX_RAYS + ray for the 480 rays; 480 = the LOS ray
//   comp : 0/1 = rx field for pol 0/1, 2/3 = tx field for pol 0/1
// Per-(link, cluster-ray) precompute buffer, written by
// mat_field_precompute_kernel and consumed by gen_channel_matrix_kernel. Holds
// BOTH the field-pattern components AND the ray-invariant geometry +
// polarisation that the per-(u, s) element loop previously re-derived (the ray-
// direction unit vectors and the 2x2 polarisation phase matrix depend only on
// the ray, not the element pair, so the inner loop recomputed ~16
// transcendentals per ray up to numElements^2 times). Folding the new data into
// this existing binding keeps the matrix kernel within the device's
// 10-storage-buffer-per-stage limit. Layout per slot (MAT_FIELD_PRE_STRIDE
// vec2f), all vec2f:
//   [0..3]  field: Frx pol0, Frx pol1, Ftx pol0, Ftx pol1 (F_theta, F_phi)
//   [4]     (rRx.x, rRx.y)   [5] (rRx.z, rTx.x)   [6] (rTx.y, rTx.z)
//   [7] t200  [8] t201  [9] t210  [10] t211   (polarisation; LOS slot leaves
//           [7..10] unwritten -- the Rician term uses a fixed [1 0; 0 -1]).
@group(0) @binding(41) var<storage, read_write> mat_field_pre   : array<vec2f>;

const MAT_FIELD_PRE_CR     : u32 = 481u; // 24 clusters x 20 rays + 1 LOS slot
const MAT_FIELD_PRE_LOS    : u32 = 480u;
const MAT_FIELD_PRE_STRIDE : u32 = 11u;  // vec2f per slot (4 field + 7 ray/pol)

// Chunk (e): field-pattern eval. Reads mat_buf_antTheta/Phi. Transforms the GCS
// ray angle into the panel LCS by the FULL TR 38.901 7.1-7/7.1-8 rotation
// (bearing alpha AND downtilt beta, slant 0), looks up the element gain at the
// LCS (theta', phi'), and rotates the field back to the GCS by psi (7.1-15) --
// matching ns-3 UniformPlanarArray::GetElementFieldPattern. The previous code
// used theta'=theta and phi'=phi-alpha (downtilt assumed 0), which mis-looked-up
// the element gain on a downtilted array (~1 dB) and dropped the psi rotation.
// theta/phi/zeta are in degrees.
fn mat_field_components(cfg: AntPanelConfig, theta: f32, phi: f32, zeta: f32) -> vec2f {
    let RAD2DEG = 57.29577951308232;
    let incl = theta * DEG2RAD;
    let azim = (phi - cfg.bearing_deg) * DEG2RAD; // azimuth relative to bearing alpha
    let b  = cfg.downtilt_deg * DEG2RAD;
    let cb = cos(b);  let sb = sin(b);
    let ci = cos(incl); let si = sin(incl);
    let ca = cos(azim); let sa = sin(azim);
    // 7.1-7 / 7.1-8: LCS angles
    let thetaP = acos(clamp(cb * ci + sb * ca * si, -1.0, 1.0));
    let phiP   = atan2(sa * si, cb * si * ca - sb * ci);
    // 7.1-15: polarization rotation angle psi (slant gamma = 0)
    let psi    = atan2(sb * sa, cb * si - sb * ci * ca);

    var ti = i32(round(thetaP * RAD2DEG));
    var pi_ = i32(round(phiP * RAD2DEG));
    if ti < 0 || ti >= 360 {
        ti = ti % 360;
        if ti < 0 { ti += 360; }
    }
    if ti > 180 { ti = 360 - ti; }
    if pi_ < 0 || pi_ > 359 {
        pi_ = pi_ % 360;
        if pi_ < 0 { pi_ += 360; }
    }
    // Combined attenuation clamp per TR 38.901 Table 7.3-1 (A_max = 30 dB).
    // theta and phi tables share one buffer ([theta | phi], phi offsets
    // rebased at upload) so the matrix kernel stays within the device's
    // 10-storage-buffer-per-stage limit.
    let att  = min(-(mat_buf_antTheta[cfg.thetaOffset + u32(ti)] +
                     mat_buf_antTheta[cfg.phiOffset + u32(pi_)]),
                   cfg.aMaxCombined);
    let A_db = -att + select(0.0, cfg.gMax, cfg.antModel == 1u);
    let A_sqrt = pow(10.0, A_db / 20.0);
    let z_rad  = zeta * DEG2RAD;
    // LCS field (F_theta', F_phi'), then rotate to GCS by psi (7.1-11).
    let fThetaP = A_sqrt * cos(z_rad);
    let fPhiP   = A_sqrt * sin(z_rad);
    let cpsi = cos(psi); let spsi = sin(psi);
    return vec2f(cpsi * fThetaP - spsi * fPhiP,
                 spsi * fThetaP + cpsi * fPhiP);
}

// CPU UniformPlanarArray uses a HALF-BASED dual-pol layout: the
// first half of element indices (0..M*N-1) carry polarisation 0,
// the second half (M*N..2*M*N-1) carry polarisation 1. Within each
// half, elements walk columns then rows: elem k -> row=k/N, col=k%N.
// CPU::GetElementLocation returns a 3D position: x=0, y=col*d_h,
// z=row*d_v (for default panel orientation). The downstream array-
// steering phase = 2*pi*(sin*cos*x + sin*sin*y + cos*z), so the
// row direction picks up cos(ZOA) and the col direction picks up
// sin(ZOA)*sin(AOA). Returning a 3D vec3f preserves that -- an
// earlier draft used a vec2f and silently dropped the z component,
// which made the row*d_v contribution use the wrong projection
// angle and collapsed beam coherency on any vertically-extended
// array (8x8 BS at DenseAmimoIntel scale).
fn mat_elem_pos(cfg: AntPanelConfig, elem_idx: u32) -> vec3f {
    let M = cfg.antSize[2];
    let N = cfg.antSize[3];
    let MN = M * N;
    let local = select(elem_idx, elem_idx - MN, elem_idx >= MN);
    let row = local / N;
    let col = local % N;
    // Local (LCS) element position on the y-z plane, like the CPU model's
    // UniformPlanarArray: x'=0, y' = d_h * col, z' = d_v * row.
    let yp = f32(col) * cfg.antSpacing[2];
    let zp = f32(row) * cfg.antSpacing[3];
    // Rotate into the GCS by the FULL TR 38.901 rotation matrix 7.1-4 with
    // x'=0 (bearing alpha AND downtilt beta), matching ns-3
    // UniformPlanarArray::GetElementLocation:
    //   loc.x = -sinA*y' + cosA*sinB*z'
    //   loc.y =  cosA*y' + sinA*sinB*z'
    //   loc.z =  cosB*z'
    // The ray phase term exp(j 2 pi r_hat . d) dots the GCS ray direction
    // with this GCS position. Omitting beta (previously hard-coded 0) placed
    // every non-row-0 element of a downtilted array (e.g. DenseAmimoIntel gNB
    // at 10 deg) with the wrong z projection, diverging from the CPU assembler.
    let a = cfg.bearing_deg * DEG2RAD;
    let b = cfg.downtilt_deg * DEG2RAD;
    let ca = cos(a);
    let sa = sin(a);
    let cb = cos(b);
    let sb = sin(b);
    return vec3f(-sa * yp + ca * sb * zp,
                  ca * yp + sa * sb * zp,
                  cb * zp);
}

fn mat_pol_idx(cfg: AntPanelConfig, elem_idx: u32) -> u32 {
    let M = cfg.antSize[2];
    let N = cfg.antSize[3];
    return select(0u, 1u, elem_idx >= M * N);
}

// 3GPP TR 38.901 Table 7.5-5 subcluster ray groupings (0-indexed).
// Table 7.5-5 numbers rays 1..20; m is 0-indexed (0..19), so subtract 1:
//   subcluster 2 = rays {9,10,11,12,17,18} -> m {8,9,10,11,16,17}
//   subcluster 3 = rays {13,14,15,16}      -> m {12,13,14,15}
//   subcluster 1 = the rest {1..8,19,20}   -> m {0..7,18,19}
// flt: 0=all, 1=sub1, 2=sub2, 3=sub3.
// NB: parameter is `flt` not `filter` -- WGSL reserves `filter` for
// texture sampling and even an unused parameter named `filter` taints
// the surrounding module, breaking unrelated pipelines silently.
fn mat_ray_passes_filter(m: u32, flt: u32) -> bool {
    if flt == 0u { return true; }
    if flt == 2u {
        let a = m >= 8u && m <= 11u;
        let b = m == 16u || m == 17u;
        return a || b;
    }
    if flt == 3u {
        return m >= 12u && m <= 15u;
    }
    if m >= 8u && m <= 17u {
        return false;
    }
    return true;
}

// Max #overall-cluster pages we'll ever write. The CPU mezzanine sizes the
// readback to use the per-link actual count from
// channelParams->m_reducedClusterNumber so unused pages just stay zeroed.
const MAT_MAX_PAGES : u32 = 24u;

// One thread per (link, cluster-ray): evaluate the 4 element field
// components (rx pol0/pol1, tx pol0/pol1) for each ray's angles once,
// instead of once per (u, s) element pair inside gen_channel_matrix_kernel
// (a ~numElements^2-fold redundancy: the field pattern depends on angle
// and polarization only). Slot MAT_FIELD_PRE_LOS holds the LOS-direction
// fields used by the Rician term on page 0.
@compute @workgroup_size(64)
fn mat_field_precompute_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = mat_disp.n_active_links * MAT_FIELD_PRE_CR;
    let tid = gid.x;
    // Dead static reference to mat_buf_out (binding 40): keeps this entry
    // point's auto bind-group layout identical to gen_channel_matrix_kernel's
    // so the host can build both bind groups from the same entry list.
    if tid >= total {
        if total == 0xffffffffu { mat_buf_out[0] = vec2f(0.0, 0.0); }
        return;
    }
    let link_idx = tid / MAT_FIELD_PRE_CR;
    let cr = tid % MAT_FIELD_PRE_CR;

    let al = mat_buf_active[link_idx];
    let lk = mat_buf_link[al.lspReadIdx];
    let cp = mat_buf_cluster[al.lspReadIdx];
    let cell = mat_buf_cell[al.cid];
    let ut   = mat_buf_ut[al.uid];
    let bsCfg = mat_buf_antCfg[cell.antPanelIdx];
    let utCfg = mat_buf_antCfg[ut.antPanelIdx];

    var tZOA: f32;
    var pAOA: f32;
    var tZOD: f32;
    var pAOD: f32;
    if cr == MAT_FIELD_PRE_LOS {
        tZOA = lk.theta_LOS_ZOA;
        pAOA = lk.phi_LOS_AOA;
        tZOD = lk.theta_LOS_ZOD;
        pAOD = lk.phi_LOS_AOD;
    } else {
        let cluster = cr / MAX_RAYS;
        if cluster >= cp.nCluster { return; } // unused slots stay stale; never read
        let link_base = al.lspReadIdx * PACKED_LINK_STRIDE;
        tZOA = mat_packed_in[link_base + PACKED_OFF_ZOA + cr];
        pAOA = mat_packed_in[link_base + PACKED_OFF_AOA + cr];
        tZOD = mat_packed_in[link_base + PACKED_OFF_ZOD + cr];
        pAOD = mat_packed_in[link_base + PACKED_OFF_AOD + cr];
    }

    let base = (link_idx * MAT_FIELD_PRE_CR + cr) * MAT_FIELD_PRE_STRIDE;
    mat_field_pre[base + 0u] = mat_field_components(utCfg, tZOA, pAOA, utCfg.antPolarAngles[0]);
    mat_field_pre[base + 1u] = mat_field_components(utCfg, tZOA, pAOA, utCfg.antPolarAngles[1]);
    mat_field_pre[base + 2u] = mat_field_components(bsCfg, tZOD, pAOD, bsCfg.antPolarAngles[0]);
    mat_field_pre[base + 3u] = mat_field_components(bsCfg, tZOD, pAOD, bsCfg.antPolarAngles[1]);

    // Ray-invariant geometry, hoisted out of the per-element ray loop in
    // gen_channel_matrix_kernel. Packed into slots [4..6] (see binding comment).
    let tZOA_r = tZOA * DEG2RAD;
    let pAOA_r = pAOA * DEG2RAD;
    let tZOD_r = tZOD * DEG2RAD;
    let pAOD_r = pAOD * DEG2RAD;
    let rRx = vec3f(sin(tZOA_r)*cos(pAOA_r), sin(tZOA_r)*sin(pAOA_r), cos(tZOA_r));
    let rTx = vec3f(sin(tZOD_r)*cos(pAOD_r), sin(tZOD_r)*sin(pAOD_r), cos(tZOD_r));
    mat_field_pre[base + 4u] = vec2f(rRx.x, rRx.y);
    mat_field_pre[base + 5u] = vec2f(rRx.z, rTx.x);
    mat_field_pre[base + 6u] = vec2f(rTx.y, rTx.z);
    if cr != MAT_FIELD_PRE_LOS {
        // cr indexes a real cluster-ray here (= ray_local), so the packed
        // XPR / random-phase tables are valid. The LOS slot has no per-ray
        // polarisation (the Rician term uses a fixed [1 0; 0 -1]), so [7..10]
        // stay unwritten there and are never read by the LOS branch.
        let pol_link_base = al.lspReadIdx * PACKED_LINK_STRIDE;
        let xpr  = mat_packed_in[pol_link_base + PACKED_OFF_XPR + cr];
        let rph_off = pol_link_base + PACKED_OFF_RNDP + cr * 4u;
        let sqrt_kappa = sqrt(max(xpr, 1e-10));
        let ph0 = mat_packed_in[rph_off    ] * DEG2RAD;
        let ph1 = mat_packed_in[rph_off + 1u] * DEG2RAD;
        let ph2 = mat_packed_in[rph_off + 2u] * DEG2RAD;
        let ph3 = mat_packed_in[rph_off + 3u] * DEG2RAD;
        mat_field_pre[base + 7u]  = cexp_j(ph0);
        mat_field_pre[base + 8u]  = vec2f(cos(ph1)/sqrt_kappa, sin(ph1)/sqrt_kappa);
        mat_field_pre[base + 9u]  = vec2f(cos(ph2)/sqrt_kappa, sin(ph2)/sqrt_kappa);
        mat_field_pre[base + 10u] = cexp_j(ph3);
    }
}

@compute @workgroup_size(64, 1, 1)
fn gen_channel_matrix_kernel(
    @builtin(workgroup_id)       wg : vec3<u32>,
    @builtin(local_invocation_id) li : vec3<u32>
) {
    let link_idx = wg.x;
    let page_idx = wg.y;
    let us_idx   = wg.z * 64u + li.x;

    if link_idx >= mat_disp.n_active_links {
        // Dead static references to mat_buf_antTheta (38) and mat_packed_in
        // (33): both are now consumed only by mat_field_precompute_kernel (the
        // field tables and, since the ray-term precompute, the packed ray
        // angles / XPR / phases), but keeping them in THIS entry point's auto
        // layout lets the host build both kernels' bind groups from the same
        // 11-entry list. (Without the mat_packed_in ref the matrix kernel's
        // layout drops binding 33 -> "11 entries vs 10 expected" at bind time.)
        if mat_disp.n_active_links == 0xffffffffu {
            mat_buf_out[0].x = mat_buf_antTheta[0] + mat_packed_in[0];
        }
        return;
    }
    if page_idx >= mat_disp.n_overall_cluster { return; }
    if us_idx   >= mat_disp.u_size * mat_disp.s_size { return; }

    let u_idx = us_idx / mat_disp.s_size;
    let s_idx = us_idx % mat_disp.s_size;

    let al = mat_buf_active[link_idx];
    let lk = mat_buf_link[al.lspReadIdx];
    let cp = mat_buf_cluster[al.lspReadIdx];

    // -- Per-link page bounds: skip work for output pages past the link's
    // actual numOverallCluster (n_red + 2|4 depending on whether the two
    // strongest cluster indices differ).
    let n_red = cp.nCluster;
    let n_overall = select(n_red + 2u, n_red + 4u,
                            cp.strongest2[0] != cp.strongest2[1]);
    if page_idx >= n_overall {
        // Still need to write the unused slot so the CPU sees a
        // deterministic value (column-major (u,s,n) within per-link slab).
        let per_page = mat_disp.u_size * mat_disp.s_size;
        let per_link = per_page * MAT_MAX_PAGES;
        let out_idx = link_idx * per_link + page_idx * per_page
                    + s_idx * mat_disp.u_size + u_idx;
        mat_buf_out[out_idx] = vec2f(0.0, 0.0);
        return;
    }

    let cell = mat_buf_cell[al.cid];
    let ut   = mat_buf_ut[al.uid];
    let bsCfg = mat_buf_antCfg[cell.antPanelIdx];
    let utCfg = mat_buf_antCfg[ut.antPanelIdx];

    // Map output page -> (input_cluster, ray_filter).
    let c1 = cp.strongest2[0];
    let c2 = cp.strongest2[1];
    let minStr = min(c1, c2);
    let maxStr = max(c1, c2);
    var src_cluster: u32 = 0u;
    var ray_flt: u32 = 0u;
    if page_idx < n_red {
        src_cluster = page_idx;
        ray_flt = select(0u, 1u, page_idx == c1 || page_idx == c2);
    } else if page_idx == n_red {
        src_cluster = minStr; ray_flt = 2u;
    } else if page_idx == n_red + 1u {
        src_cluster = minStr; ray_flt = 3u;
    } else if page_idx == n_red + 2u {
        src_cluster = maxStr; ray_flt = 2u;
    } else {
        src_cluster = maxStr; ray_flt = 3u;
    }

    let d_rx = mat_elem_pos(utCfg, u_idx);
    let d_tx = mat_elem_pos(bsCfg, s_idx);
    let polU = mat_pol_idx(utCfg, u_idx);
    let polS = mat_pol_idx(bsCfg, s_idx);
    let zetaUt = 0.0;
    let zetaBs = 0.0;

    let n_rays = mat_disp.n_rays;
    let cluster_scale = sqrt(cp.powers[src_cluster] / f32(n_rays));

    let ray_local_base = src_cluster * MAX_RAYS;

    var rays_re = 0.0;
    var rays_im = 0.0;
    for (var m = 0u; m < n_rays; m++) {
        if !mat_ray_passes_filter(m, ray_flt) { continue; }
        let ray_local = ray_local_base + m;

        // Field components + ray-invariant geometry/polarisation precomputed
        // once per (link, ray) by mat_field_precompute_kernel; identical for
        // every (u, s) pair. Only the per-element steering (term4/term5) is
        // left to compute here.
        let fp_base = (link_idx * MAT_FIELD_PRE_CR + ray_local) * MAT_FIELD_PRE_STRIDE;
        let Frx = mat_field_pre[fp_base + polU];
        let Ftx = mat_field_pre[fp_base + 2u + polS];
        let g0 = mat_field_pre[fp_base + 4u];
        let g1 = mat_field_pre[fp_base + 5u];
        let g2 = mat_field_pre[fp_base + 6u];
        let rRx = vec3f(g0.x, g0.y, g1.x);
        let rTx = vec3f(g1.y, g2.x, g2.y);
        let t200 = mat_field_pre[fp_base + 7u];
        let t201 = mat_field_pre[fp_base + 8u];
        let t210 = mat_field_pre[fp_base + 9u];
        let t211 = mat_field_pre[fp_base + 10u];

        let dot_rx = dot(rRx, d_rx);
        let dot_tx = dot(rTx, d_tx);
        let term4 = cexp_j(TWO_PI * dot_rx);
        let term5 = cexp_j(TWO_PI * dot_tx);

        // mat_field_components returns vec2f(F_theta, F_phi) (see
        // its comment). 3GPP TR 38.901 Eq 7.5-22 pairs ph0..ph3
        // with (Theta*Theta, Theta*Phi, Phi*Theta, Phi*Phi):
        //   ray = ph0 * F_rxTheta * F_txTheta
        //       + ph1 * F_rxTheta * F_txPhi    [sqrt(1/k) in ph1]
        //       + ph2 * F_rxPhi   * F_txTheta  [sqrt(1/k) in ph2]
        //       + ph3 * F_rxPhi   * F_txPhi
        // Since Frx.x = F_theta and Frx.y = F_phi, t1_0 is F_theta
        // and t1_1 is F_phi -- pairings (i, j) -> (theta, phi)
        // basis come out as in calc_ray_coeff.
        let t1_0 = vec2f(Frx.x, 0.0);
        let t1_1 = vec2f(Frx.y, 0.0);
        let t3_0 = vec2f(Ftx.x, 0.0);
        let t3_1 = vec2f(Ftx.y, 0.0);

        var ray = vec2f(0.0);
        ray = cadd(ray, cmul(cmul(cmul(cmul(t1_0, t200), t3_0), term4), term5));
        ray = cadd(ray, cmul(cmul(cmul(cmul(t1_0, t201), t3_1), term4), term5));
        ray = cadd(ray, cmul(cmul(cmul(cmul(t1_1, t210), t3_0), term4), term5));
        ray = cadd(ray, cmul(cmul(cmul(cmul(t1_1, t211), t3_1), term4), term5));

        rays_re += ray.x;
        rays_im += ray.y;
    }
    var cell_val = vec2f(rays_re * cluster_scale, rays_im * cluster_scale);

    // -- LOS Rician term (3GPP TR 38.901 Eq 7.5-29/30) ---------------
    // For LOS links every page is scaled by atten1 = sqrt(1/(K+1));
    // page 0 additionally gets sqrt(K/(K+1)) * LOS_ray. lk.K is in
    // linear units (cal_link_param_kernel converted from dB before
    // writing LinkParams).
    if lk.losInd != 0u {
        let k_lin = lk.K; // 0 on O2I links: no LOS term
        let atten1 = sqrt(1.0 / (k_lin + 1.0));
        let attenK = sqrt(k_lin / (k_lin + 1.0));
        cell_val = cell_val * atten1;
        if page_idx == 0u && mat_disp.lambda0 > 0.0 {
            // LOS-direction fields + ray vectors from the precompute LOS slot
            // (same for all (u, s) pairs of a link, per polarization).
            let fp_los = (link_idx * MAT_FIELD_PRE_CR + MAT_FIELD_PRE_LOS) * MAT_FIELD_PRE_STRIDE;
            let Frx = mat_field_pre[fp_los + polU];
            let Ftx = mat_field_pre[fp_los + 2u + polS];
            let g0 = mat_field_pre[fp_los + 4u];
            let g1 = mat_field_pre[fp_los + 5u];
            let g2 = mat_field_pre[fp_los + 6u];
            let rRx = vec3f(g0.x, g0.y, g1.x);
            let rTx = vec3f(g1.y, g2.x, g2.y);
            let dot_rx = dot(rRx, d_rx);
            let dot_tx = dot(rTx, d_tx);
            let term4 = cexp_j(TWO_PI * dot_rx);
            let term5 = cexp_j(TWO_PI * dot_tx);
            // [1 0; 0 -1] polarisation matrix (3GPP Eq 7.5-29) collapses
            // to F_uTheta * F_sTheta - F_uPhi * F_sPhi.
            let pol_combo = vec2f(Frx.x * Ftx.x - Frx.y * Ftx.y, 0.0);
            let term7 = cexp_cyc(-lk.d3d / mat_disp.lambda0);
            let los_ray = cmul(cmul(cmul(pol_combo, term7), term4), term5);
            cell_val = cell_val + attenK * los_ray;
        }
    }

    // Column-major (u, s, n) inside per-link block.
    let per_page = mat_disp.u_size * mat_disp.s_size;
    let per_link = per_page * MAT_MAX_PAGES;
    let out_idx  = link_idx * per_link
                 + page_idx * per_page
                 + s_idx    * mat_disp.u_size
                 + u_idx;
    mat_buf_out[out_idx] = cell_val;
}

// ---------------------------------------------------------------------------
// gen_long_term_kernel
//
// Replaces the CPU CalcLongTerm matrix-multiply that PRX::GetLongTerm runs
// every per-link DoCalcRxPowerSpectralDensity call. For each (link, sPort,
// uPort, cluster), reduce the channel matrix along the per-port element
// block by the (sW, uW) beam weights:
//
//   longTerm[u, s, c] = sum_t sW[t] * sum_r uW[r] * H[startU+r, startS+t, c]
//
// where (startU, startS) come from ArrayIndexFromPortIndex(uPort, 0) and
// the inner indices walk with the sub-array partition stride (sIncVal /
// uIncVal hop at every elemsPerPort-th step, mirroring the CPU loop).
//
// Bindings live at 50+ to stay clear of the LSP kernels (0..15) and the
// matrix kernel (30..40).
// ---------------------------------------------------------------------------

struct LongTermDispatch {
    n_active_links     : u32,
    u_size             : u32,  // numRows of channel matrix (= total UE elements)
    s_size             : u32,  // numCols of channel matrix (= total BS elements)
    n_pages            : u32,  // = MAT_MAX_PAGES
    s_ports            : u32,
    u_ports            : u32,
    s_port_elems       : u32,  // sAnt->GetNumElemsPerPort()
    u_port_elems       : u32,  // uAnt->GetNumElemsPerPort()
    s_elems_per_port   : u32,  // sAnt->GetHElemsPerPort() (0 -> no hop)
    u_elems_per_port   : u32,  // uAnt->GetHElemsPerPort()
    s_inc_val          : u32,  // sAnt->GetNumColumns() - sElemsPerPort
    u_inc_val          : u32,  // uAnt->GetNumColumns() - uElemsPerPort
}

@group(0) @binding(50) var<uniform>             lt_disp     : LongTermDispatch;
// lt_chan_in is the same backing buffer as mat_buf_out -- the channel
// matrix that gen_channel_matrix_kernel just produced.
@group(0) @binding(51) var<storage, read>       lt_chan_in  : array<vec2f>;
@group(0) @binding(52) var<storage, read>       lt_s_w      : array<vec2f>;  // per-link [s_port_elems]
@group(0) @binding(53) var<storage, read>       lt_u_w      : array<vec2f>;  // per-link [u_port_elems]
@group(0) @binding(54) var<storage, read>       lt_start_s  : array<u32>;    // [s_ports]
@group(0) @binding(55) var<storage, read>       lt_start_u  : array<u32>;    // [u_ports]
@group(0) @binding(56) var<storage, read_write> lt_out      : array<vec2f>;  // per-link [u_ports*s_ports*n_pages]

@compute @workgroup_size(64)
fn gen_long_term_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let per_link_lt = lt_disp.u_ports * lt_disp.s_ports * lt_disp.n_pages;
    let total = lt_disp.n_active_links * per_link_lt;
    if (tid >= total) { return; }

    let link_idx = tid / per_link_lt;
    let in_link  = tid % per_link_lt;
    let ports_per_page = lt_disp.u_ports * lt_disp.s_ports;
    let c_index = in_link / ports_per_page;
    let pp      = in_link % ports_per_page;
    // Output column-major (u, s, c) -> u + uPorts*s + uPorts*sPorts*c
    let u_port = pp % lt_disp.u_ports;
    let s_port = pp / lt_disp.u_ports;

    let per_link_mat = lt_disp.u_size * lt_disp.s_size * lt_disp.n_pages;
    let page_base = link_idx * per_link_mat + c_index * lt_disp.u_size * lt_disp.s_size;
    let s_w_base = link_idx * lt_disp.s_port_elems;
    let u_w_base = link_idx * lt_disp.u_port_elems;
    let start_s = lt_start_s[s_port];
    let start_u = lt_start_u[u_port];

    let s_need_hop = lt_disp.s_elems_per_port > 0u;
    let u_need_hop = lt_disp.u_elems_per_port > 0u;

    var tx_sum = vec2f(0.0, 0.0);
    var s_index = start_s;
    for (var t_index: u32 = 0u; t_index < lt_disp.s_port_elems; t_index = t_index + 1u) {
        var rx_sum = vec2f(0.0, 0.0);
        var u_index = start_u;
        for (var r_index: u32 = 0u; r_index < lt_disp.u_port_elems; r_index = r_index + 1u) {
            let cell = page_base + u_index + lt_disp.u_size * s_index;
            let h = lt_chan_in[cell];
            let uw = lt_u_w[u_w_base + r_index];
            // uw * h: the receive weights apply unconjugated, as on the transmit side
            rx_sum = rx_sum + vec2f(uw.x * h.x - uw.y * h.y,
                                    uw.x * h.y + uw.y * h.x);
            u_index = u_index + 1u;
            if (u_need_hop && (r_index % lt_disp.u_elems_per_port == lt_disp.u_elems_per_port - 1u)) {
                u_index = u_index + lt_disp.u_inc_val;
            }
        }
        let sw = lt_s_w[s_w_base + t_index];
        // sw * rx_sum
        tx_sum = tx_sum + vec2f(sw.x * rx_sum.x - sw.y * rx_sum.y,
                                sw.x * rx_sum.y + sw.y * rx_sum.x);
        s_index = s_index + 1u;
        if (s_need_hop && (t_index % lt_disp.s_elems_per_port == lt_disp.s_elems_per_port - 1u)) {
            s_index = s_index + lt_disp.s_inc_val;
        }
    }

    let out_idx = link_idx * per_link_lt
                + c_index * ports_per_page
                + s_port * lt_disp.u_ports
                + u_port;
    lt_out[out_idx] = tx_sum;
}

// ---------------------------------------------------------------------------
// gen_spec_chan_kernel
//
// Replaces PRX::GenSpectrumChannelMatrix's per-cluster outer-product
// contraction. For each output cell (rx, tx, rb), reduce the longTerm
// (already on GPU, output of gen_long_term_kernel) by delayT[c, rb]
// (doppler * delaySincos, packed on CPU because both factors vary per
// eval), then scale by sqrt(inPsd[rb]).
//
//   chanSpct[rx, tx, rb] = sqrt(vit[rb]) * sum_c longTerm[rx, tx, c]
//                                              * delayT[c, rb]
//
// longTerm in mezzanine cache has shape (u_ports = UE_ports, s_ports =
// BS_ports, n_pages). For !isReverse the mapping is (u=rx, s=tx); for
// isReverse it's (u=tx, s=rx). The transpose is folded into the index
// computation.
//
// Bindings live at 60+ to stay clear of the LSP kernels (0..15), the
// matrix kernel (30..40), and the long-term kernel (50..56).
// ---------------------------------------------------------------------------

struct SpecChanDispatch {
    n_clusters       : u32,
    n_rb             : u32,
    n_rx_ports       : u32,
    n_tx_ports       : u32,
    is_reverse       : u32,  // 0 or 1
    link_idx         : u32,  // which per-link slab in spec_long_term
    lt_u_ports       : u32,  // longTerm u-dim (UE ports in mezzanine convention)
    lt_s_ports       : u32,  // longTerm s-dim (BS ports)
    lt_n_pages       : u32,  // longTerm per-link page count (kMatMaxPages)
    _pad0            : u32,
    _pad1            : u32,
    _pad2            : u32,
}

@group(0) @binding(60) var<uniform>             spec_disp      : SpecChanDispatch;
@group(0) @binding(61) var<storage, read>       spec_long_term : array<vec2f>;
@group(0) @binding(62) var<storage, read>       spec_delay_t   : array<vec2f>;  // [n_clusters * n_rb]
@group(0) @binding(63) var<storage, read>       spec_sqrt_vit  : array<f32>;     // [n_rb]
@group(0) @binding(64) var<storage, read_write> spec_chan_out  : array<vec2f>;   // [n_rx_ports * n_tx_ports * n_rb]

@compute @workgroup_size(64)
fn gen_spec_chan_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let per_page = spec_disp.n_rx_ports * spec_disp.n_tx_ports;
    let total = per_page * spec_disp.n_rb;
    if (tid >= total) { return; }

    // chanSpct column-major: (rx, tx, rb) at rx + n_rx_ports*tx + per_page*rb.
    let rb = tid / per_page;
    let pp = tid % per_page;
    let rx = pp % spec_disp.n_rx_ports;
    let tx = pp / spec_disp.n_rx_ports;

    let lt_per_page = spec_disp.lt_u_ports * spec_disp.lt_s_ports;
    let per_link_lt = lt_per_page * spec_disp.lt_n_pages;
    let lt_base = spec_disp.link_idx * per_link_lt;

    // For !isReverse: longTerm shape (rxPorts, txPorts, c) -> u=rx, s=tx.
    // For isReverse: longTerm was generated in opposite direction; PRX::GenSpec
    // transposes it so (u, s) maps to (tx, rx) at the read side.
    var u_idx: u32;
    var s_idx: u32;
    if (spec_disp.is_reverse == 1u) {
        u_idx = tx;
        s_idx = rx;
    } else {
        u_idx = rx;
        s_idx = tx;
    }

    var acc = vec2f(0.0, 0.0);
    for (var c: u32 = 0u; c < spec_disp.n_clusters; c = c + 1u) {
        let lt_idx = lt_base + c * lt_per_page + s_idx * spec_disp.lt_u_ports + u_idx;
        let lt = spec_long_term[lt_idx];
        let dt = spec_delay_t[c * spec_disp.n_rb + rb];
        // chanSpct += longTerm[u,s,c] * delayT[c, rb]
        acc = acc + vec2f(lt.x * dt.x - lt.y * dt.y,
                          lt.x * dt.y + lt.y * dt.x);
    }
    let s = spec_sqrt_vit[rb];
    acc = vec2f(acc.x * s, acc.y * s);
    let out_idx = rb * per_page + tx * spec_disp.n_rx_ports + rx;
    spec_chan_out[out_idx] = acc;
}

// ---------------------------------------------------------------------------
// gen_spec_batch_kernel
//
// Per-tick batched version of gen_spec_chan_kernel. Processes ALL active
// links in a single dispatch and writes the *unscaled* per-link chanSpct
// (i.e. without the sqrt(PSD[rb]) factor). The per-eval hook then just
// does a hash-keyed lookup + the cheap per-PRB sqrt scale on CPU --
// amortising the GPU dispatch + readback over hundreds of evals.
//
// Inputs in addition to gen_spec_chan_kernel:
//   - sb_delays   [n_links * n_clusters] f32 cluster delays
//   - sb_doppler  [n_links * n_clusters] vec2f doppler factor (CPU-computed
//                 from snapshotted angles + speeds + Simulator::Now())
//   - sb_rb_freqs [n_rb] f32 subband centre frequencies (captured from
//                 inPsd on the first eval, then re-uploaded each tick)
// Outputs:
//   - sb_chan_out [n_links * (n_rx*n_tx*n_rb)] vec2f
//                 chanSpct_unscaled (rx, tx, rb) column-major per link
//
// delaySincos is computed inside the kernel as exp(-j*2*pi*fc*tau)
// rather than uploaded from CPU. f32 precision over the typical 3GPP
// delay range (~ns to ~us) at mid-band frequencies stays well under
// the few-percent margin that PSD aggregate equivalence requires.
//
// Bindings @group(0) at 70..75 to stay clear of the per-eval GenSpec
// kernel (60..64) and the long-term kernel (50..56).
// ---------------------------------------------------------------------------

struct SpecBatchDispatch {
    n_links            : u32,
    n_clusters         : u32,
    n_rb               : u32,
    n_rx_ports         : u32,
    n_tx_ports         : u32,
    lt_u_ports         : u32,
    lt_s_ports         : u32,
    lt_n_pages         : u32,
    out_offset         : u32,   // flat float offset into rb_pow_out for this slot
    out_offset_rev     : u32,   // flat float offset for the reverse-orientation power
    // Beam variants packed into sb_long_term / h_out / rb_pow_out. The beam
    // enters the contraction ONLY through longTerm (no rb index), so dt_priv
    // below -- two transcendentals per cluster -- is shared across all beams
    // and an extra beam costs one complex MAC per cluster.
    n_beams            : u32,
    beam_lt_stride     : u32,   // COMPLEX stride between longTerm slabs
    beam_h_stride      : u32,   // COMPLEX stride between h_out sections
    beam_pow_stride    : u32,   // FLOAT stride between rb_pow_out sections
}

@group(0) @binding(70) var<uniform>             sb_disp      : SpecBatchDispatch;
@group(0) @binding(71) var<storage, read>       sb_long_term : array<vec2f>;
@group(0) @binding(72) var<storage, read>       sb_doppler   : array<vec2f>;
@group(0) @binding(73) var<storage, read>       sb_delays    : array<f32>;
@group(0) @binding(74) var<storage, read>       sb_rb_freqs  : array<f32>;
@group(0) @binding(75) var<storage, read_write> sb_chan_out  : array<vec2f>;

const SB_NEG_TWO_PI: f32 = -6.28318530717958647692;

@compute @workgroup_size(64)
fn gen_spec_batch_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    // 2D dispatch: x covers (rx, tx, rb) within a link, y = link index.
    // Each link needs ceil(n_rx * n_tx * n_rb / 64) workgroups in x.
    let link_idx = gid.y;
    if (link_idx >= sb_disp.n_links) { return; }
    let in_link = gid.x;
    let per_page = sb_disp.n_rx_ports * sb_disp.n_tx_ports;
    let per_link_out = per_page * sb_disp.n_rb;
    if (in_link >= per_link_out) { return; }
    let rb = in_link / per_page;
    let pp = in_link % per_page;
    let rx = pp % sb_disp.n_rx_ports;
    let tx = pp / sb_disp.n_rx_ports;

    let lt_per_page = sb_disp.lt_u_ports * sb_disp.lt_s_ports;
    let per_link_lt = lt_per_page * sb_disp.lt_n_pages;
    let lt_base = link_idx * per_link_lt;

    let dop_base = link_idx * sb_disp.n_clusters;
    let del_base = link_idx * sb_disp.n_clusters;

    let fc = sb_rb_freqs[rb];

    // Non-reverse direction only -- the mezzanine path always generates
    // channelMatrix in the BS->UE direction so for downlink evals
    // (a=BS, b=UE) isReverse=false and (u, s) maps to (rx, tx). Uplink
    // (isReverse=true) currently isn't covered by this batched path
    // and the caller falls back to CPU GenSpec.
    var acc = vec2f(0.0, 0.0);
    for (var c: u32 = 0u; c < sb_disp.n_clusters; c = c + 1u) {
        // delaySincos[c, rb] = exp(-j * 2*pi * fc * delay[c])
        let theta = SB_NEG_TWO_PI * fc * sb_delays[del_base + c];
        let ds = vec2f(cos(theta), sin(theta));
        let dop = sb_doppler[dop_base + c];
        // delayT = doppler * delaySincos
        let dt = vec2f(dop.x * ds.x - dop.y * ds.y,
                       dop.x * ds.y + dop.y * ds.x);
        // longTerm[u=rx, s=tx, c]
        let lt_idx = lt_base + c * lt_per_page + tx * sb_disp.lt_u_ports + rx;
        let lt = sb_long_term[lt_idx];
        acc = acc + vec2f(lt.x * dt.x - lt.y * dt.y,
                          lt.x * dt.y + lt.y * dt.x);
    }
    // NOTE: NOT scaled by sqrt(PSD[rb]) -- that happens per eval on CPU.
    let out_idx = link_idx * per_link_out + rb * per_page
                + tx * sb_disp.n_rx_ports + rx;
    sb_chan_out[out_idx] = acc;
}

// ---------------------------------------------------------------------------
// reduce_spec_batch_kernel
//
// Reduces the per-tick chanSpct_unscaled (produced by gen_spec_batch_kernel)
// to a scalar no-precoding power per (link, rb), the transmit ports adding
// without a common phase:
//
//   pow[link, rb] = sum_rx sum_tx |chanSpct_unscaled[link, rx, tx, rb]|^2
//
// This matches the no-precoding formula in PRX::CBG::PsdReduction:
//   psd[rb] = (1 / numTx) * inPsd[rb] * pow[link, rb]
//
// Reading back only this float32 buffer (1900 * 273 * 4 B = 2.1 MB) instead
// of the full chanSpct_unscaled (4+ GB) eliminates the dominant readback cost
// per UpdateChannel call.
//
// Bindings reuse sb_chan_out from gen_spec_batch (binding 75), plus new
// uniforms at 76 and output at 77.
// ---------------------------------------------------------------------------

struct ReduceBatchDispatch {
    n_links    : u32,
    n_rx_ports : u32,
    n_tx_ports : u32,
    n_rb       : u32,
}

@group(0) @binding(76) var<uniform>             rb_disp    : ReduceBatchDispatch;
@group(0) @binding(77) var<storage, read_write> rb_pow_out : array<f32>;

@compute @workgroup_size(64)
fn reduce_spec_batch_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    // 1D dispatch: one thread per (link, rb) output element.
    // Groups = ceil(n_links * n_rb / 64).
    let total    = rb_disp.n_links * rb_disp.n_rb;
    let tid      = gid.x;
    if (tid >= total) { return; }
    let link_idx = tid / rb_disp.n_rb;
    let rb       = tid % rb_disp.n_rb;

    // sb_chan_out layout: [link * per_link + rb * per_page + tx * n_rx + rx]
    let per_page = rb_disp.n_rx_ports * rb_disp.n_tx_ports;
    let per_link = per_page * rb_disp.n_rb;
    let base     = link_idx * per_link + rb * per_page;

    // pow[link, rb] = sum_rx sum_tx |H_unscaled[link, rx, tx, rb]|^2
    var pow_acc: f32 = 0.0;
    for (var i: u32 = 0u; i < per_page; i = i + 1u) {
        let v = sb_chan_out[base + i];
        pow_acc = pow_acc + dot(v, v);
    }
    rb_pow_out[link_idx * rb_disp.n_rb + rb] = pow_acc;
}

// ---------------------------------------------------------------------------
// gen_spec_pow_kernel
//
// Fused outer-product + no-precoding power reduction.
// Computes rb_pow_out[link, rb] = sum_rx sum_tx |H_unscaled[rx,tx,rb]|^2
// where H_unscaled[rx,tx,rb] = sum_c longTerm[c,rx,tx] * delayT[c,rb]
// WITHOUT materializing the full (n_links * n_rx * n_tx * n_rb) chanSpct.
//
// Avoids the 4+ GB intermediate buffer that would not fit in GPU VRAM and
// would force PCIe readback instead of on-chip accumulation.
//
// Bindings: reuses sb_disp (70), sb_long_term (71), sb_doppler (72),
//           sb_delays (73), sb_rb_freqs (74) from gen_spec_batch_kernel,
//           and rb_pow_out (77) from reduce_spec_batch_kernel.
//           Does NOT use sb_chan_out (75) or rb_disp (76).
//
// Dispatch: 1D, ceil(n_links * n_rb / 64) workgroups, one thread per (link, rb).
// ---------------------------------------------------------------------------
// Per-port complex output of gen_spec_pow_kernel:
//   h_out[out_offset + (link*n_rb + rb)*rxtx + tx*n_rx + rx]
//     = H[rx,tx,rb] = sum_c longTerm[c,rx,tx] * dt[c,rb]
// (out_offset is in COMPLEX elements and already includes the slot section.)
// The host caches these matrices and serves PRX evals with the full phased
// per-port channel, so NrInterference computes the same MIMO interference
// covariance as the CPU path (a scalar power cache loses the port phase
// structure and skewed SINR by 16-19 dB while RSRP still matched).
@group(0) @binding(78) var<storage, read_write> h_out : array<vec2f>;

@compute @workgroup_size(64)
fn gen_spec_pow_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total    = sb_disp.n_links * sb_disp.n_rb;
    let tid      = gid.x;
    if (tid >= total) { return; }
    let link_idx = tid / sb_disp.n_rb;
    let rb       = tid % sb_disp.n_rb;

    let lt_per_page = sb_disp.lt_u_ports * sb_disp.lt_s_ports;
    let per_link_lt = lt_per_page * sb_disp.lt_n_pages;
    let lt_base     = link_idx * per_link_lt;
    let dop_base    = link_idx * sb_disp.n_clusters;
    let del_base    = link_idx * sb_disp.n_clusters;

    let fc = sb_rb_freqs[rb];

    // Precompute dt[c] = doppler[c] * delay_phase[c] once per thread
    // (registers; n_clusters <= 24).
    var dt_priv: array<vec2f, 24u>;
    for (var c: u32 = 0u; c < sb_disp.n_clusters; c = c + 1u) {
        let theta  = SB_NEG_TWO_PI * fc * sb_delays[del_base + c];
        let ds     = vec2f(cos(theta), sin(theta));
        let dop    = sb_doppler[dop_base + c];
        dt_priv[c] = vec2f(dop.x * ds.x - dop.y * ds.y,
                           dop.x * ds.y + dop.y * ds.x);
    }

    let rxtx     = sb_disp.n_rx_ports * sb_disp.n_tx_ports;
    let out_base = sb_disp.out_offset + (link_idx * sb_disp.n_rb + rb) * rxtx;
    let n_beams  = max(sb_disp.n_beams, 1u);
    for (var kb: u32 = 0u; kb < n_beams; kb = kb + 1u) {
    let lt_beam = lt_base  + kb * sb_disp.beam_lt_stride;
    let h_beam  = out_base + kb * sb_disp.beam_h_stride;
    // The no-precoding power, the transmit ports adding without a common
    // phase, is the same in both directions; it lets 1-rx-port (scalar-
    // covariance) evals skip the per-port copy entirely on the host.
    var pow_fwd: f32 = 0.0;
    for (var tx: u32 = 0u; tx < sb_disp.n_tx_ports; tx = tx + 1u) {
        for (var rx: u32 = 0u; rx < sb_disp.n_rx_ports; rx = rx + 1u) {
            var acc = vec2f(0.0, 0.0);
            for (var c: u32 = 0u; c < sb_disp.n_clusters; c = c + 1u) {
                let dt     = dt_priv[c];
                let lt_idx = lt_beam + c * lt_per_page + tx * sb_disp.lt_u_ports + rx;
                let lt     = sb_long_term[lt_idx];
                acc = acc + vec2f(lt.x * dt.x - lt.y * dt.y,
                                  lt.x * dt.y + lt.y * dt.x);
            }
            // Column-major page layout (rx fast) -- matches Complex3DVector,
            // so the host hit path is a contiguous scale-and-copy.
            h_out[h_beam + tx * sb_disp.n_rx_ports + rx] = acc;
            pow_fwd = pow_fwd + dot(acc, acc);
        }
    }
    // Scalar power sections share rb_pow_out (binding 77): the forward
    // offset derives from the complex H offset (out_offset / rxtx); the
    // reverse section offset arrives via out_offset_rev (float units).
    let pow_idx = sb_disp.out_offset / rxtx + link_idx * sb_disp.n_rb + rb
                + kb * sb_disp.beam_pow_stride;
    rb_pow_out[pow_idx] = pow_fwd;
    rb_pow_out[sb_disp.out_offset_rev + link_idx * sb_disp.n_rb + rb
               + kb * sb_disp.beam_pow_stride] = pow_fwd;
    } // end beam loop
}

// ---------------------------------------------------------------------------
// gen_interf_cov_kernel (Lever B): out-of-cell MIMO interference covariance.
//   cov[rxP,rxP',rb] = noise[rb]*delta(rxP,rxP')
//                    + sum_i sum_tx H_i[rxP,tx,rb] * conj(H_i[rxP',tx,rb])
// One thread per (rxP, rxP', rb) output element. The interferer sum runs
// SEQUENTIALLY in upload order (the host uploads in m_allSignalsMimo order)
// so the result is deterministic and matches the CPU accumulation order; no
// parallel reduction over the interferer axis. Layout is column-major (rx
// fastest) per RB page, matching Complex3DVector / the gen_spec_pow output.
struct InterfCovCfg {
    n_rx_ports    : u32,
    n_tx_ports    : u32,
    n_rb          : u32,
    n_interferers : u32,
}
@group(0) @binding(80) var<uniform> icov_cfg : InterfCovCfg;
@group(0) @binding(81) var<storage, read>       icov_chan  : array<vec2f>;
@group(0) @binding(82) var<storage, read>       icov_noise : array<f32>;
@group(0) @binding(83) var<storage, read_write> icov_out   : array<vec2f>;

@compute @workgroup_size(64)
fn gen_interf_cov_kernel(@builtin(global_invocation_id) gid : vec3<u32>) {
    let nrx   = icov_cfg.n_rx_ports;
    let ntx   = icov_cfg.n_tx_ports;
    let nrx2  = nrx * nrx;
    let total = nrx2 * icov_cfg.n_rb;
    let tid   = gid.x;
    if (tid >= total) { return; }
    let rb        = tid / nrx2;
    let pp        = tid % nrx2;
    let rxp_prime = pp / nrx;   // column
    let rxp       = pp % nrx;   // row

    var cov = vec2f(0.0, 0.0);
    if (rxp == rxp_prime) { cov = vec2f(icov_noise[rb], 0.0); }

    let per_intf = nrx * ntx * icov_cfg.n_rb;  // complex elements per interferer
    let page     = rb * nrx * ntx;             // page offset within an interferer
    for (var i : u32 = 0u; i < icov_cfg.n_interferers; i = i + 1u) {
        let base = i * per_intf + page;
        for (var tx : u32 = 0u; tx < ntx; tx = tx + 1u) {
            let h1 = icov_chan[base + tx * nrx + rxp];        // H[rxp,  tx, rb]
            let h2 = icov_chan[base + tx * nrx + rxp_prime];  // H[rxp', tx, rb]
            // cov += h1 * conj(h2)
            cov = cov + vec2f(h1.x * h2.x + h1.y * h2.y,
                              h1.y * h2.x - h1.x * h2.y);
        }
    }
    icov_out[tid] = cov;
}

// ---------------------------------------------------------------------------
// gen_interf_cov_batch_kernel (Lever C inc 3): MANY out-of-cell covariances in
// one dispatch. Uniform dims (n_rx_ports/n_tx_ports/n_rb) across chunks; each
// chunk has its own interferer slice (descriptor: complex offset + count) and
// its own noise row. Thread per (chunk, rxP, rxP', rb); per-chunk interferer
// sum in upload order -> deterministic (matches the per-call kernel + CPU).
struct InterfCovBatchCfg {
    n_chunks   : u32,
    n_rx_ports : u32,
    n_tx_ports : u32,
    n_rb       : u32,
}
@group(0) @binding(84) var<uniform> icovb_cfg : InterfCovBatchCfg;
@group(0) @binding(85) var<storage, read>       icovb_chan  : array<vec2f>; // all chunks' interferers
@group(0) @binding(86) var<storage, read>       icovb_desc  : array<u32>;   // 2 per chunk: [chanOff, nIntf]
@group(0) @binding(87) var<storage, read>       icovb_noise : array<f32>;   // n_chunks * n_rb
@group(0) @binding(88) var<storage, read_write> icovb_out   : array<vec2f>; // n_chunks * nrx*nrx*nrb

@compute @workgroup_size(64)
fn gen_interf_cov_batch_kernel(@builtin(global_invocation_id) gid : vec3<u32>) {
    let nrx  = icovb_cfg.n_rx_ports;
    let ntx  = icovb_cfg.n_tx_ports;
    let nrb  = icovb_cfg.n_rb;
    let nrx2 = nrx * nrx;
    let per_cov = nrx2 * nrb;
    let total = icovb_cfg.n_chunks * per_cov;
    let tid = gid.x;
    if (tid >= total) { return; }
    let chunk     = tid / per_cov;
    let local     = tid % per_cov;
    let rb        = local / nrx2;
    let pp        = local % nrx2;
    let rxp_prime = pp / nrx;
    let rxp       = pp % nrx;

    let chan_off = icovb_desc[chunk * 2u + 0u]; // complex-element offset of this chunk's interferers
    let n_intf   = icovb_desc[chunk * 2u + 1u];

    var cov = vec2f(0.0, 0.0);
    if (rxp == rxp_prime) { cov = vec2f(icovb_noise[chunk * nrb + rb], 0.0); }

    let per_intf = nrx * ntx * nrb;
    let page     = rb * nrx * ntx;
    for (var i : u32 = 0u; i < n_intf; i = i + 1u) {
        let base = chan_off + i * per_intf + page;
        for (var tx : u32 = 0u; tx < ntx; tx = tx + 1u) {
            let h1 = icovb_chan[base + tx * nrx + rxp];
            let h2 = icovb_chan[base + tx * nrx + rxp_prime];
            cov = cov + vec2f(h1.x * h2.x + h1.y * h2.y,
                              h1.y * h2.x - h1.x * h2.y);
        }
    }
    icovb_out[tid] = cov;
}

// ---------------------------------------------------------------------------
// gen_spec_pow_smem_kernel (kept for reference; see gen_spec_pow_reg_kernel below)
//
// Same math as gen_spec_pow_kernel, but eliminates ~1024x redundant trig by
// precomputing dt[c, rb] in workgroup shared memory before the main loop.
// NOTE: on D3D12/Intel the workgroupBarrier is expensive; gen_spec_pow_reg_kernel
//       uses private registers instead and avoids the barrier entirely.
// ---------------------------------------------------------------------------
const GSP_WG_SIZE: u32      = 64u;
const GSP_MAX_CLUSTERS: u32 = 24u;
var<workgroup> wg_dt: array<vec2f, 1536u>; // 64 * 24

@compute @workgroup_size(64)
fn gen_spec_pow_smem_kernel(@builtin(global_invocation_id) gid: vec3<u32>,
                             @builtin(local_invocation_id) lid: vec3<u32>) {
    let link_idx = gid.y;
    let rb       = gid.x;
    let del_base = link_idx * sb_disp.n_clusters;
    let dop_base = link_idx * sb_disp.n_clusters;
    if (rb < sb_disp.n_rb) {
        let fc = sb_rb_freqs[rb];
        for (var c: u32 = 0u; c < sb_disp.n_clusters; c = c + 1u) {
            let theta = SB_NEG_TWO_PI * fc * sb_delays[del_base + c];
            let ds    = vec2f(cos(theta), sin(theta));
            let dop   = sb_doppler[dop_base + c];
            wg_dt[c * GSP_WG_SIZE + lid.x] = vec2f(dop.x * ds.x - dop.y * ds.y,
                                                     dop.x * ds.y + dop.y * ds.x);
        }
    }
    workgroupBarrier();
    if (rb >= sb_disp.n_rb) { return; }
    let lt_per_page = sb_disp.lt_u_ports * sb_disp.lt_s_ports;
    let per_link_lt = lt_per_page * sb_disp.lt_n_pages;
    let lt_base     = link_idx * per_link_lt;
    var pow_acc: f32 = 0.0;
    for (var rx: u32 = 0u; rx < sb_disp.n_rx_ports; rx = rx + 1u) {
        for (var tx: u32 = 0u; tx < sb_disp.n_tx_ports; tx = tx + 1u) {
            var acc = vec2f(0.0, 0.0);
            for (var c: u32 = 0u; c < sb_disp.n_clusters; c = c + 1u) {
                let dt     = wg_dt[c * GSP_WG_SIZE + lid.x];
                let lt_idx = lt_base + c * lt_per_page + tx * sb_disp.lt_u_ports + rx;
                let lt     = sb_long_term[lt_idx];
                acc = acc + vec2f(lt.x * dt.x - lt.y * dt.y,
                                  lt.x * dt.y + lt.y * dt.x);
            }
            pow_acc = pow_acc + dot(acc, acc);
        }
    }
    rb_pow_out[sb_disp.out_offset + link_idx * sb_disp.n_rb + rb] = pow_acc;
}

// ---------------------------------------------------------------------------
// gen_spec_pow_reg_kernel
//
// Same computation as gen_spec_pow_kernel but precomputes dt[c] in private
// (register) memory per thread. Eliminates 20*32*32 = 20480 trig ops per
// thread in favour of 20 trig ops + 20480 register reads (1024x reduction).
//
// No shared memory, no workgroupBarrier -- avoids D3D12 SLM barrier overhead.
// 1D dispatch (same shape as gen_spec_pow_kernel): ceil(n_links * n_rb / 64).
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn gen_spec_pow_reg_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total    = sb_disp.n_links * sb_disp.n_rb;
    let tid      = gid.x;
    if (tid >= total) { return; }
    let link_idx = tid / sb_disp.n_rb;
    let rb       = tid % sb_disp.n_rb;

    let del_base = link_idx * sb_disp.n_clusters;
    let dop_base = link_idx * sb_disp.n_clusters;
    let fc       = sb_rb_freqs[rb];

    // Precompute dt[c] for this (rb) into private registers.
    // 24 vec2f = 48 f32 registers; typically avoids spilling on modern GPUs.
    var dt_priv: array<vec2f, 24u>;
    for (var c: u32 = 0u; c < sb_disp.n_clusters; c = c + 1u) {
        let theta  = SB_NEG_TWO_PI * fc * sb_delays[del_base + c];
        let ds     = vec2f(cos(theta), sin(theta));
        let dop    = sb_doppler[dop_base + c];
        dt_priv[c] = vec2f(dop.x * ds.x - dop.y * ds.y,
                           dop.x * ds.y + dop.y * ds.x);
    }

    let lt_per_page = sb_disp.lt_u_ports * sb_disp.lt_s_ports;
    let per_link_lt = lt_per_page * sb_disp.lt_n_pages;
    let lt_base     = link_idx * per_link_lt;

    var pow_acc: f32 = 0.0;
    for (var rx: u32 = 0u; rx < sb_disp.n_rx_ports; rx = rx + 1u) {
        for (var tx: u32 = 0u; tx < sb_disp.n_tx_ports; tx = tx + 1u) {
            var acc = vec2f(0.0, 0.0);
            for (var c: u32 = 0u; c < sb_disp.n_clusters; c = c + 1u) {
                let dt     = dt_priv[c];
                let lt_idx = lt_base + c * lt_per_page + tx * sb_disp.lt_u_ports + rx;
                let lt     = sb_long_term[lt_idx];
                acc = acc + vec2f(lt.x * dt.x - lt.y * dt.y,
                                  lt.x * dt.y + lt.y * dt.x);
            }
            pow_acc = pow_acc + dot(acc, acc);
        }
    }
    rb_pow_out[sb_disp.out_offset + link_idx * sb_disp.n_rb + rb] = pow_acc;
}

// -- deferred_spec_kernel ------------------------------------------------
// Deferred-H flush (MEZ_DEFER_H=1): contract caller-packed longTermT with
// delayT phasors that already carry the EXACT per-eval-time Doppler (packed
// by PRX at eval time), for every request queued in one simulation
// timestamp. One thread per (request, rb); rxtx and num_rb are uniform per
// dispatch (host groups requests); cluster count varies per request.
struct DhParams
{
    n_req: u32,
    num_rb: u32,
    rxtx: u32,
    psd_mode: u32, // 1 = also reduce the no-precoding PSD per (req, rb)
};

struct DhMeta
{
    lt_off: u32,  // offset into dh_lt, units of vec2f
    dt_off: u32,  // offset into dh_dt, units of vec2f
    n_cluster: u32,
    h_off: u32,   // offset into dh_out, units of vec2f
};

@group(0) @binding(90) var<uniform> dh_p: DhParams;
@group(0) @binding(91) var<storage, read> dh_meta: array<DhMeta>;
@group(0) @binding(92) var<storage, read> dh_lt: array<vec2f>;   // [lt_off + c*rxtx + i]
// M2: delayT built IN-KERNEL; ~240 B/request (delays + phasors) replace the
// ~17 KB packed delayT.
@group(0) @binding(93) var<storage, read> dh_delay: array<vec2f>; // [dt_off + c] = (frac(f0*d), d seconds)
@group(0) @binding(100) var<storage, read> dh_dop: array<vec2f>; // [dt_off + c] eval-time
@group(0) @binding(101) var<storage, read> dh_rbf: array<f32>;   // [rb] centre freq offset from f0 (Hz)
// In-kernel PSD (channel-hook mode): psd[req*num_rb + rb], written when
// dh_p.psd_mode != 0. meta.n_cluster packs nRx in its high 16 bits.
@group(0) @binding(102) var<storage, read_write> dh_psd: array<f32>;
@group(0) @binding(94) var<storage, read> dh_svit: array<f32>;   // [req*num_rb + rb]
@group(0) @binding(95) var<storage, read_write> dh_out: array<vec2f>; // [h_off + rb*rxtx + i]

const DH_MAX_RXTX: u32 = 64u;

@compute @workgroup_size(64)
fn deferred_spec_kernel(@builtin(global_invocation_id) gid: vec3<u32>,
                        @builtin(num_workgroups) nwg: vec3<u32>)
{
    let idx = gid.x + gid.y * nwg.x * 64u;
    if (idx >= dh_p.n_req * dh_p.num_rb)
    {
        return;
    }
    let r = idx / dh_p.num_rb;
    let rb = idx % dh_p.num_rb;
    let m = dh_meta[r];
    // n_cluster packs the cluster count (bits 0-7), the receive ports (8-15)
    // and the transmit ports (16-23), so one dispatch serves requests of any
    // port shape; a zero transmit-port field keeps the dispatch-wide rxtx.
    let n_cluster = m.n_cluster & 0xFFu;
    let n_rx = max((m.n_cluster >> 8u) & 0xFFu, 1u);
    let n_tx = (m.n_cluster >> 16u) & 0xFFu;
    let rxtx = select(dh_p.rxtx, n_rx * n_tx, n_tx != 0u);
    let sc = dh_svit[r * dh_p.num_rb + rb];
    let h_base = m.h_off + rb * rxtx;
    var pow = 0.0;
    // Any rxtx: process the port product in DH_MAX_RXTX-wide slices so the
    // register accumulator stays bounded (wide-port groups re-read the delay
    // phasor per slice, which is cheap next to the LT stream).
    for (var s0 = 0u; s0 < rxtx; s0 += DH_MAX_RXTX)
    {
        let sn = min(rxtx - s0, DH_MAX_RXTX);
        var acc: array<vec2f, DH_MAX_RXTX>;
        for (var i = 0u; i < sn; i++)
        {
            acc[i] = vec2f(0.0, 0.0);
        }
        for (var c = 0u; c < n_cluster; c++)
        {
            // delaySincos(rb, c) * doppler(c): phase = -2*pi*f_rb*tau_c,
            // built in-kernel (M2) from ~240 B/request of delays + phasors.
            // frac(f0*d) is reduced host-side in f64 and rbf is the offset
            // from f0; the phase is then reduced to [-1/2, 1/2) cycle here,
            // since GPU sin/cos are only accurate on [-pi, pi]: fed O(100)
            // rad, they put 0.3% errors on frequency-selective blocks.
            let dl = dh_delay[m.dt_off + c];
            let cyc = dl.x + dh_rbf[rb] * dl.y;
            let ph = -6.283185307179586 * (cyc - round(cyc));
            let ds = vec2f(cos(ph), sin(ph));
            let dp = dh_dop[m.dt_off + c];
            let d = vec2f(ds.x * dp.x - ds.y * dp.y, ds.x * dp.y + ds.y * dp.x);
            let lt_base = m.lt_off + c * rxtx + s0;
            for (var i = 0u; i < sn; i++)
            {
                let a = dh_lt[lt_base + i];
                acc[i] += vec2f(a.x * d.x - a.y * d.y, a.x * d.y + a.y * d.x);
            }
        }
        for (var i = 0u; i < sn; i++)
        {
            dh_out[h_base + s0 + i] = acc[i] * sc;
            if (dh_p.psd_mode != 0u)
            {
                // Without precoding the transmit ports add without a common
                // phase (unscaled; svit^2 and 1/nTx applied once below).
                pow += dot(acc[i], acc[i]);
            }
        }
    }
    if (dh_p.psd_mode != 0u)
    {
        let inv_n_tx = f32(n_rx) / f32(rxtx);
        dh_psd[r * dh_p.num_rb + rb] = pow * inv_n_tx * sc * sc;
    }
}

// -- deferred_spec_wg_kernel ---------------------------------------------
// Same contraction as deferred_spec_kernel with one workgroup per (request,
// rb): the per-cluster phasors are built once into workgroup memory, each
// thread owns port products i = lid + 64k so the stores are contiguous, and
// the PSD row sums are reduced in workgroup memory. Every output sums the
// clusters in the same order as the per-thread kernel. Requests need rxtx <= DHW_MAX_RXTX and at most 64
// clusters; the host keeps deferred_spec_kernel for anything larger.
const DHW_MAX_RXTX: u32 = 1024u;

var<workgroup> dhw_phase: array<vec2f, 64>;
var<workgroup> dhw_acc: array<vec2f, DHW_MAX_RXTX>;
var<workgroup> dhw_pow: array<f32, 32>;

@compute @workgroup_size(64)
fn deferred_spec_wg_kernel(@builtin(workgroup_id) wid: vec3<u32>,
                           @builtin(num_workgroups) nwg: vec3<u32>,
                           @builtin(local_invocation_index) lid: u32)
{
    let idx = wid.x + wid.y * nwg.x;
    if (idx >= dh_p.n_req * dh_p.num_rb)
    {
        return;
    }
    let r = idx / dh_p.num_rb;
    let rb = idx % dh_p.num_rb;
    let m = dh_meta[r];
    let n_cluster = m.n_cluster & 0xFFu;
    let n_rx = max((m.n_cluster >> 8u) & 0xFFu, 1u);
    let n_tx = (m.n_cluster >> 16u) & 0xFFu;
    let rxtx = select(dh_p.rxtx, n_rx * n_tx, n_tx != 0u);
    if (lid < n_cluster)
    {
        let dl = dh_delay[m.dt_off + lid];
        let cyc = dl.x + dh_rbf[rb] * dl.y;
        let ph = -6.283185307179586 * (cyc - round(cyc));
        let ds = vec2f(cos(ph), sin(ph));
        let dp = dh_dop[m.dt_off + lid];
        dhw_phase[lid] = vec2f(ds.x * dp.x - ds.y * dp.y, ds.x * dp.y + ds.y * dp.x);
    }
    workgroupBarrier();
    let sc = dh_svit[r * dh_p.num_rb + rb];
    let h_base = m.h_off + rb * rxtx;
    for (var i = lid; i < rxtx; i += 64u)
    {
        var acc = vec2f(0.0, 0.0);
        for (var c = 0u; c < n_cluster; c++)
        {
            let d = dhw_phase[c];
            let a = dh_lt[m.lt_off + c * rxtx + i];
            acc += vec2f(a.x * d.x - a.y * d.y, a.x * d.y + a.y * d.x);
        }
        dh_out[h_base + i] = acc * sc;
        dhw_acc[i] = acc;
    }
    if (dh_p.psd_mode == 0u)
    {
        return;
    }
    workgroupBarrier();
    // Without precoding the transmit ports add without a common phase:
    // per-receive-port sums of |H|^2, unscaled.
    if (lid < min(n_rx, 32u))
    {
        var row = 0.0;
        for (var i = lid; i < rxtx; i += n_rx)
        {
            row += dot(dhw_acc[i], dhw_acc[i]);
        }
        dhw_pow[lid] = row;
    }
    workgroupBarrier();
    if (lid == 0u)
    {
        var pow = 0.0;
        for (var q = 0u; q < min(n_rx, 32u); q++)
        {
            pow += dhw_pow[q];
        }
        let inv_n_tx = f32(n_rx) / f32(rxtx);
        dh_psd[r * dh_p.num_rb + rb] = pow * inv_n_tx * sc * sc;
    }
}

// -- gen_interf_cov_prec_kernel ---------------------------------------------
// Out-of-cell covariances of many receivers from raw interferer channels and
// the Gram matrix of each interferer's precoder: per (chunk, rb, rxP, rxP'),
// noise + sum_i sum_{t,t'} H_i[rxP,t] G_i[t,t'] conj(H_i[rxP',t']), which is
// (H_i P_i)(H_i P_i)^H with G_i = P_i P_i^H. An interferer without a precoder
// has G = I. Channel pages are [tx][rx] (rx fastest), Gram pages [t'][t].
struct InterfCovPrecCfg
{
    n_chunks: u32,
    n_rx_ports: u32,
    n_tx_ports: u32,
    n_rb: u32,
};

const ICP_NO_GRAM: u32 = 0xFFFFFFFFu;

@group(0) @binding(140) var<uniform> icp_cfg: InterfCovPrecCfg;
@group(0) @binding(141) var<storage, read> icp_chan: array<vec2f>;
@group(0) @binding(142) var<storage, read> icp_chunk: array<u32>; // [first interferer, count]
@group(0) @binding(143) var<storage, read> icp_intf: array<u32>;  // [chan offset, gram offset]
@group(0) @binding(144) var<storage, read> icp_gram: array<vec2f>;
@group(0) @binding(145) var<storage, read> icp_noise: array<f32>; // n_chunks * n_rb
@group(0) @binding(146) var<storage, read_write> icp_out: array<vec2f>;

fn icp_mul_conj(a: vec2f, b: vec2f) -> vec2f
{
    return vec2f(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

@compute @workgroup_size(64)
fn gen_interf_cov_prec_kernel(@builtin(global_invocation_id) gid: vec3<u32>,
                              @builtin(num_workgroups) nwg: vec3<u32>)
{
    let nrx = icp_cfg.n_rx_ports;
    let ntx = icp_cfg.n_tx_ports;
    let nrb = icp_cfg.n_rb;
    let nrx2 = nrx * nrx;
    let per_cov = nrx2 * nrb;
    let tid = gid.x + gid.y * nwg.x * 64u;
    if (tid >= icp_cfg.n_chunks * per_cov)
    {
        return;
    }
    let chunk = tid / per_cov;
    let local = tid % per_cov;
    let rb = local / nrx2;
    let pp = local % nrx2;
    let rxp_prime = pp / nrx;
    let rxp = pp % nrx;

    var cov = vec2f(0.0, 0.0);
    if (rxp == rxp_prime)
    {
        cov = vec2f(icp_noise[chunk * nrb + rb], 0.0);
    }
    let first = icp_chunk[chunk * 2u];
    let count = icp_chunk[chunk * 2u + 1u];
    for (var i = first; i < first + count; i++)
    {
        let h = icp_intf[i * 2u] + rb * nrx * ntx;
        let g = icp_intf[i * 2u + 1u];
        if (g == ICP_NO_GRAM)
        {
            for (var t = 0u; t < ntx; t++)
            {
                cov += icp_mul_conj(icp_chan[h + t * nrx + rxp], icp_chan[h + t * nrx + rxp_prime]);
            }
            continue;
        }
        let gb = g + rb * ntx * ntx;
        for (var t = 0u; t < ntx; t++)
        {
            // a = sum_t' G[t,t'] conj(H[rxP',t'])
            var a = vec2f(0.0, 0.0);
            for (var tp = 0u; tp < ntx; tp++)
            {
                a += icp_mul_conj(icp_gram[gb + tp * ntx + t], icp_chan[h + tp * nrx + rxp_prime]);
            }
            let hv = icp_chan[h + t * nrx + rxp];
            cov += vec2f(hv.x * a.x - hv.y * a.y, hv.x * a.y + hv.y * a.x);
        }
    }
    icp_out[tid] = cov;
}

// -- dh_gather_kernel ----------------------------------------------------
// Assemble the covariance input from a resident deferred-H wave buffer:
// one dispatch per source wave replaces the per-matrix copyBufferToBuffer
// stream (measured: ~4200 validated copy commands per batch cost more than
// the CPU packing they replaced). Specs are (srcOffset, dstOffset) pairs in
// vec2f units; the per-matrix element count is uniform (the covariance
// batch already requires uniform dims). Each thread moves GATHER_PER_THREAD
// consecutive elements so the grid stays under the per-dimension workgroup
// limit at full-slot volumes.
struct DhGatherParams
{
    n_spec: u32,
    elems: u32, // vec2f elements per matrix (numRb * rxtx)
    _p0: u32,
    _p1: u32,
};

const GATHER_PER_THREAD: u32 = 8u;

@group(0) @binding(96) var<uniform> dhg_p: DhGatherParams;
@group(0) @binding(97) var<storage, read> dhg_spec: array<vec2<u32>>;
@group(0) @binding(98) var<storage, read> dhg_src: array<vec2f>;
@group(0) @binding(99) var<storage, read_write> dhg_dst: array<vec2f>;

@compute @workgroup_size(64)
fn dh_gather_kernel(@builtin(global_invocation_id) gid: vec3<u32>)
{
    let chunk = gid.x;
    let chunksPerSpec = (dhg_p.elems + GATHER_PER_THREAD - 1u) / GATHER_PER_THREAD;
    let spec = chunk / chunksPerSpec;
    if (spec >= dhg_p.n_spec)
    {
        return;
    }
    let e0 = (chunk % chunksPerSpec) * GATHER_PER_THREAD;
    let sp = dhg_spec[spec];
    for (var k = 0u; k < GATHER_PER_THREAD; k++)
    {
        let e = e0 + k;
        if (e >= dhg_p.elems)
        {
            break;
        }
        dhg_dst[sp.y + e] = dhg_src[sp.x + e];
    }
}

// ============================ pair-sweep =================================
// CellScan replacement: power(pair, txBeam, rxBeam) =
//   sum_up sum_rb | sum_c (rxW_up^T . H_c . txW) * ds_c(rb) |^2
// H is the ELEMENT-level cluster channel (uElems x sElems per cluster),
// uploaded per epoch; ds uses the host-reduced small-angle phase form.
//
// CALLER CONTRACT (the kernel applies NO conjugation):
//   - rxW and txW are the weights applied to the elements, unconjugated,
//     as CalcLongTerm applies them at both ends.
//   - u_ports MUST divide u_elems (epp = u_elems/u_ports is integer); a
//     non-dividing u_ports silently drops the trailing u_elems%u_ports
//     rx elements from the power. The live caller passes u_ports=1 (one
//     coherent masked vector per real port, ports summed incoherently in
//     the host argmax), which trivially satisfies both.
struct PsPar
{
    n_pairs: u32,
    n_tx: u32,
    n_rx: u32,
    num_rb: u32,
    s_elems: u32,
    u_elems: u32,
    u_ports: u32,
    pad1: u32,
};
@group(0) @binding(110) var<uniform> ps_par: PsPar;
@group(0) @binding(111) var<storage, read> ps_meta: array<vec4u>;   // per pair: (h_off, d_off, n_clus, 0)
@group(0) @binding(112) var<storage, read> ps_h: array<vec2f>;      // [h_off + c*uE*sE + u + uE*s]
@group(0) @binding(113) var<storage, read> ps_delay: array<vec2f>;  // [d_off + c] = (frac(f0*d), d)
@group(0) @binding(114) var<storage, read> ps_rbf: array<f32>;      // [rb] offset from f0 (Hz)
@group(0) @binding(115) var<storage, read> ps_txw: array<vec2f>;    // [bt*sE + e]
@group(0) @binding(116) var<storage, read> ps_rxw: array<vec2f>;    // [br*uE + e]
@group(0) @binding(117) var<storage, read_write> ps_out: array<f32>; // [(p*n_tx+bt)*n_rx+br]
@group(0) @binding(118) var<storage, read> ps_dop: array<vec2f>;    // [d_off + c] per-cluster Doppler phasor (cos,sin), parallel to ps_delay

const PS_MAX_CLUS: u32 = 24u;
const PS_MAX_UE: u32 = 32u;

@compute @workgroup_size(64)
fn pair_sweep_kernel(@builtin(global_invocation_id) gid: vec3<u32>,
                     @builtin(num_workgroups) nwg: vec3<u32>)
{
    let idx = gid.x + gid.y * nwg.x * 64u;
    let total = ps_par.n_pairs * ps_par.n_tx * ps_par.n_rx;
    if (idx >= total)
    {
        return;
    }
    let br = idx % ps_par.n_rx;
    let bt = (idx / ps_par.n_rx) % ps_par.n_tx;
    let pr = idx / (ps_par.n_rx * ps_par.n_tx);
    let m = ps_meta[pr];
    let n_clus = min(m.z, PS_MAX_CLUS);
    let uE = ps_par.u_elems;
    let sE = ps_par.s_elems;
    // rx-PORT-incoherent metric: power = sum_up |sum_c (sum_{u in port}
    // rxW_u sum_s H_c[u,s] txW_s) ds_c(rb)|^2 summed over rb. Coherent over
    // the tx elements of txW (callers mask it to one tx port and sum the
    // powers of the ports), incoherent across rx ports
    // (contiguous element blocks) -- matches the DoCalc no-precoding PSD; the
    // fully coherent rx sum let dual-pol contributions cancel and picked
    // systematically weak beams.
    let uPorts = max(ps_par.u_ports, 1u);
    let epp = uE / uPorts;
    var p = 0.0;
    for (var up = 0u; up < uPorts; up++)
    {
        var lt: array<vec2f, PS_MAX_CLUS>;
        for (var c = 0u; c < n_clus; c++)
        {
            let hb = m.x + c * uE * sE;
            var acc = vec2f(0.0, 0.0);
            for (var u = up * epp; u < (up + 1u) * epp; u++)
            {
                var hbt = vec2f(0.0, 0.0);
                for (var e = 0u; e < sE; e++)
                {
                    let tw = ps_txw[bt * sE + e];
                    if (tw.x == 0.0 && tw.y == 0.0)
                    {
                        continue; // outside the swept transmit port
                    }
                    let h = ps_h[hb + u + uE * e];
                    hbt += vec2f(h.x * tw.x - h.y * tw.y, h.x * tw.y + h.y * tw.x);
                }
                let rw = ps_rxw[br * uE + u];
                acc += vec2f(hbt.x * rw.x - hbt.y * rw.y, hbt.x * rw.y + hbt.y * rw.x);
            }
            // Per-cluster Doppler phasor (matches CalcBeamformingGain applying
            // doppler[c] to the long-term before the frequency-response sum).
            let dp = ps_dop[m.y + c];
            lt[c] = vec2f(acc.x * dp.x - acc.y * dp.y, acc.x * dp.y + acc.y * dp.x);
        }
        for (var rb = 0u; rb < ps_par.num_rb; rb++)
        {
            var a = vec2f(0.0, 0.0);
            for (var c = 0u; c < n_clus; c++)
            {
                let dl = ps_delay[m.y + c];
                let cyc = dl.x + ps_rbf[rb] * dl.y;
                let ph = -6.283185307179586 * (cyc - round(cyc)); // [-pi, pi], see cexp_cyc
                let ds = vec2f(cos(ph), sin(ph));
                a += vec2f(lt[c].x * ds.x - lt[c].y * ds.y, lt[c].x * ds.y + lt[c].y * ds.x);
            }
            p += a.x * a.x + a.y * a.y;
        }
    }
    ps_out[(pr * ps_par.n_tx + bt) * ps_par.n_rx + br] = p;
}

// ======================== pair-sweep, ports resolved ======================
// pair_sweep_kernel with the antenna ports resolved inside one thread: the
// beams are full (every port's elements), ps_port names the port of every tx
// element (first s_elems entries) and rx element (next u_elems), and the power
// of a (tx beam, rx beam) pair is summed over every (rx port, tx port) pair:
//   sum_{up,sp} sum_rb |sum_c (sum_{u in up} rxW_u sum_{s in sp} H_c[u,s] txW_s) dop_c ds_c(rb)|^2
// One pass over the elements fills the long terms of up to PSP_CHUNK port
// pairs, which then share every delay phasor of the RB loop; more port pairs
// take further passes. ps_par.u_ports is the rx port count, ps_par.pad1 the tx.
@group(0) @binding(119) var<storage, read> ps_port: array<u32>;

const PSP_CHUNK: u32 = 4u;

@compute @workgroup_size(64)
fn pair_sweep_ports_kernel(@builtin(global_invocation_id) gid: vec3<u32>,
                           @builtin(num_workgroups) nwg: vec3<u32>)
{
    let idx = gid.x + gid.y * nwg.x * 64u;
    let total = ps_par.n_pairs * ps_par.n_tx * ps_par.n_rx;
    if (idx >= total)
    {
        return;
    }
    let br = idx % ps_par.n_rx;
    let bt = (idx / ps_par.n_rx) % ps_par.n_tx;
    let pr = idx / (ps_par.n_rx * ps_par.n_tx);
    let m = ps_meta[pr];
    let n_clus = min(m.z, PS_MAX_CLUS);
    let uE = ps_par.u_elems;
    let sE = ps_par.s_elems;
    let sP = max(ps_par.pad1, 1u);
    let nPP = max(ps_par.u_ports, 1u) * sP;
    var p = 0.0;
    for (var ppBase = 0u; ppBase < nPP; ppBase += PSP_CHUNK)
    {
        let nK = min(PSP_CHUNK, nPP - ppBase);
        var lt = array<vec2f, 96>(); // PSP_CHUNK * PS_MAX_CLUS
        for (var c = 0u; c < n_clus; c++)
        {
            let hb = m.x + c * uE * sE;
            var acc = array<vec2f, 4>();
            for (var u = 0u; u < uE; u++)
            {
                let rw = ps_rxw[br * uE + u];
                if (rw.x == 0.0 && rw.y == 0.0)
                {
                    continue;
                }
                let upBase = ps_port[sE + u] * sP;
                if (upBase + sP <= ppBase || upBase >= ppBase + nK)
                {
                    continue; // no port pair of this rx element in the chunk
                }
                var hbt = array<vec2f, 4>();
                for (var e = 0u; e < sE; e++)
                {
                    let tw = ps_txw[bt * sE + e];
                    if (tw.x == 0.0 && tw.y == 0.0)
                    {
                        continue;
                    }
                    let pp = upBase + ps_port[e];
                    if (pp < ppBase || pp >= ppBase + nK)
                    {
                        continue;
                    }
                    let h = ps_h[hb + u + uE * e];
                    hbt[pp - ppBase] += vec2f(h.x * tw.x - h.y * tw.y, h.x * tw.y + h.y * tw.x);
                }
                for (var k = 0u; k < nK; k++)
                {
                    let t = hbt[k];
                    acc[k] += vec2f(t.x * rw.x - t.y * rw.y, t.x * rw.y + t.y * rw.x);
                }
            }
            let dp = ps_dop[m.y + c];
            for (var k = 0u; k < nK; k++)
            {
                let a = acc[k];
                lt[k * PS_MAX_CLUS + c] = vec2f(a.x * dp.x - a.y * dp.y, a.x * dp.y + a.y * dp.x);
            }
        }
        for (var rb = 0u; rb < ps_par.num_rb; rb++)
        {
            var a = array<vec2f, 4>();
            for (var c = 0u; c < n_clus; c++)
            {
                let dl = ps_delay[m.y + c];
                let cyc = dl.x + ps_rbf[rb] * dl.y;
                let ph = -6.283185307179586 * (cyc - round(cyc)); // [-pi, pi], see cexp_cyc
                let ds = vec2f(cos(ph), sin(ph));
                for (var k = 0u; k < nK; k++)
                {
                    let l = lt[k * PS_MAX_CLUS + c];
                    a[k] += vec2f(l.x * ds.x - l.y * ds.y, l.x * ds.y + l.y * ds.x);
                }
            }
            for (var k = 0u; k < nK; k++)
            {
                p += a[k].x * a[k].x + a[k].y * a[k].y;
            }
        }
    }
    ps_out[(pr * ps_par.n_tx + bt) * ps_par.n_rx + br] = p;
}

// ============================ lt-gen ====================================
// GPU long-term generation on LT-directory miss: contracts the per-port
// beam templates against the RESIDENT element channel and writes the LT
// slot in the deferred cache directly, replicating CalcLongTerm exactly:
//   LT(up, sp, c) = sum_k sum_j uW[k] * H_c[uMap(up,k), sMap(sp,j)] * sW[j]
// (templates are the first elemsPerPort weight entries; maps come from
// ArrayIndexFromPortIndex; neither side is conjugated). The
// canonical LT is written CALLER-oriented: reverse requests store the
// transposed index, matching longTerm->Transpose() on the CPU path.
// Meta stride LG_META_STRIDE u32s per request:
// [0]=chanOffElems [1]=ltOffElems [2]=nClus [3]=uE [4]=sE [5]=uPorts
// [6]=sPorts [7]=uPortElems [8]=sPortElems [9]=isReverse [10]=mapOff
// [11]=wOff   (uMap at mapOff, sMap right after; uW at wOff, sW after)
const LG_META_STRIDE: u32 = 12u;
struct LgPar
{
    n_req: u32,
    max_clus: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(120) var<uniform> lg_par: LgPar;
@group(0) @binding(121) var<storage, read> lg_meta: array<u32>;
@group(0) @binding(122) var<storage, read> lg_chan: array<vec2f>;  // [chanOff + c*uE*sE + u + uE*s]
@group(0) @binding(123) var<storage, read> lg_maps: array<u32>;
@group(0) @binding(124) var<storage, read> lg_w: array<vec2f>;
@group(0) @binding(125) var<storage, read_write> lg_out: array<vec2f>; // = dh LT cache

@compute @workgroup_size(64)
fn lt_gen_kernel(@builtin(global_invocation_id) gid: vec3<u32>)
{
    let idx = gid.x;
    let total = lg_par.n_req * lg_par.max_clus;
    if (idx >= total)
    {
        return;
    }
    let r = idx / lg_par.max_clus;
    let c = idx % lg_par.max_clus;
    let mb = r * LG_META_STRIDE;
    let nClus = lg_meta[mb + 2u];
    if (c >= nClus)
    {
        return;
    }
    let uE = lg_meta[mb + 3u];
    let uPorts = lg_meta[mb + 5u];
    let sPorts = lg_meta[mb + 6u];
    let uPE = lg_meta[mb + 7u];
    let sPE = lg_meta[mb + 8u];
    let rev = lg_meta[mb + 9u];
    let mapOff = lg_meta[mb + 10u];
    let wOff = lg_meta[mb + 11u];
    let chanBase = lg_meta[mb] + c * uE * lg_meta[mb + 4u];
    let ltBase = lg_meta[mb + 1u] + c * uPorts * sPorts;
    let sMapOff = mapOff + uPorts * uPE;
    let sWOff = wOff + uPE;
    for (var up = 0u; up < uPorts; up++)
    {
        for (var sp = 0u; sp < sPorts; sp++)
        {
            var acc = vec2f(0.0, 0.0);
            for (var k = 0u; k < uPE; k++)
            {
                let e = lg_maps[mapOff + up * uPE + k];
                let cu = lg_w[wOff + k];
                var hs = vec2f(0.0, 0.0);
                for (var j = 0u; j < sPE; j++)
                {
                    let f = lg_maps[sMapOff + sp * sPE + j];
                    let h = lg_chan[chanBase + e + uE * f];
                    let w = lg_w[sWOff + j];
                    hs += vec2f(h.x * w.x - h.y * w.y, h.x * w.y + h.y * w.x);
                }
                acc += vec2f(cu.x * hs.x - cu.y * hs.y, cu.x * hs.y + cu.y * hs.x);
            }
            // Caller-oriented flat index (rx + nRx*tx): canonical u is the
            // caller rx unless reversed, in which case store transposed.
            let outIdx = select(up + uPorts * sp, sp + sPorts * up, rev != 0u);
            lg_out[ltBase + outIdx] = acc;
        }
    }
}

// ============================ lt-ray ====================================
// Long term straight from the link's resident ray parameters. The element
// channel is bilinear in the per-ray steering terms, so the port contraction
// factorises per ray:
//   sum_u sum_s uW[u] H_c[u,s] sW[s]
//     = sum_m scale * [R_theta R_phi] . [[t200 t201] [t210 t211]] . [T_theta T_phi]^T
// with R_p = sum_pol F_rx,pol.p * sum_{u in pol} uW[u] e^{j 2 pi r_rx.d_u}
// and T likewise on the transmit side. That is gen_channel_matrix_kernel's
// per-element sum re-associated, so it agrees with a contraction of the
// generated matrix to rounding, and it never materialises the matrix: a
// 128 x 128 link costs 20 rays x 256 steering phasors per port pair.
// Reads the same grid buffers the matrix kernel reads (link, cluster,
// packed ray angles, cell, terminal, panels), so it is valid exactly while
// those hold the realisation the host was told about.
// Meta stride LR_META_STRIDE u32s per request:
// [0]=lspReadIdx [1]=cid [2]=uid [3]=ltOffElems [4]=uPorts [5]=sPorts
// [6]=uPortElems [7]=sPortElems [8]=isReverse [9]=uMapOff [10]=wOff
// [11]=nPages [12]=uE [13]=sE [14]=dispatch link [15]=sMapOff. Maps follow
// the meta block in the same buffer at n_req * LR_META_STRIDE + offset.
const LR_META_STRIDE: u32 = 16u;
const LR_MAX_RX_PORTS: u32 = 32u; // receive ports served by one thread
struct LrPar
{
    n_req: u32,
    max_pages: u32,
    max_pp: u32,
    n_rays: u32,
    lambda0: f32,
    wg_x: u32,    // workgroups along x; a slot-wide wave needs a 2-D dispatch
    n_links: u32, // distinct links in this dispatch (field table rows)
    ray_dop: u32, // 1 = apply the per-ray Doppler phase of lr_state at now_sec
    now_sec: f32, // evaluation time of this wave (s)
    pad3: u32,
    pad4: u32,
    pad5: u32,
};
@group(0) @binding(130) var<uniform> lr_par: LrPar;
@group(0) @binding(131) var<storage, read> lr_mm: array<u32>;           // [meta | maps]
@group(0) @binding(133) var<storage, read> lr_w: array<vec2f>;          // uW templates, sW templates
@group(0) @binding(134) var<storage, read_write> lr_out: array<vec2f>;  // = dh LT cache
// Per-(link, cluster-ray) field components and polarisation terms for the
// links of this dispatch, laid out as mat_field_pre (MAT_FIELD_PRE_STRIDE
// vec2f per slot, MAT_FIELD_PRE_CR slots per link, LOS in the last slot).
@group(0) @binding(135) var<storage, read_write> lr_field: array<vec2f>;
@group(0) @binding(136) var<storage, read> lr_links: array<u32>;        // [lsp, cid, uid, pad] per link
// Procedure-A state of the grid links, for the per-ray Doppler phases (cray_state)
@group(0) @binding(137) var<storage, read> lr_state: array<DriftState>;

// Pass 1: one thread per (dispatch link, cluster-ray). The field pattern
// depends on the ray angles and the panel only, so it is evaluated once per
// link here instead of once per port pair in lt_ray_kernel.
@compute @workgroup_size(64)
fn lt_ray_field_kernel(@builtin(global_invocation_id) gid: vec3<u32>,
                       @builtin(num_workgroups) nwg: vec3<u32>)
{
    let tid = gid.x + gid.y * nwg.x * 64u;
    if (tid >= lr_par.n_links * MAT_FIELD_PRE_CR)
    {
        return;
    }
    let wl = tid / MAT_FIELD_PRE_CR;
    let cr = tid % MAT_FIELD_PRE_CR;
    let lsp = lr_links[wl * 4u];
    let cid = lr_links[wl * 4u + 1u];
    let uid = lr_links[wl * 4u + 2u];
    let lk = mat_buf_link[lsp];
    let cp = mat_buf_cluster[lsp];
    let cell = mat_buf_cell[cid];
    let ut = mat_buf_ut[uid];
    let bsCfg = mat_buf_antCfg[cell.antPanelIdx];
    let utCfg = mat_buf_antCfg[ut.antPanelIdx];

    var tZOA: f32;
    var pAOA: f32;
    var tZOD: f32;
    var pAOD: f32;
    if cr == MAT_FIELD_PRE_LOS {
        tZOA = lk.theta_LOS_ZOA;
        pAOA = lk.phi_LOS_AOA;
        tZOD = lk.theta_LOS_ZOD;
        pAOD = lk.phi_LOS_AOD;
    } else {
        let cluster = cr / MAX_RAYS;
        if cluster >= cp.nCluster { return; }
        let link_base = lsp * PACKED_LINK_STRIDE;
        tZOA = mat_packed_in[link_base + PACKED_OFF_ZOA + cr];
        pAOA = mat_packed_in[link_base + PACKED_OFF_AOA + cr];
        tZOD = mat_packed_in[link_base + PACKED_OFF_ZOD + cr];
        pAOD = mat_packed_in[link_base + PACKED_OFF_AOD + cr];
    }
    let base = (wl * MAT_FIELD_PRE_CR + cr) * MAT_FIELD_PRE_STRIDE;
    lr_field[base + 0u] = mat_field_components(utCfg, tZOA, pAOA, utCfg.antPolarAngles[0]);
    lr_field[base + 1u] = mat_field_components(utCfg, tZOA, pAOA, utCfg.antPolarAngles[1]);
    lr_field[base + 2u] = mat_field_components(bsCfg, tZOD, pAOD, bsCfg.antPolarAngles[0]);
    lr_field[base + 3u] = mat_field_components(bsCfg, tZOD, pAOD, bsCfg.antPolarAngles[1]);
    let tZOA_r = tZOA * DEG2RAD;
    let pAOA_r = pAOA * DEG2RAD;
    let tZOD_r = tZOD * DEG2RAD;
    let pAOD_r = pAOD * DEG2RAD;
    let rRx = vec3f(sin(tZOA_r) * cos(pAOA_r), sin(tZOA_r) * sin(pAOA_r), cos(tZOA_r));
    let rTx = vec3f(sin(tZOD_r) * cos(pAOD_r), sin(tZOD_r) * sin(pAOD_r), cos(tZOD_r));
    lr_field[base + 4u] = vec2f(rRx.x, rRx.y);
    lr_field[base + 5u] = vec2f(rRx.z, rTx.x);
    lr_field[base + 6u] = vec2f(rTx.y, rTx.z);
    if cr != MAT_FIELD_PRE_LOS {
        let pol_link_base = lsp * PACKED_LINK_STRIDE;
        let xpr = mat_packed_in[pol_link_base + PACKED_OFF_XPR + cr];
        let rph_off = pol_link_base + PACKED_OFF_RNDP + cr * 4u;
        let sqrt_kappa = sqrt(max(xpr, 1e-10));
        let ph0 = mat_packed_in[rph_off] * DEG2RAD;
        let ph1 = mat_packed_in[rph_off + 1u] * DEG2RAD;
        let ph2 = mat_packed_in[rph_off + 2u] * DEG2RAD;
        let ph3 = mat_packed_in[rph_off + 3u] * DEG2RAD;
        lr_field[base + 7u] = cexp_j(ph0);
        lr_field[base + 8u] = vec2f(cos(ph1) / sqrt_kappa, sin(ph1) / sqrt_kappa);
        lr_field[base + 9u] = vec2f(cos(ph2) / sqrt_kappa, sin(ph2) / sqrt_kappa);
        lr_field[base + 10u] = cexp_j(ph3);
    }
}

// Port-side steering sums per polarisation for one ray direction.
// The panel's bearing and downtilt rotation (cos a, sin a, cos b, sin b),
// evaluated once per thread rather than once per element and ray.
fn lr_panel_rot(cfg: AntPanelConfig) -> vec4f
{
    let a = cfg.bearing_deg * DEG2RAD;
    let b = cfg.downtilt_deg * DEG2RAD;
    return vec4f(cos(a), sin(a), cos(b), sin(b));
}

// mat_elem_pos with the panel rotation given.
fn lr_elem_pos(cfg: AntPanelConfig, rot: vec4f, elem_idx: u32) -> vec3f
{
    let M = cfg.antSize[2];
    let N = cfg.antSize[3];
    let MN = M * N;
    let local = select(elem_idx, elem_idx - MN, elem_idx >= MN);
    let row = local / N;
    let col = local % N;
    let yp = f32(col) * cfg.antSpacing[2];
    let zp = f32(row) * cfg.antSpacing[3];
    return vec3f(-rot.y * yp + rot.x * rot.w * zp, rot.x * yp + rot.y * rot.w * zp, rot.z * zp);
}

fn lr_side_sums(cfg: AntPanelConfig,
                rot: vec4f,
                r: vec3f,
                mapOff: u32,
                wOff: u32,
                n: u32) -> array<vec2f, 2>
{
    var acc: array<vec2f, 2>;
    acc[0] = vec2f(0.0, 0.0);
    acc[1] = vec2f(0.0, 0.0);
    for (var k = 0u; k < n; k++)
    {
        let e = lr_mm[mapOff + k];
        let d = lr_elem_pos(cfg, rot, e);
        let ph = cexp_j(TWO_PI * dot(r, d));
        let w = lr_w[wOff + k];
        let v = vec2f(w.x * ph.x - w.y * ph.y, w.x * ph.y + w.y * ph.x);
        if (mat_pol_idx(cfg, e) == 0u)
        {
            acc[0] += v;
        }
        else
        {
            acc[1] += v;
        }
    }
    return acc;
}

@compute @workgroup_size(64)
fn lt_ray_kernel(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>)
{
    let idx = (wg.y * lr_par.wg_x + wg.x) * 64u + li.x;
    // One thread per (request, page, transmit port): it reads each ray's
    // field entry once and serves every receive port, so the table traffic is
    // per port, not per port pair.
    let per_req = lr_par.max_pages * lr_par.max_pp;
    if (idx >= lr_par.n_req * per_req)
    {
        return;
    }
    let r = idx / per_req;
    let rem = idx % per_req;
    let page = rem / lr_par.max_pp;
    let sp = rem % lr_par.max_pp;
    let mb = r * LR_META_STRIDE;
    let lsp = lr_mm[mb];
    let cid = lr_mm[mb + 1u];
    let uid = lr_mm[mb + 2u];
    let ltOff = lr_mm[mb + 3u];
    let uPorts = lr_mm[mb + 4u];
    let sPorts = lr_mm[mb + 5u];
    let uPE = lr_mm[mb + 6u];
    let sPE = lr_mm[mb + 7u];
    let rev = lr_mm[mb + 8u];
    let mapsBase = lr_par.n_req * LR_META_STRIDE + lr_mm[mb + 9u];
    let wOff = lr_mm[mb + 10u];
    if (sp >= sPorts || uPorts > LR_MAX_RX_PORTS)
    {
        return;
    }

    let lk = mat_buf_link[lsp];
    let cp = mat_buf_cluster[lsp];
    let n_red = cp.nCluster;
    let n_overall = select(n_red + 2u, n_red + 4u, cp.strongest2[0] != cp.strongest2[1]);
    if (page >= n_overall)
    {
        return;
    }
    let cell = mat_buf_cell[cid];
    let ut = mat_buf_ut[uid];
    let bsCfg = mat_buf_antCfg[cell.antPanelIdx];
    let utCfg = mat_buf_antCfg[ut.antPanelIdx];
    let bsRot = lr_panel_rot(bsCfg);
    let utRot = lr_panel_rot(utCfg);

    // Same page -> (source cluster, ray filter) rule as the matrix kernel.
    let c1 = cp.strongest2[0];
    let c2 = cp.strongest2[1];
    let minStr = min(c1, c2);
    let maxStr = max(c1, c2);
    var src_cluster: u32 = 0u;
    var ray_flt: u32 = 0u;
    if page < n_red {
        src_cluster = page;
        ray_flt = select(0u, 1u, page == c1 || page == c2);
    } else if page == n_red {
        src_cluster = minStr; ray_flt = 2u;
    } else if page == n_red + 1u {
        src_cluster = minStr; ray_flt = 3u;
    } else if page == n_red + 2u {
        src_cluster = maxStr; ray_flt = 2u;
    } else {
        src_cluster = maxStr; ray_flt = 3u;
    }

    let sMapOff = lr_par.n_req * LR_META_STRIDE + lr_mm[mb + 15u] + sp * sPE;
    let sWOff = wOff + uPE;
    let n_rays = lr_par.n_rays;
    let cluster_scale = sqrt(cp.powers[src_cluster] / f32(n_rays));
    let wl = lr_mm[mb + 14u];
    let field_link = wl * MAT_FIELD_PRE_CR;

    var acc: array<vec2f, LR_MAX_RX_PORTS>;
    for (var up = 0u; up < uPorts; up++)
    {
        acc[up] = vec2f(0.0, 0.0);
    }
    // Per-ray Doppler (7.6.6): phase + rate * (now - last refresh) of each ray.
    let rd_dt = lr_par.now_sec - lr_state[lsp].rayTime;
    for (var m = 0u; m < n_rays; m++)
    {
        if !mat_ray_passes_filter(m, ray_flt) { continue; }
        let cr = src_cluster * MAX_RAYS + m;
        var ray_rot = vec2f(1.0, 0.0);
        if (lr_par.ray_dop != 0u)
        {
            ray_rot = cexp_j(lr_state[lsp].rayPhase[cr] + lr_state[lsp].rayRate[cr] * rd_dt);
        }
        let fp = (field_link + cr) * MAT_FIELD_PRE_STRIDE;
        let Frx0 = lr_field[fp];
        let Frx1 = lr_field[fp + 1u];
        let Ftx0 = lr_field[fp + 2u];
        let Ftx1 = lr_field[fp + 3u];
        let g0 = lr_field[fp + 4u];
        let g1 = lr_field[fp + 5u];
        let g2 = lr_field[fp + 6u];
        let rRx = vec3f(g0.x, g0.y, g1.x);
        let rTx = vec3f(g1.y, g2.x, g2.y);
        let t200 = lr_field[fp + 7u];
        let t201 = lr_field[fp + 8u];
        let t210 = lr_field[fp + 9u];
        let t211 = lr_field[fp + 10u];

        let B = lr_side_sums(bsCfg, bsRot, rTx, sMapOff, sWOff, sPE);
        let Tt = B[0] * Ftx0.x + B[1] * Ftx1.x;
        let Tp = B[0] * Ftx0.y + B[1] * Ftx1.y;
        // Transmit side folded into the polarisation terms once per ray.
        let ct = cmul(ray_rot, cadd(cmul(t200, Tt), cmul(t201, Tp))); // multiplies R_theta
        let cp2 = cmul(ray_rot, cadd(cmul(t210, Tt), cmul(t211, Tp))); // multiplies R_phi
        for (var up = 0u; up < uPorts; up++)
        {
            let A = lr_side_sums(utCfg, utRot, rRx, mapsBase + up * uPE, wOff, uPE);
            let Rt = A[0] * Frx0.x + A[1] * Frx1.x;
            let Rp = A[0] * Frx0.y + A[1] * Frx1.y;
            acc[up] += cadd(cmul(Rt, ct), cmul(Rp, cp2));
        }
    }
    var atten1 = 1.0;

    var losOn = false;
    var attenK = 0.0;
    var term7 = vec2f(1.0, 0.0);
    var Rt_los: array<vec2f, LR_MAX_RX_PORTS>;
    var Rp_los: array<vec2f, LR_MAX_RX_PORTS>;
    var Tt_los = vec2f(0.0, 0.0);
    var Tp_los = vec2f(0.0, 0.0);
    if lk.losInd != 0u {
        let k_lin = lk.K; // 0 on O2I links: no LOS term
        atten1 = sqrt(1.0 / (k_lin + 1.0));
        attenK = sqrt(k_lin / (k_lin + 1.0));
        if page == 0u && lr_par.lambda0 > 0.0 {
            losOn = true;
            let fp = (field_link + MAT_FIELD_PRE_LOS) * MAT_FIELD_PRE_STRIDE;
            let Frx0 = lr_field[fp];
            let Frx1 = lr_field[fp + 1u];
            let Ftx0 = lr_field[fp + 2u];
            let Ftx1 = lr_field[fp + 3u];
            let g0 = lr_field[fp + 4u];
            let g1 = lr_field[fp + 5u];
            let g2 = lr_field[fp + 6u];
            let rRx = vec3f(g0.x, g0.y, g1.x);
            let rTx = vec3f(g1.y, g2.x, g2.y);
            let B = lr_side_sums(bsCfg, bsRot, rTx, sMapOff, sWOff, sPE);
            Tt_los = B[0] * Ftx0.x + B[1] * Ftx1.x;
            Tp_los = B[0] * Ftx0.y + B[1] * Ftx1.y;
            term7 = cexp_cyc(-lk.d3d / lr_par.lambda0);
            if (lr_par.ray_dop != 0u)
            {
                term7 = cmul(term7, cexp_j(lr_state[lsp].rayPhase[RAYDOP_LOS] +
                                           lr_state[lsp].rayRate[RAYDOP_LOS] * rd_dt));
            }
            for (var up = 0u; up < uPorts; up++)
            {
                let A = lr_side_sums(utCfg, utRot, rRx, mapsBase + up * uPE, wOff, uPE);
                Rt_los[up] = A[0] * Frx0.x + A[1] * Frx1.x;
                Rp_los[up] = A[0] * Frx0.y + A[1] * Frx1.y;
            }
        }
    }

    for (var up = 0u; up < uPorts; up++)
    {
        var val = acc[up] * cluster_scale * atten1;
        if (losOn)
        {
            // [1 0; 0 -1] polarisation matrix: R_theta T_theta - R_phi T_phi.
            let pol_combo = cmul(Rt_los[up], Tt_los) - cmul(Rp_los[up], Tp_los);
            val = val + attenK * cmul(pol_combo, term7);
        }
        // Caller-oriented flat index (rx + nRx*tx), as lt_gen_kernel.
        let outIdx = select(up + uPorts * sp, sp + sPorts * up, rev != 0u);
        lr_out[ltOff + page * uPorts * sPorts + outIdx] = val;
    }
}
