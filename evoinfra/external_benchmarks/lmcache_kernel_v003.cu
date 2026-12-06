#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "transfer_abi.h"

namespace {

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* addr) {
  uint4 val;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(addr));
  return val;
}

__device__ __forceinline__ void st_cs_u4(uint4* addr, uint4 val) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
}

template <typename VecT>
__device__ __forceinline__ VecT ld_vec(const VecT* p) {
  if constexpr (std::is_same_v<VecT, uint4>) {
    return ld_cs_u4(p);
  } else {
    return *p;
  }
}

template <typename VecT>
__device__ __forceinline__ void st_vec(VecT* p, VecT v) {
  if constexpr (std::is_same_v<VecT, uint4>) {
    st_cs_u4(p, v);
  } else {
    *p = v;
  }
}

template <typename VecT>
struct ChunkPtrs4 {
  VecT* ptrs[4];
};

struct ObjectTileDesc {
  int flat_block_start;   // flat block index in [0, total_blocks)
  int active_blocks;      // number of active blocks in this object tile
  size_t scratch_vec_off; // starting VecT offset inside device_scratch
};

struct MultiObjStagePlan {
  ObjectTileDesc objs[4];
  int num_active_objs;
  int total_active_blocks;
};

__host__ __device__ __forceinline__ int log2_pow2(int x) {
  int s = 0;
  while ((1 << s) < x) ++s;
  return s;
}

// Fast block copy helper with zero integer division on the hot path.
// Specialized for nh == 1 (identity layout -> pure linear copy!) vs nh > 1.
template <typename VecT, bool RETRIEVE, bool NH_EQ_1>
__device__ __forceinline__ void copy_one_block_fast(
    VecT* __restrict__ chunk_base,
    VecT* __restrict__ eng_base,
    int bs,
    int nh,
    int vecs_per_head,
    int vph_shift,
    int vph_mask) {
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  if constexpr (NH_EQ_1) {
    const int total_vecs = bs * vecs_per_head;
    int i = tid;
    #pragma unroll
    for (; i + 3 * stride < total_vecs; i += 4 * stride) {
      if constexpr (RETRIEVE) {
        VecT r0 = ld_vec(chunk_base + i);
        VecT r1 = ld_vec(chunk_base + i + stride);
        VecT r2 = ld_vec(chunk_base + i + 2 * stride);
        VecT r3 = ld_vec(chunk_base + i + 3 * stride);
        st_vec(eng_base + i, r0);
        st_vec(eng_base + i + stride, r1);
        st_vec(eng_base + i + 2 * stride, r2);
        st_vec(eng_base + i + 3 * stride, r3);
      } else {
        VecT r0 = ld_vec(eng_base + i);
        VecT r1 = ld_vec(eng_base + i + stride);
        VecT r2 = ld_vec(eng_base + i + 2 * stride);
        VecT r3 = ld_vec(eng_base + i + 3 * stride);
        st_vec(chunk_base + i, r0);
        st_vec(chunk_base + i + stride, r1);
        st_vec(chunk_base + i + 2 * stride, r2);
        st_vec(chunk_base + i + 3 * stride, r3);
      }
    }
    for (; i < total_vecs; i += stride) {
      if constexpr (RETRIEVE) {
        st_vec(eng_base + i, ld_vec(chunk_base + i));
      } else {
        st_vec(chunk_base + i, ld_vec(eng_base + i));
      }
    }
  } else {
    // General nh > 1: engine is [NH, BS, vecs_per_head], chunk is [BS, NH, vecs_per_head].
    // Map threads to (h, t, v) with v varying fastest so both sides hit full cache lines.
    const int head_block_vecs = bs * vecs_per_head;
    const int token_vecs = nh * vecs_per_head;
    const int total_ht = bs * nh;
    const bool is_pow2_vph = (vph_mask >= 0);

    if (is_pow2_vph) {
      const int v = tid & vph_mask;
      const int ht0 = tid >> vph_shift;
      const int ht_stride = stride >> vph_shift;

      // Avoid modulo by advancing (t, h) or computing cleanly when ht_stride is small
      for (int ht = ht0; ht < total_ht; ht += ht_stride) {
        const int t = ht / nh;
        const int h = ht - t * nh;
        const int c_off = t * token_vecs + h * vecs_per_head + v;
        const int e_off = h * head_block_vecs + t * vecs_per_head + v;
        if constexpr (RETRIEVE) {
          st_vec(eng_base + e_off, ld_vec(chunk_base + c_off));
        } else {
          st_vec(chunk_base + c_off, ld_vec(eng_base + e_off));
        }
      }
    } else {
      const int total_vecs = total_ht * vecs_per_head;
      for (int i = tid; i < total_vecs; i += stride) {
        const int v = i % vecs_per_head;
        const int ht = i / vecs_per_head;
        const int t = ht / nh;
        const int h = ht - t * nh;
        const int e_off = h * head_block_vecs + t * vecs_per_head + v;
        if constexpr (RETRIEVE) {
          st_vec(eng_base + e_off, ld_vec(chunk_base + i));
        } else {
          st_vec(chunk_base + i, ld_vec(eng_base + e_off));
        }
      }
    }
  }
}

// Device-to-device direct kernel (128 threads/CTA -> 4x ILP on 8 KiB blocks, high occupancy).
// Grid: (active_blocks, total_planes)
template <typename VecT, bool RETRIEVE, int LAYOUT, bool NH_EQ_1>
__global__ void device_direct_kernel(
    ChunkPtrs4<VecT> chunks,
    VecT* const* __restrict__ paged_layer_ptrs,
    const int64_t* __restrict__ block_ids,
    int skip_blocks,
    int blocks_per_obj,
    int nl,
    int nb,
    int bs,
    int nh,
    int vecs_per_head,
    int vph_shift,
    int vph_mask) {
  const int flat_block = skip_blocks + static_cast<int>(blockIdx.x);
  const int plane_idx = static_cast<int>(blockIdx.y);
  const int k_or_v = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx / nl) : 0;
  const int layer_idx = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx - k_or_v * nl) : plane_idx;

  const int obj_idx = flat_block / blocks_per_obj;
  const int blk_in_obj = flat_block - obj_idx * blocks_per_obj;
  const int64_t eng_blk = block_ids[flat_block];

  const size_t vecs_per_block = static_cast<size_t>(bs) * nh * vecs_per_head;
  const size_t vecs_per_plane_obj = static_cast<size_t>(blocks_per_obj) * vecs_per_block;

  VecT* __restrict__ chunk_base =
      chunks.ptrs[obj_idx] +
      static_cast<size_t>(plane_idx) * vecs_per_plane_obj +
      static_cast<size_t>(blk_in_obj) * vecs_per_block;

  VecT* __restrict__ layer_base = paged_layer_ptrs[layer_idx];
  size_t eng_block_off = static_cast<size_t>(eng_blk) * vecs_per_block;
  if constexpr (LAYOUT == LMC_LAYOUT_SPLIT_HND) {
    eng_block_off += static_cast<size_t>(k_or_v) * static_cast<size_t>(nb) * vecs_per_block;
  }
  VecT* __restrict__ eng_base = layer_base + eng_block_off;

  copy_one_block_fast<VecT, RETRIEVE, NH_EQ_1>(
      chunk_base, eng_base, bs, nh, vecs_per_head, vph_shift, vph_mask);
}

// Persistent small-grid fused staging kernel across ALL 1..4 objects in ONE launch!
// Designed so host staging finishes in a tiny SM footprint (low foreground_loss on overlap!)
// and avoids multiple kernel/DMA roundtrips across objects.
template <typename VecT, bool RETRIEVE, int LAYOUT, bool NH_EQ_1>
__global__ void fused_scratch_stage_kernel(
    VecT* __restrict__ scratch_base,
    VecT* const* __restrict__ paged_layer_ptrs,
    const int64_t* __restrict__ block_ids,
    MultiObjStagePlan plan,
    int plane_start,
    int tile_planes,
    int nl,
    int nb,
    int bs,
    int nh,
    int vecs_per_head,
    int vph_shift,
    int vph_mask) {
  const size_t vecs_per_block = static_cast<size_t>(bs) * nh * vecs_per_head;
  const int total_items = tile_planes * plan.total_active_blocks;

  for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
    const int local_p = item / plan.total_active_blocks;
    int blk_rem = item - local_p * plan.total_active_blocks;

    // Locate which object tile owns blk_rem (at most 4 objects -> tiny unrolled scan)
    int o = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < plan.num_active_objs) {
        if (blk_rem < plan.objs[k].active_blocks) {
          o = k;
          break;
        }
        blk_rem -= plan.objs[k].active_blocks;
      }
    }

    const ObjectTileDesc& desc = plan.objs[o];
    const int flat_block = desc.flat_block_start + blk_rem;
    const int plane_idx = plane_start + local_p;

    const int k_or_v = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx / nl) : 0;
    const int layer_idx = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx - k_or_v * nl) : plane_idx;

    const int64_t eng_blk = block_ids[flat_block];
    VecT* __restrict__ layer_base = paged_layer_ptrs[layer_idx];
    size_t eng_block_off = static_cast<size_t>(eng_blk) * vecs_per_block;
    if constexpr (LAYOUT == LMC_LAYOUT_SPLIT_HND) {
      eng_block_off += static_cast<size_t>(k_or_v) * static_cast<size_t>(nb) * vecs_per_block;
    }
    VecT* __restrict__ eng_base = layer_base + eng_block_off;

    // Inside each object's scratch region: layout is [tile_planes, active_blocks, vecs_per_block]
    VecT* __restrict__ s_base =
        scratch_base + desc.scratch_vec_off +
        (static_cast<size_t>(local_p) * desc.active_blocks + static_cast<size_t>(blk_rem)) * vecs_per_block;

    copy_one_block_fast<VecT, RETRIEVE, NH_EQ_1>(
        s_base, eng_base, bs, nh, vecs_per_head, vph_shift, vph_mask);
  }
}

template <typename VecT, bool RETRIEVE, int LAYOUT, bool NH_EQ_1>
void launch_device_direct(const TransferParams* p, cudaStream_t stream,
                          int vecs_per_head, int vph_shift, int vph_mask) {
  const int active_blocks = p->total_blocks - p->skip_prefix_n_blocks;
  if (active_blocks <= 0) return;

  ChunkPtrs4<VecT> chunks;
  for (int i = 0; i < 4; ++i) {
    chunks.ptrs[i] = (i < p->num_objects)
                         ? reinterpret_cast<VecT*>(p->chunk_ptrs[i])
                         : nullptr;
  }
  VecT* const* paged_ptrs = reinterpret_cast<VecT* const*>(p->paged_layer_ptrs);
  const int total_planes = p->kv_size * p->nl;

  const int total_vecs = p->bs * p->nh * vecs_per_head;
  const int threads = (total_vecs <= 128) ? 64 : ((total_vecs <= 512) ? 128 : 256);

  dim3 grid(static_cast<unsigned>(active_blocks), static_cast<unsigned>(total_planes));
  dim3 block(static_cast<unsigned>(threads));
  device_direct_kernel<VecT, RETRIEVE, LAYOUT, NH_EQ_1><<<grid, block, 0, stream>>>(
      chunks, paged_ptrs, p->block_ids,
      p->skip_prefix_n_blocks, p->blocks_per_object,
      p->nl, p->nb, p->bs, p->nh, vecs_per_head, vph_shift, vph_mask);
}

template <typename VecT, bool RETRIEVE, int LAYOUT, bool NH_EQ_1>
void launch_host_fused_dma(const TransferParams* p, cudaStream_t stream,
                           int vecs_per_head, int vph_shift, int vph_mask) {
  const int active_total = p->total_blocks - p->skip_prefix_n_blocks;
  if (active_total <= 0) return;

  const size_t block_vecs = static_cast<size_t>(p->bs) * p->nh * vecs_per_head;
  const size_t block_bytes = block_vecs * sizeof(VecT);
  const size_t scratch_bytes =
      (p->device_scratch != nullptr && p->device_scratch_bytes > 0)
          ? static_cast<size_t>(p->device_scratch_bytes)
          : 0;

  if (scratch_bytes < block_bytes) {
    launch_device_direct<VecT, RETRIEVE, LAYOUT, NH_EQ_1>(p, stream, vecs_per_head, vph_shift, vph_mask);
    return;
  }

  VecT* scratch = reinterpret_cast<VecT*>(p->device_scratch);
  VecT* const* paged_ptrs = reinterpret_cast<VecT* const*>(p->paged_layer_ptrs);
  const int total_planes = p->kv_size * p->nl;
  const int bpo = p->blocks_per_object;
  const size_t full_plane_bytes = static_cast<size_t>(bpo) * block_bytes;

  // Gather active objects
  int active_obj_idx[4];
  int active_b_start[4];
  int active_b_cnt[4];
  int n_act = 0;
  for (int o = 0; o < p->num_objects; ++o) {
    int b_start = p->skip_prefix_n_blocks - o * bpo;
    if (b_start < 0) b_start = 0;
    if (b_start >= bpo) continue;
    active_obj_idx[n_act] = o;
    active_b_start[n_act] = b_start;
    active_b_cnt[n_act] = bpo - b_start;
    ++n_act;
  }
  if (n_act == 0) return;

  const size_t all_objs_one_plane_bytes = static_cast<size_t>(active_total) * block_bytes;
  const int total_vecs_per_blk = static_cast<int>(block_vecs);
  const int threads = (total_vecs_per_blk <= 128) ? 64 : ((total_vecs_per_blk <= 512) ? 128 : 256);

  // Fast path: all active objects for >= 1 plane fit simultaneously in device_scratch!
  if (all_objs_one_plane_bytes <= scratch_bytes) {
    int max_planes = static_cast<int>(scratch_bytes / all_objs_one_plane_bytes);
    if (max_planes < 1) max_planes = 1;
    if (max_planes > total_planes) max_planes = total_planes;

    for (int p0 = 0; p0 < total_planes; p0 += max_planes) {
      int tp = total_planes - p0;
      if (tp > max_planes) tp = max_planes;

      MultiObjStagePlan plan;
      plan.num_active_objs = n_act;
      plan.total_active_blocks = active_total;
      size_t cur_vec_off = 0;
      for (int k = 0; k < n_act; ++k) {
        int o = active_obj_idx[k];
        plan.objs[k].flat_block_start = o * bpo + active_b_start[k];
        plan.objs[k].active_blocks = active_b_cnt[k];
        plan.objs[k].scratch_vec_off = cur_vec_off;
        cur_vec_off += static_cast<size_t>(tp) * active_b_cnt[k] * block_vecs;
      }

      // Cap CTAs for host staging so we barely perturb foreground compute on overlap!
      const int total_items = tp * active_total;
      const int max_ctas = 32;
      const int grid_x = (total_items < max_ctas) ? total_items : max_ctas;

      if constexpr (RETRIEVE) {
        for (int k = 0; k < n_act; ++k) {
          int o = active_obj_idx[k];
          int b_start = active_b_start[k];
          size_t active_plane_bytes = static_cast<size_t>(active_b_cnt[k]) * block_bytes;
          uint8_t* host_ptr = reinterpret_cast<uint8_t*>(p->chunk_ptrs[o]) +
                              static_cast<size_t>(p0) * full_plane_bytes +
                              static_cast<size_t>(b_start) * block_bytes;
          uint8_t* s_ptr = reinterpret_cast<uint8_t*>(scratch + plan.objs[k].scratch_vec_off);
          if (b_start == 0) {
            cudaMemcpyAsync(s_ptr, host_ptr, static_cast<size_t>(tp) * active_plane_bytes,
                            cudaMemcpyHostToDevice, stream);
          } else {
            cudaMemcpy2DAsync(s_ptr, active_plane_bytes, host_ptr, full_plane_bytes,
                              active_plane_bytes, static_cast<size_t>(tp),
                              cudaMemcpyHostToDevice, stream);
          }
        }
        fused_scratch_stage_kernel<VecT, true, LAYOUT, NH_EQ_1>
            <<<static_cast<unsigned>(grid_x), static_cast<unsigned>(threads), 0, stream>>>(
                scratch, paged_ptrs, p->block_ids, plan, p0, tp,
                p->nl, p->nb, p->bs, p->nh, vecs_per_head, vph_shift, vph_mask);
      } else {
        fused_scratch_stage_kernel<VecT, false, LAYOUT, NH_EQ_1>
            <<<static_cast<unsigned>(grid_x), static_cast<unsigned>(threads), 0, stream>>>(
                scratch, paged_ptrs, p->block_ids, plan, p0, tp,
                p->nl, p->nb, p->bs, p->nh, vecs_per_head, vph_shift, vph_mask);
        for (int k = 0; k < n_act; ++k) {
          int o = active_obj_idx[k];
          int b_start = active_b_start[k];
          size_t active_plane_bytes = static_cast<size_t>(active_b_cnt[k]) * block_bytes;
          uint8_t* host_ptr = reinterpret_cast<uint8_t*>(p->chunk_ptrs[o]) +
                              static_cast<size_t>(p0) * full_plane_bytes +
                              static_cast<size_t>(b_start) * block_bytes;
          uint8_t* s_ptr = reinterpret_cast<uint8_t*>(scratch + plan.objs[k].scratch_vec_off);
          if (b_start == 0) {
            cudaMemcpyAsync(host_ptr, s_ptr, static_cast<size_t>(tp) * active_plane_bytes,
                            cudaMemcpyDeviceToHost, stream);
          } else {
            cudaMemcpy2DAsync(host_ptr, full_plane_bytes, s_ptr, active_plane_bytes,
                              active_plane_bytes, static_cast<size_t>(tp),
                              cudaMemcpyDeviceToHost, stream);
          }
        }
      }
    }
  } else {
    // Fallback for huge objects (>256 MiB per plane): tile blocks per object per plane.
    int max_blocks = static_cast<int>(scratch_bytes / block_bytes);
    if (max_blocks < 1) max_blocks = 1;
    for (int k = 0; k < n_act; ++k) {
      int o = active_obj_idx[k];
      int b_start = active_b_start[k];
      int active_b = active_b_cnt[k];
      uint8_t* host_obj = reinterpret_cast<uint8_t*>(p->chunk_ptrs[o]);
      for (int p0 = 0; p0 < total_planes; ++p0) {
        for (int b_off = 0; b_off < active_b; b_off += max_blocks) {
          int tb = active_b - b_off;
          if (tb > max_blocks) tb = max_blocks;
          size_t chunk_bytes = static_cast<size_t>(tb) * block_bytes;
          uint8_t* host_ptr = host_obj +
                              static_cast<size_t>(p0) * full_plane_bytes +
                              static_cast<size_t>(b_start + b_off) * block_bytes;
          MultiObjStagePlan plan;
          plan.num_active_objs = 1;
          plan.total_active_blocks = tb;
          plan.objs[0].flat_block_start = o * bpo + b_start + b_off;
          plan.objs[0].active_blocks = tb;
          plan.objs[0].scratch_vec_off = 0;
          const int grid_x = (tb < 32) ? tb : 32;
          if constexpr (RETRIEVE) {
            cudaMemcpyAsync(scratch, host_ptr, chunk_bytes, cudaMemcpyHostToDevice, stream);
            fused_scratch_stage_kernel<VecT, true, LAYOUT, NH_EQ_1>
                <<<static_cast<unsigned>(grid_x), static_cast<unsigned>(threads), 0, stream>>>(
                    scratch, paged_ptrs, p->block_ids, plan, p0, 1,
                    p->nl, p->nb, p->bs, p->nh, vecs_per_head, vph_shift, vph_mask);
          } else {
            fused_scratch_stage_kernel<VecT, false, LAYOUT, NH_EQ_1>
                <<<static_cast<unsigned>(grid_x), static_cast<unsigned>(threads), 0, stream>>>(
                    scratch, paged_ptrs, p->block_ids, plan, p0, 1,
                    p->nl, p->nb, p->bs, p->nh, vecs_per_head, vph_shift, vph_mask);
            cudaMemcpyAsync(host_ptr, scratch, chunk_bytes, cudaMemcpyDeviceToHost, stream);
          }
        }
      }
    }
  }
}

template <typename VecT, bool RETRIEVE, int LAYOUT>
void dispatch_nh(const TransferParams* p, cudaStream_t stream) {
  const int vecs_per_head = (p->hs * p->element_size) / static_cast<int>(sizeof(VecT));
  const bool is_pow2 = (vecs_per_head > 0) && ((vecs_per_head & (vecs_per_head - 1)) == 0);
  const int vph_shift = is_pow2 ? log2_pow2(vecs_per_head) : 0;
  const int vph_mask = is_pow2 ? (vecs_per_head - 1) : -1;
  const bool is_host = (p->chunk_side_is_host != 0);

  if (p->nh == 1) {
    if (is_host) {
      launch_host_fused_dma<VecT, RETRIEVE, LAYOUT, true>(p, stream, vecs_per_head, vph_shift, vph_mask);
    } else {
      launch_device_direct<VecT, RETRIEVE, LAYOUT, true>(p, stream, vecs_per_head, vph_shift, vph_mask);
    }
  } else {
    if (is_host) {
      launch_host_fused_dma<VecT, RETRIEVE, LAYOUT, false>(p, stream, vecs_per_head, vph_shift, vph_mask);
    } else {
      launch_device_direct<VecT, RETRIEVE, LAYOUT, false>(p, stream, vecs_per_head, vph_shift, vph_mask);
    }
  }
}

template <typename VecT>
void dispatch_typed(const TransferParams* p, cudaStream_t stream) {
  const bool is_retrieve = (p->direction == LMC_DIR_RETRIEVE);
  if (p->layout == LMC_LAYOUT_SPLIT_HND) {
    if (is_retrieve) {
      dispatch_nh<VecT, true, LMC_LAYOUT_SPLIT_HND>(p, stream);
    } else {
      dispatch_nh<VecT, false, LMC_LAYOUT_SPLIT_HND>(p, stream);
    }
  } else if (p->layout == LMC_LAYOUT_FUSED_HND) {
    if (is_retrieve) {
      dispatch_nh<VecT, true, LMC_LAYOUT_FUSED_HND>(p, stream);
    } else {
      dispatch_nh<VecT, false, LMC_LAYOUT_FUSED_HND>(p, stream);
    }
  }
}

}  // namespace

extern "C" void lmcache_paged_kv_block_transfer(const TransferParams* params,
                                                cudaStream_t stream) {
  if (params == nullptr) return;
  if (params->skip_prefix_n_blocks >= params->total_blocks) return;
  const int head_bytes = params->hs * params->element_size;
  if (head_bytes % static_cast<int>(sizeof(uint4)) == 0) {
    dispatch_typed<uint4>(params, stream);
  } else if (head_bytes % static_cast<int>(sizeof(uint32_t)) == 0) {
    dispatch_typed<uint32_t>(params, stream);
  } else {
    dispatch_typed<uint16_t>(params, stream);
  }
}
