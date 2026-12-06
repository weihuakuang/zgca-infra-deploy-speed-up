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

// Direct device-to-device kernel across all active blocks [skip, total_blocks).
// Grid: (active_blocks, nl * kv_size), Block: (256)
template <typename VecT, bool RETRIEVE, int LAYOUT>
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
    int vecs_per_head) {
  const int flat_block = skip_blocks + static_cast<int>(blockIdx.x);
  const int plane_idx = static_cast<int>(blockIdx.y);
  const int k_or_v = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx / nl) : 0;
  const int layer_idx = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx % nl) : plane_idx;

  const int obj_idx = flat_block / blocks_per_obj;
  const int blk_in_obj = flat_block % blocks_per_obj;
  const int64_t eng_blk = block_ids[flat_block];

  const size_t vecs_per_token = static_cast<size_t>(nh) * vecs_per_head;
  const size_t vecs_per_block = static_cast<size_t>(bs) * vecs_per_token;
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

  const int total_vecs = static_cast<int>(vecs_per_block);
  const int head_block_vecs = bs * vecs_per_head;
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  // Unrolled 4x ILP loop: consecutive threads access contiguous VecT in chunk
  // AND contiguous cache-line-sized VecT slices per (head, token) in engine.
  int i = tid;
  for (; i + 3 * stride < total_vecs; i += 4 * stride) {
    int i0 = i;
    int i1 = i + stride;
    int i2 = i + 2 * stride;
    int i3 = i + 3 * stride;

    int v0 = i0 % vecs_per_head; int ht0 = i0 / vecs_per_head;
    int h0 = ht0 % nh;           int t0 = ht0 / nh;
    int e0 = h0 * head_block_vecs + t0 * vecs_per_head + v0;

    int v1 = i1 % vecs_per_head; int ht1 = i1 / vecs_per_head;
    int h1 = ht1 % nh;           int t1 = ht1 / nh;
    int e1 = h1 * head_block_vecs + t1 * vecs_per_head + v1;

    int v2 = i2 % vecs_per_head; int ht2 = i2 / vecs_per_head;
    int h2 = ht2 % nh;           int t2 = ht2 / nh;
    int e2 = h2 * head_block_vecs + t2 * vecs_per_head + v2;

    int v3 = i3 % vecs_per_head; int ht3 = i3 / vecs_per_head;
    int h3 = ht3 % nh;           int t3 = ht3 / nh;
    int e3 = h3 * head_block_vecs + t3 * vecs_per_head + v3;

    if constexpr (RETRIEVE) {
      VecT r0 = ld_vec(chunk_base + i0);
      VecT r1 = ld_vec(chunk_base + i1);
      VecT r2 = ld_vec(chunk_base + i2);
      VecT r3 = ld_vec(chunk_base + i3);
      st_vec(eng_base + e0, r0);
      st_vec(eng_base + e1, r1);
      st_vec(eng_base + e2, r2);
      st_vec(eng_base + e3, r3);
    } else {
      VecT r0 = ld_vec(eng_base + e0);
      VecT r1 = ld_vec(eng_base + e1);
      VecT r2 = ld_vec(eng_base + e2);
      VecT r3 = ld_vec(eng_base + e3);
      st_vec(chunk_base + i0, r0);
      st_vec(chunk_base + i1, r1);
      st_vec(chunk_base + i2, r2);
      st_vec(chunk_base + i3, r3);
    }
  }
  for (; i < total_vecs; i += stride) {
    int v = i % vecs_per_head;
    int ht = i / vecs_per_head;
    int h = ht % nh;
    int t = ht / nh;
    int e = h * head_block_vecs + t * vecs_per_head + v;
    if constexpr (RETRIEVE) {
      st_vec(eng_base + e, ld_vec(chunk_base + i));
    } else {
      st_vec(chunk_base + i, ld_vec(eng_base + e));
    }
  }
}

// Device-only staging kernel for host transfers:
// Packs/unpacks planes [plane_start, plane_start + tile_planes) and
// blocks [obj_blk_start, obj_blk_start + tile_blocks) of ONE object into/from
// contiguous device_scratch of layout [tile_planes, tile_blocks, bs, nh, hs].
// Grid: (tile_blocks, tile_planes), Block: (256)
template <typename VecT, bool RETRIEVE, int LAYOUT>
__global__ void scratch_stage_kernel(
    VecT* __restrict__ scratch_base,
    VecT* const* __restrict__ paged_layer_ptrs,
    const int64_t* __restrict__ block_ids,
    int flat_block_start,
    int tile_blocks,
    int plane_start,
    int nl,
    int nb,
    int bs,
    int nh,
    int vecs_per_head) {
  const int local_b = static_cast<int>(blockIdx.x);
  const int local_p = static_cast<int>(blockIdx.y);
  const int flat_block = flat_block_start + local_b;
  const int plane_idx = plane_start + local_p;

  const int k_or_v = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx / nl) : 0;
  const int layer_idx = (LAYOUT == LMC_LAYOUT_SPLIT_HND) ? (plane_idx % nl) : plane_idx;

  const int64_t eng_blk = block_ids[flat_block];

  const size_t vecs_per_token = static_cast<size_t>(nh) * vecs_per_head;
  const size_t vecs_per_block = static_cast<size_t>(bs) * vecs_per_token;

  VecT* __restrict__ s_base =
      scratch_base +
      (static_cast<size_t>(local_p) * tile_blocks + static_cast<size_t>(local_b)) * vecs_per_block;

  VecT* __restrict__ layer_base = paged_layer_ptrs[layer_idx];
  size_t eng_block_off = static_cast<size_t>(eng_blk) * vecs_per_block;
  if constexpr (LAYOUT == LMC_LAYOUT_SPLIT_HND) {
    eng_block_off += static_cast<size_t>(k_or_v) * static_cast<size_t>(nb) * vecs_per_block;
  }
  VecT* __restrict__ eng_base = layer_base + eng_block_off;

  const int total_vecs = static_cast<int>(vecs_per_block);
  const int head_block_vecs = bs * vecs_per_head;
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  int i = tid;
  for (; i + 3 * stride < total_vecs; i += 4 * stride) {
    int i0 = i;
    int i1 = i + stride;
    int i2 = i + 2 * stride;
    int i3 = i + 3 * stride;

    int v0 = i0 % vecs_per_head; int ht0 = i0 / vecs_per_head;
    int h0 = ht0 % nh;           int t0 = ht0 / nh;
    int e0 = h0 * head_block_vecs + t0 * vecs_per_head + v0;

    int v1 = i1 % vecs_per_head; int ht1 = i1 / vecs_per_head;
    int h1 = ht1 % nh;           int t1 = ht1 / nh;
    int e1 = h1 * head_block_vecs + t1 * vecs_per_head + v1;

    int v2 = i2 % vecs_per_head; int ht2 = i2 / vecs_per_head;
    int h2 = ht2 % nh;           int t2 = ht2 / nh;
    int e2 = h2 * head_block_vecs + t2 * vecs_per_head + v2;

    int v3 = i3 % vecs_per_head; int ht3 = i3 / vecs_per_head;
    int h3 = ht3 % nh;           int t3 = ht3 / nh;
    int e3 = h3 * head_block_vecs + t3 * vecs_per_head + v3;

    if constexpr (RETRIEVE) {
      VecT r0 = ld_vec(s_base + i0);
      VecT r1 = ld_vec(s_base + i1);
      VecT r2 = ld_vec(s_base + i2);
      VecT r3 = ld_vec(s_base + i3);
      st_vec(eng_base + e0, r0);
      st_vec(eng_base + e1, r1);
      st_vec(eng_base + e2, r2);
      st_vec(eng_base + e3, r3);
    } else {
      VecT r0 = ld_vec(eng_base + e0);
      VecT r1 = ld_vec(eng_base + e1);
      VecT r2 = ld_vec(eng_base + e2);
      VecT r3 = ld_vec(eng_base + e3);
      st_vec(s_base + i0, r0);
      st_vec(s_base + i1, r1);
      st_vec(s_base + i2, r2);
      st_vec(s_base + i3, r3);
    }
  }
  for (; i < total_vecs; i += stride) {
    int v = i % vecs_per_head;
    int ht = i / vecs_per_head;
    int h = ht % nh;
    int t = ht / nh;
    int e = h * head_block_vecs + t * vecs_per_head + v;
    if constexpr (RETRIEVE) {
      st_vec(eng_base + e, ld_vec(s_base + i));
    } else {
      st_vec(s_base + i, ld_vec(eng_base + e));
    }
  }
}

template <typename VecT, bool RETRIEVE, int LAYOUT>
void run_device_direct(const TransferParams* p, cudaStream_t stream) {
  const int active_blocks = p->total_blocks - p->skip_prefix_n_blocks;
  if (active_blocks <= 0) return;

  ChunkPtrs4<VecT> chunks;
  for (int i = 0; i < 4; ++i) {
    chunks.ptrs[i] = (i < p->num_objects)
                         ? reinterpret_cast<VecT*>(p->chunk_ptrs[i])
                         : nullptr;
  }
  VecT* const* paged_ptrs = reinterpret_cast<VecT* const*>(p->paged_layer_ptrs);
  const int vecs_per_head = (p->hs * p->element_size) / static_cast<int>(sizeof(VecT));
  const int total_planes = p->kv_size * p->nl;

  dim3 grid(static_cast<unsigned>(active_blocks), static_cast<unsigned>(total_planes));
  dim3 block(256);
  device_direct_kernel<VecT, RETRIEVE, LAYOUT><<<grid, block, 0, stream>>>(
      chunks, paged_ptrs, p->block_ids,
      p->skip_prefix_n_blocks, p->blocks_per_object,
      p->nl, p->nb, p->bs, p->nh, vecs_per_head);
}

template <typename VecT, bool RETRIEVE, int LAYOUT>
void run_host_staged_dma(const TransferParams* p, cudaStream_t stream) {
  const int active_total = p->total_blocks - p->skip_prefix_n_blocks;
  if (active_total <= 0) return;

  const size_t block_bytes =
      static_cast<size_t>(p->bs) * static_cast<size_t>(p->nh) *
      static_cast<size_t>(p->hs) * static_cast<size_t>(p->element_size);
  const size_t scratch_bytes =
      (p->device_scratch != nullptr && p->device_scratch_bytes > 0)
          ? static_cast<size_t>(p->device_scratch_bytes)
          : 0;

  // Fallback to direct UVA if scratch cannot hold even a single block.
  if (scratch_bytes < block_bytes) {
    run_device_direct<VecT, RETRIEVE, LAYOUT>(p, stream);
    return;
  }

  VecT* scratch = reinterpret_cast<VecT*>(p->device_scratch);
  VecT* const* paged_ptrs = reinterpret_cast<VecT* const*>(p->paged_layer_ptrs);
  const int vecs_per_head = (p->hs * p->element_size) / static_cast<int>(sizeof(VecT));
  const int total_planes = p->kv_size * p->nl;
  const int bpo = p->blocks_per_object;
  const size_t full_plane_bytes = static_cast<size_t>(bpo) * block_bytes;

  for (int o = 0; o < p->num_objects; ++o) {
    const int obj_flat_base = o * bpo;
    int b_start = p->skip_prefix_n_blocks - obj_flat_base;
    if (b_start < 0) b_start = 0;
    if (b_start >= bpo) continue;
    const int active_b = bpo - b_start;
    const size_t active_plane_bytes = static_cast<size_t>(active_b) * block_bytes;
    uint8_t* host_obj = reinterpret_cast<uint8_t*>(p->chunk_ptrs[o]);

    if (active_plane_bytes <= scratch_bytes) {
      // Tile across planes so each tile fits in device_scratch.
      int max_planes = static_cast<int>(scratch_bytes / active_plane_bytes);
      if (max_planes < 1) max_planes = 1;
      if (max_planes > total_planes) max_planes = total_planes;

      for (int p0 = 0; p0 < total_planes; p0 += max_planes) {
        int tp = total_planes - p0;
        if (tp > max_planes) tp = max_planes;

        uint8_t* host_ptr = host_obj +
                            static_cast<size_t>(p0) * full_plane_bytes +
                            static_cast<size_t>(b_start) * block_bytes;
        dim3 grid(static_cast<unsigned>(active_b), static_cast<unsigned>(tp));
        dim3 block(256);

        if constexpr (RETRIEVE) {
          if (b_start == 0) {
            cudaMemcpyAsync(scratch, host_ptr,
                            static_cast<size_t>(tp) * active_plane_bytes,
                            cudaMemcpyHostToDevice, stream);
          } else {
            cudaMemcpy2DAsync(scratch, active_plane_bytes,
                              host_ptr, full_plane_bytes,
                              active_plane_bytes, static_cast<size_t>(tp),
                              cudaMemcpyHostToDevice, stream);
          }
          scratch_stage_kernel<VecT, true, LAYOUT><<<grid, block, 0, stream>>>(
              scratch, paged_ptrs, p->block_ids,
              obj_flat_base + b_start, active_b, p0,
              p->nl, p->nb, p->bs, p->nh, vecs_per_head);
        } else {
          scratch_stage_kernel<VecT, false, LAYOUT><<<grid, block, 0, stream>>>(
              scratch, paged_ptrs, p->block_ids,
              obj_flat_base + b_start, active_b, p0,
              p->nl, p->nb, p->bs, p->nh, vecs_per_head);
          if (b_start == 0) {
            cudaMemcpyAsync(host_ptr, scratch,
                            static_cast<size_t>(tp) * active_plane_bytes,
                            cudaMemcpyDeviceToHost, stream);
          } else {
            cudaMemcpy2DAsync(host_ptr, full_plane_bytes,
                              scratch, active_plane_bytes,
                              active_plane_bytes, static_cast<size_t>(tp),
                              cudaMemcpyDeviceToHost, stream);
          }
        }
      }
    } else {
      // Extreme case: a single plane exceeds scratch_bytes -> tile blocks within each plane.
      int max_blocks = static_cast<int>(scratch_bytes / block_bytes);
      if (max_blocks < 1) max_blocks = 1;
      for (int p0 = 0; p0 < total_planes; ++p0) {
        for (int b_off = 0; b_off < active_b; b_off += max_blocks) {
          int tb = active_b - b_off;
          if (tb > max_blocks) tb = max_blocks;
          const size_t chunk_bytes = static_cast<size_t>(tb) * block_bytes;
          uint8_t* host_ptr = host_obj +
                              static_cast<size_t>(p0) * full_plane_bytes +
                              static_cast<size_t>(b_start + b_off) * block_bytes;
          dim3 grid(static_cast<unsigned>(tb), 1);
          dim3 block(256);
          if constexpr (RETRIEVE) {
            cudaMemcpyAsync(scratch, host_ptr, chunk_bytes,
                            cudaMemcpyHostToDevice, stream);
            scratch_stage_kernel<VecT, true, LAYOUT><<<grid, block, 0, stream>>>(
                scratch, paged_ptrs, p->block_ids,
                obj_flat_base + b_start + b_off, tb, p0,
                p->nl, p->nb, p->bs, p->nh, vecs_per_head);
          } else {
            scratch_stage_kernel<VecT, false, LAYOUT><<<grid, block, 0, stream>>>(
                scratch, paged_ptrs, p->block_ids,
                obj_flat_base + b_start + b_off, tb, p0,
                p->nl, p->nb, p->bs, p->nh, vecs_per_head);
            cudaMemcpyAsync(host_ptr, scratch, chunk_bytes,
                            cudaMemcpyDeviceToHost, stream);
          }
        }
      }
    }
  }
}

template <typename VecT>
void dispatch_typed(const TransferParams* p, cudaStream_t stream) {
  const bool is_retrieve = (p->direction == LMC_DIR_RETRIEVE);
  const bool is_host = (p->chunk_side_is_host != 0);
  if (p->layout == LMC_LAYOUT_SPLIT_HND) {
    if (is_host) {
      if (is_retrieve) {
        run_host_staged_dma<VecT, true, LMC_LAYOUT_SPLIT_HND>(p, stream);
      } else {
        run_host_staged_dma<VecT, false, LMC_LAYOUT_SPLIT_HND>(p, stream);
      }
    } else {
      if (is_retrieve) {
        run_device_direct<VecT, true, LMC_LAYOUT_SPLIT_HND>(p, stream);
      } else {
        run_device_direct<VecT, false, LMC_LAYOUT_SPLIT_HND>(p, stream);
      }
    }
  } else if (p->layout == LMC_LAYOUT_FUSED_HND) {
    if (is_host) {
      if (is_retrieve) {
        run_host_staged_dma<VecT, true, LMC_LAYOUT_FUSED_HND>(p, stream);
      } else {
        run_host_staged_dma<VecT, false, LMC_LAYOUT_FUSED_HND>(p, stream);
      }
    } else {
      if (is_retrieve) {
        run_device_direct<VecT, true, LMC_LAYOUT_FUSED_HND>(p, stream);
      } else {
        run_device_direct<VecT, false, LMC_LAYOUT_FUSED_HND>(p, stream);
      }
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
