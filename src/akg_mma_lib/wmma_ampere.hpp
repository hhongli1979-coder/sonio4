/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * WMMA API Extension
 * CUDA provides an experimental PTX instruction mma.m8n8k4 which compute matrix FMA use Tensor Core
 * See detail: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions
 * This extension provides its C++ interface
 *
 * Sample:
 * #include "wmma_ampere.hpp"
 * __global__ void wmma_kernel(float *c_ptr, const half *a_ptr, const half *b_ptr) {
 *   akg::wmma::fragment<nvcuda::wmma::matrix_a, M16, N16, K32, half, nvcuda::wmma::col_major> frag_a;
 *   akg::wmma::fragment<nvcuda::wmma::matrix_b, M16, N16, K32, half, nvcuda::wmma::row_major> frag_b;
 *   akg::wmma::fragment<nvcuda::wmma::accumulator, M16, N16, K32, float> frag_c;
 *   akg::wmma::fragment<nvcuda::wmma::accumulator, M16, N16, K32, float> frag_d;
 *
 *   akg::wmma::fill_fragment(frag_c, 0.0f);
 *   akg::wmma::load_matrix_sync(frag_a, a_ptr, 16);
 *   akg::wmma::load_matrix_sync(frag_b, b_ptr, 16);
 *
 *   akg::wmma::mma_sync(frag_d, frag_a, frag_b, frag_c);
 *   akg::wmma::store_matrix_sync(c_ptr, frag_d, N, nvcuda::wmma::mem_row_major);
 * 
 *   akg::wmma::consumer_wait<N>();
 *   akg::wmma::producer_commit();
 *   akg::wmma::memcpy_async(dst_ptr, src_ptr);
 * }
 */

#ifndef __WMMA_HPP__
#define __WMMA_HPP__
#include <mma.h>
#include <cuda_fp16.h>

namespace akg {
namespace wmma {

constexpr int M32 = 32;
constexpr int M16 = 16;
constexpr int N32 = 32;
constexpr int N16 = 16;
constexpr int N8 = 8;
constexpr int K32 = 32;
constexpr int K16 = 16;
constexpr int K8 = 8;
constexpr int K4 = 4;
constexpr int L32 = 32;
constexpr int L8 = 8;
constexpr int L4 = 4;

typedef unsigned int __uint32_t;
typedef __uint32_t u_int32_t;

template <class T>
class Vector2;

template <>
class Vector2<half> {
 public:
  using Vector2Type = half2;
};

template <>
class Vector2<float> {
 public:
  using Vector2Type = float2;
};

template <bool, class T1, class T2>
class CastTypeFun;

template <class T1, class T2>
class CastTypeFun<true, T1, T2> {
 public:
  using CastType = T1;
};

template <class T1, class T2>
class CastTypeFun<false, T1, T2> {
 public:
  using CastType = T2;
};

template <int k, class T1, class T2>
class CastValueType {
 public:
  using CastType = typename CastTypeFun<(k % L8 == 0), T1, T2>::CastType;
};

template <class T>
inline __device__ T cast(const float src) {
  return src;
}

template <>
inline __device__ half cast(const float src) {
  return __float2half_rn(src);
}

template <class T>
inline __device__ T cast(const float2 src) {
  return src;
}

template <>
inline __device__ half2 cast(const float2 src) {
  return __float22half2_rn(src);
}

template <class T>
inline __device__ T cast(const half src) {
  return src;
}

template <>
inline __device__ float cast(const half src) {
  return __half2float(src);
}

template <class T>
inline __device__ T cast(const half2 src) {
  return src;
}

template <>
inline __device__ float2 cast(const half2 src) {
  return __half22float2(src);
}

inline __device__ unsigned get_lane_id() {
  unsigned lane_id;
  asm volatile (R"({mov.s32 %0, %laneid;})" : "=r"(lane_id));
  return lane_id;
}

template <class T, int size>
struct __align__(4) __frag_base {
  T x[size];
  enum { num_elements = size };
};

template <class Use, int m, int n, int k, class T, class Layout = void>
class fragment;
template <int n, int k, class Layout>
class fragment<nvcuda::wmma::matrix_b, M16, n, k, half, Layout> : public __frag_base<half, (k/4)*(n/N8)> {};
template <int n, int k, class Layout>
class fragment<nvcuda::wmma::matrix_a, M16, n, k, half, Layout> : public __frag_base<half, k/2> {};
template <int n, int k, class T>
class fragment<nvcuda::wmma::accumulator, M16, n, k, T> : public __frag_base<T, L4*(n/N8)> {};

template <class T, class S, int size>
__device__ inline void fill_fragment(__frag_base<T, size> &f, const S v) {
#pragma unroll
  for (unsigned i = 0; i < f.num_elements; i++) {
    f.x[i] = cast<T>(v);
  }
}

template <int n, int k, class T>
__device__ inline void load_matrix_sync(
    fragment<nvcuda::wmma::matrix_a, M16, n, k, half, nvcuda::wmma::row_major> &f,
    const T *const p, const unsigned ldm) {
  const unsigned lane_id = get_lane_id();
  const unsigned block = ((lane_id & 0x8) >> 2) + ((lane_id & 0x10) >> 4);
  const unsigned col = (lane_id & 0x7) << 3;
  const unsigned offset = block * ldm + col;
  const unsigned *A = reinterpret_cast<unsigned *>(f.x);
  // expect ldm equal to 16
#pragma unroll
  for (int i = 0; i < k / K16; i++) {
    asm volatile ("{ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];}" : "=r"(A[4*i]), "=r"(A[4*i+1]), "=r"(A[4*i+2]), "=r"(A[4*i+3]) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p + offset + (ldm << 2) * i))));
  }
}

template <int n, int k, class T>
__device__ inline void load_matrix_sync(
    fragment<nvcuda::wmma::matrix_a, M16, n, k, half, nvcuda::wmma::col_major> &f,
    const T *const p, const unsigned ldm) {
  const unsigned lane_id = get_lane_id();
  const unsigned block = ((lane_id & 0x8) >> 3) + ((lane_id & 0x10) >> 3);
  const unsigned col = (lane_id & 0x7) << 3;
  const unsigned offset = block * ldm + col;
  const unsigned *A = reinterpret_cast<unsigned *>(f.x);
#pragma unroll
  for (int i = 0; i < k / K16; i++) {
    asm volatile ("{ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];}" : "=r"(A[4*i]), "=r"(A[4*i+1]), "=r"(A[4*i+2]), "=r"(A[4*i+3]) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p + offset + (ldm << 2) * i))));
  }
}

template <class T>
__device__ inline void load_matrix_sync(
    fragment<nvcuda::wmma::matrix_b, M16, N16, K32, half, nvcuda::wmma::col_major> &f,
    const T *const p, const unsigned ldm) {
  const unsigned lane_id = get_lane_id();
  const unsigned block = ((lane_id & 0x8) >> 2) + ((lane_id & 0x10) >> 4);
  const unsigned col = (lane_id & 0x7) << 3;
  const unsigned offset = block * ldm + col;
  const unsigned *B = reinterpret_cast<unsigned *>(f.x);
  asm volatile ("{ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];}" : "=r"(B[0]), "=r"(B[1]), "=r"(B[2]), "=r"(B[3]) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p + offset))));
  asm volatile ("{ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];}" : "=r"(B[4]), "=r"(B[5]), "=r"(B[6]), "=r"(B[7]) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p + offset + (ldm << 2)))));
}

template <class T>
__device__ inline void load_matrix_sync(
    fragment<nvcuda::wmma::matrix_b, M16, N16, K32, half, nvcuda::wmma::row_major> &f,
    const T *const p, const unsigned ldm) {
  const unsigned lane_id = get_lane_id();
  const unsigned block = ((lane_id & 0x8) >> 3) + ((lane_id & 0x10) >> 3);
  const unsigned col = (lane_id & 0x7) << 3;
  const unsigned offset = block * ldm + col;
  const unsigned *B = reinterpret_cast<unsigned *>(f.x);
  asm volatile ("{ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];}" : "=r"(B[0]), "=r"(B[1]), "=r"(B[2]), "=r"(B[3]) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p + offset))));
  asm volatile ("{ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];}" : "=r"(B[4]), "=r"(B[5]), "=r"(B[6]), "=r"(B[7]) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p + offset + (ldm << 2)))));
}

template <class T>
__device__ inline void load_matrix_sync(fragment<nvcuda::wmma::accumulator, M16, N16, K32, half, void> &f,
                                        const T *const p, const unsigned ldm, const nvcuda::wmma::layout_t layout) {
  const unsigned lane_id = get_lane_id();
  const unsigned row = (lane_id & 0x1c) >> 2;
  const unsigned col = (lane_id & 0x3) << 1;
  const int offset = row * ldm + col;
  float *src = (float *)(p + offset);
  float *dst = (float *)f.x;
  dst[0] = src[0];
  dst[1] = src[4 * ldm];
  dst[2] = src[4];
  dst[3] = src[4 * ldm + 4];
}

template <class T>
__device__ inline void load_matrix_sync(fragment<nvcuda::wmma::accumulator, M16, N16, K32, float, void> &f,
                                        const T *const p, const unsigned ldm, const nvcuda::wmma::layout_t layout) {
  const unsigned lane_id = get_lane_id();
  const unsigned row = (lane_id & 0x1c) >> 2;
  const unsigned col = (lane_id & 0x3) << 1;
  const int offset = row * ldm + col;

  using SrcType = typename Vector2<T>::Vector2Type;
  SrcType *src = (SrcType *)(p + offset);
  float2 *dst = (float2 *)f.x;
  dst[0] = cast<float2>(src[0]);
  dst[1] = cast<float2>(src[4 * ldm]);
  dst[2] = cast<float2>(src[4]);
  dst[3] = cast<float2>(src[4 * ldm + 4]);
}

template <class T>
__device__ inline void store_matrix_sync(T *const p,
                                         const fragment<nvcuda::wmma::accumulator, M16, N16, K32, half, void> &f,
                                         const unsigned ldm, const nvcuda::wmma::layout_t layout) {
  const unsigned lane_id = get_lane_id();
  const unsigned row = (lane_id & 0x1c) >> 2;
  const unsigned col = (lane_id & 0x3) << 1;
  const int offset = row * ldm + col;
  float *dst = (float *)(p + offset);
  float *src = (float *)f.x;
  dst[0] = src[0];
  dst[4 * ldm] = src[1];
  dst[4] = src[2];
  dst[4 * ldm + 4] = src[3];
}

template <class T>
__device__ inline void store_matrix_sync(T *const p, fragment<nvcuda::wmma::accumulator, M16, N16, K32, float, void> &f,
                                         const unsigned ldm, const nvcuda::wmma::layout_t layout) {
  const unsigned lane_id = get_lane_id();
  const unsigned row = (lane_id & 0x1c) >> 2;
  const unsigned col = (lane_id & 0x3) << 1;

  using DstType = typename Vector2<T>::Vector2Type;

  const int offset = row * ldm + col;
  // DstType refers to float for T equals to half
  DstType *dst = (DstType *)(p + offset);
  float2 *src = (float2 *)f.x;
  dst[0] = cast<DstType>(src[0]);
  // should add 8 rows for half, and 4 rows for float
  dst[4 * ldm] = cast<DstType>(src[1]);
  dst[4] = cast<DstType>(src[2]);
  dst[4 * ldm + 4] = cast<DstType>(src[3]);
}

#define MMA_M16N16K32_F16_F16(A_LAYOUT, B_LAYOUT)                                                   \
  __device__ inline void mma_sync(                                                                  \
    fragment<nvcuda::wmma::accumulator, M16, N16, K32, half> &d,                                    \
    const fragment<nvcuda::wmma::matrix_a, M16, N16, K32, half, nvcuda::wmma::A_LAYOUT##_major> &a, \
    const fragment<nvcuda::wmma::matrix_b, M16, N16, K32, half, nvcuda::wmma::B_LAYOUT##_major> &b, \
    const fragment<nvcuda::wmma::accumulator, M16, N16, K32, half> &c) {                            \
    const unsigned *A = reinterpret_cast<const unsigned *>(a.x);                                    \
    const unsigned *B = reinterpret_cast<const unsigned *>(b.x);                                    \
    const unsigned *C = reinterpret_cast<const unsigned *>(c.x);                                    \
    unsigned *D = reinterpret_cast<unsigned *>(d.x);                                                \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "                             \
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};}"                                            \
      : "=r"(D[0]), "=r"(D[1])                                                                      \
      : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[2]), "r"(C[0]), "r"(C[1]));    \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "                             \
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};}"                                            \
      : "=r"(D[2]), "=r"(D[3])                                                                      \
      : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[1]), "r"(B[3]), "r"(C[2]), "r"(C[3]));    \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "                             \
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};}"                                            \
      : "=r"(D[0]), "=r"(D[1])                                                                      \
      : "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]), "r"(B[4]), "r"(B[6]), "r"(D[0]), "r"(D[1]));    \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "                             \
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};}"                                            \
      : "=r"(D[2]), "=r"(D[3])                                                                      \
      : "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]), "r"(B[5]), "r"(B[7]), "r"(D[2]), "r"(D[3]));    \
  }

MMA_M16N16K32_F16_F16(row, row);
MMA_M16N16K32_F16_F16(row, col);
MMA_M16N16K32_F16_F16(col, row);
MMA_M16N16K32_F16_F16(col, col);

#define MMA_M16N16K32_F32_F32(A_LAYOUT, B_LAYOUT)                                                   \
  __device__ inline void mma_sync(                                                                  \
    fragment<nvcuda::wmma::accumulator, M16, N16, K32, float> &d,                                   \
    const fragment<nvcuda::wmma::matrix_a, M16, N16, K32, half, nvcuda::wmma::A_LAYOUT##_major> &a, \
    const fragment<nvcuda::wmma::matrix_b, M16, N16, K32, half, nvcuda::wmma::B_LAYOUT##_major> &b, \
    const fragment<nvcuda::wmma::accumulator, M16, N16, K32, float> &c) {                           \
    const unsigned *A = reinterpret_cast<const unsigned *>(a.x);                                    \
    const unsigned *B = reinterpret_cast<const unsigned *>(b.x);                                    \
    const float* C = c.x;                                                                           \
    float* D = d.x;                                                                                 \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "                             \
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};}"                        \
      : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])                                              \
      : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[2]),                           \
       "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));                                                 \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "                             \
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};}"                        \
      : "=f"(D[4]), "=f"(D[5]), "=f"(D[6]), "=f"(D[7])                                              \
      : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[1]), "r"(B[3]),                           \
       "f"(C[4]), "f"(C[5]), "f"(C[6]), "f"(C[7]));                                                 \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "                             \
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};}"                        \
      : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])                                              \
      : "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]), "r"(B[4]), "r"(B[6]),                           \
       "f"(D[0]), "f"(D[1]), "f"(D[2]), "f"(D[3]));                                                 \
    asm volatile ("{mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "                             \
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};}"                        \
      : "=f"(D[4]), "=f"(D[5]), "=f"(D[6]), "=f"(D[7])                                              \
      : "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]), "r"(B[5]), "r"(B[7]),                           \
       "f"(D[4]), "f"(D[5]), "f"(D[6]), "f"(D[7]));                                                 \
  }

MMA_M16N16K32_F32_F32(row, row);
MMA_M16N16K32_F32_F32(row, col);
MMA_M16N16K32_F32_F32(col, row);
MMA_M16N16K32_F32_F32(col, col);

__device__ inline void producer_commit() {
  asm volatile("{cp.async.commit_group;}");
}

template <int N>
__device__ inline void consumer_wait() {
  asm volatile("{cp.async.wait_group %0;}" :: "n"(N));
}

template <class T>
__device__ inline void memcpy_async(T *const dst, T *const src) {
  asm volatile ("{cp.async.cg.shared.global [%0], [%1], 16;}"
                :: "r"(static_cast<u_int32_t>(__cvta_generic_to_shared(reinterpret_cast<char *>(dst)))),
                "l"(reinterpret_cast<char const *>(src)) : "memory");
}

template <class T, int size>
__device__ inline void fragment_add(__frag_base<T, size> &c, const __frag_base<T, size> &a,
                                    const __frag_base<T, size> &b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] + b.x[i];
  }
}

template <class T, int size>
__device__ inline void fragment_sub(__frag_base<T, size> &c, const __frag_base<T, size> &a,
                                    const __frag_base<T, size> &b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] - b.x[i];
  }
}

template <class T, int size>
__device__ inline void fragment_mul(__frag_base<T, size> &c, const __frag_base<T, size> &a,
                                    const __frag_base<T, size> &b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] * b.x[i];
  }
}

template <class T, int size>
__device__ inline void fragment_div(__frag_base<T, size> &c, const __frag_base<T, size> &a,
                                    const __frag_base<T, size> &b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] / b.x[i];
  }
}

template <class T, int size>
__device__ inline void fragment_add(__frag_base<T, size> &c, const __frag_base<T, size> &a, const T b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] + b;
  }
}

template <class T, int size>
__device__ inline void fragment_sub(__frag_base<T, size> &c, const __frag_base<T, size> &a, const T b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] - b;
  }
}

template <class T, int size>
__device__ inline void fragment_mul(__frag_base<T, size> &c, const __frag_base<T, size> &a, const T b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] * b;
  }
}

template <class T, int size>
__device__ inline void fragment_div(__frag_base<T, size> &c, const __frag_base<T, size> &a, const T b) {
#pragma unroll
  for (unsigned i = 0; i < c.num_elements; i++) {
    c.x[i] = a.x[i] / b;
  }
}

}  // namespace wmma
}  // namespace akg

#endif  // __WMMA_HPP__
