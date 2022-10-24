#if defined(__x86_64__)
#include <immintrin.h>

static constexpr auto NUM_1 = 1;
static constexpr auto NUM_2 = 2;
static constexpr auto NUM_3 = 3;
static constexpr auto NUM_4 = 4;
static constexpr auto NUM_8 = 8;
static constexpr auto NUM_16 = 16;
static constexpr auto NUM_24 = 24;
extern "C" {
void gemm_kernel(int64_t m, int64_t n, int64_t k, float *pack_a, float *pack_b, float *output, int64_t ldc) {
  __m256 ymm0, ymm1, ymm2, ymm4;
  __m256 ymm00, ymm01, ymm02;
  __m256 ymm10, ymm11, ymm12;
  __m256 ymm20, ymm21, ymm22;
  __m256 ymm30, ymm31, ymm32;
  bool init = true;
  float *b = pack_b;
  float *c = output;
  int64_t i = 0;
  while (i + NUM_24 <= n) {
    int64_t j = 0;
    float *a = pack_a;
    while (j + NUM_4 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_8);
      ymm02 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_16);

      ymm10 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i);
      ymm11 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i + NUM_8);
      ymm12 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i + NUM_16);

      ymm20 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_2) * ldc + i);
      ymm21 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_2) * ldc + i + NUM_8);
      ymm22 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_2) * ldc + i + NUM_16);

      ymm30 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_3) * ldc + i);
      ymm31 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_3) * ldc + i + NUM_8);
      ymm32 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_3) * ldc + i + NUM_16);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_24);
        ymm1 = _mm256_loadu_ps(b + kk * NUM_24 + NUM_8);
        ymm2 = _mm256_loadu_ps(b + kk * NUM_24 + NUM_16);
        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4);

        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps(ymm1, ymm4, ymm01);
        ymm02 = _mm256_fmadd_ps(ymm2, ymm4, ymm02);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_1);
        ymm10 = _mm256_fmadd_ps(ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps(ymm1, ymm4, ymm11);
        ymm12 = _mm256_fmadd_ps(ymm2, ymm4, ymm12);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_2);
        ymm20 = _mm256_fmadd_ps(ymm0, ymm4, ymm20);
        ymm21 = _mm256_fmadd_ps(ymm1, ymm4, ymm21);
        ymm22 = _mm256_fmadd_ps(ymm2, ymm4, ymm22);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_3);
        ymm30 = _mm256_fmadd_ps(ymm0, ymm4, ymm30);
        ymm31 = _mm256_fmadd_ps(ymm1, ymm4, ymm31);
        ymm32 = _mm256_fmadd_ps(ymm2, ymm4, ymm32);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + j * ldc + i + NUM_8, ymm01);
      _mm256_storeu_ps(c + j * ldc + i + NUM_16, ymm02);

      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i, ymm10);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i + NUM_8, ymm11);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i + NUM_16, ymm12);

      _mm256_storeu_ps(c + (j + NUM_2) * ldc + i, ymm20);
      _mm256_storeu_ps(c + (j + NUM_2) * ldc + i + NUM_8, ymm21);
      _mm256_storeu_ps(c + (j + NUM_2) * ldc + i + NUM_16, ymm22);

      _mm256_storeu_ps(c + (j + NUM_3) * ldc + i, ymm30);
      _mm256_storeu_ps(c + (j + NUM_3) * ldc + i + NUM_8, ymm31);
      _mm256_storeu_ps(c + (j + NUM_3) * ldc + i + NUM_16, ymm32);
      j += NUM_4;
      a = a + NUM_4 * k;
    }
    while (j + NUM_2 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_8);
      ymm02 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_16);

      ymm10 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i);
      ymm11 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i + NUM_8);
      ymm12 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i + NUM_16);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_24);
        ymm1 = _mm256_loadu_ps(b + kk * NUM_24 + NUM_8);
        ymm2 = _mm256_loadu_ps(b + kk * NUM_24 + NUM_16);
        ymm4 = _mm256_broadcast_ss(a + kk * NUM_2);

        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps(ymm1, ymm4, ymm01);
        ymm02 = _mm256_fmadd_ps(ymm2, ymm4, ymm02);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_2 + NUM_1);
        ymm10 = _mm256_fmadd_ps(ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps(ymm1, ymm4, ymm11);
        ymm12 = _mm256_fmadd_ps(ymm2, ymm4, ymm12);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + j * ldc + i + NUM_8, ymm01);
      _mm256_storeu_ps(c + j * ldc + i + NUM_16, ymm02);

      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i, ymm10);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i + NUM_8, ymm11);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i + NUM_16, ymm12);
      j += NUM_2;
      a = a + NUM_2 * k;
    }
    while (j + NUM_1 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_8);
      ymm02 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_16);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_24);
        ymm1 = _mm256_loadu_ps(b + kk * NUM_24 + NUM_8);
        ymm2 = _mm256_loadu_ps(b + kk * NUM_24 + NUM_16);
        ymm4 = _mm256_broadcast_ss(a + kk);

        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps(ymm1, ymm4, ymm01);
        ymm02 = _mm256_fmadd_ps(ymm2, ymm4, ymm02);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + j * ldc + i + NUM_8, ymm01);
      _mm256_storeu_ps(c + j * ldc + i + NUM_16, ymm02);
      j += NUM_1;
      a = a + k;
    }
    i += NUM_24;
    b = b + NUM_24 * k;
  }
  while (i + NUM_16 <= n) {
    int64_t j = 0;
    float *a = pack_a;
    while (j + NUM_4 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_8);

      ymm10 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i);
      ymm11 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i + NUM_8);

      ymm20 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_2) * ldc + i);
      ymm21 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_2) * ldc + i + NUM_8);

      ymm30 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_3) * ldc + i);
      ymm31 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_3) * ldc + i + NUM_8);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_16);
        ymm1 = _mm256_loadu_ps(b + kk * NUM_16 + NUM_8);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4);
        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps(ymm1, ymm4, ymm01);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_1);
        ymm10 = _mm256_fmadd_ps(ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps(ymm1, ymm4, ymm11);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_2);
        ymm20 = _mm256_fmadd_ps(ymm0, ymm4, ymm20);
        ymm21 = _mm256_fmadd_ps(ymm1, ymm4, ymm21);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_3);
        ymm30 = _mm256_fmadd_ps(ymm0, ymm4, ymm30);
        ymm31 = _mm256_fmadd_ps(ymm1, ymm4, ymm31);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + j * ldc + i + NUM_8, ymm01);

      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i, ymm10);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i + NUM_8, ymm11);

      _mm256_storeu_ps(c + (j + NUM_2) * ldc + i, ymm20);
      _mm256_storeu_ps(c + (j + NUM_2) * ldc + i + NUM_8, ymm21);

      _mm256_storeu_ps(c + (j + NUM_3) * ldc + i, ymm30);
      _mm256_storeu_ps(c + (j + NUM_3) * ldc + i + NUM_8, ymm31);
      j += NUM_4;
      a = a + NUM_4 * k;
    }
    while (j + NUM_2 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_8);

      ymm10 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i);
      ymm11 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i + NUM_8);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_16);
        ymm1 = _mm256_loadu_ps(b + kk * NUM_16 + NUM_8);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_2);
        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps(ymm1, ymm4, ymm01);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_2 + NUM_1);
        ymm10 = _mm256_fmadd_ps(ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps(ymm1, ymm4, ymm11);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + j * ldc + i + NUM_8, ymm01);

      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i, ymm10);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i + NUM_8, ymm11);
      j += NUM_2;
      a = a + NUM_2 * k;
    }
    while (j + NUM_1 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i + NUM_8);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_16);
        ymm1 = _mm256_loadu_ps(b + kk * NUM_16 + NUM_8);

        ymm4 = _mm256_broadcast_ss(a + kk);
        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps(ymm1, ymm4, ymm01);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + j * ldc + i + NUM_8, ymm01);

      j += NUM_1;
      a = a + k;
    }
    i += NUM_16;
    b = b + NUM_16 * k;
  }
  while (i + NUM_8 <= n) {
    int64_t j = 0;
    float *a = pack_a;
    while (j + NUM_4 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm10 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i);
      ymm20 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_2) * ldc + i);
      ymm30 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_3) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_8);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4);
        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_1);
        ymm10 = _mm256_fmadd_ps(ymm0, ymm4, ymm10);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_2);
        ymm20 = _mm256_fmadd_ps(ymm0, ymm4, ymm20);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_4 + NUM_3);
        ymm30 = _mm256_fmadd_ps(ymm0, ymm4, ymm30);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i, ymm10);
      _mm256_storeu_ps(c + (j + NUM_2) * ldc + i, ymm20);
      _mm256_storeu_ps(c + (j + NUM_3) * ldc + i, ymm30);
      j += NUM_4;
      a = a + NUM_4 * k;
    }
    while (j + NUM_2 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);
      ymm10 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + (j + NUM_1) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_8);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_2);
        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);

        ymm4 = _mm256_broadcast_ss(a + kk * NUM_2 + NUM_1);
        ymm10 = _mm256_fmadd_ps(ymm0, ymm4, ymm10);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      _mm256_storeu_ps(c + (j + NUM_1) * ldc + i, ymm10);
      j += NUM_2;
      a = a + NUM_2 * k;
    }
    while (j + NUM_1 <= m) {
      ymm00 = init ? _mm256_setzero_ps() : _mm256_loadu_ps(c + j * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(b + kk * NUM_8);

        ymm4 = _mm256_broadcast_ss(a + kk);
        ymm00 = _mm256_fmadd_ps(ymm0, ymm4, ymm00);
      }
      _mm256_storeu_ps(c + j * ldc + i, ymm00);
      j += NUM_1;
      a = a + k;
    }
    i += NUM_8;
    b = b + NUM_8 * k;
  }
  while (i + NUM_4 <= n) {
    __m128 xmm0, xmm4;
    __m128 xmm00;
    __m128 xmm10;
    __m128 xmm20;
    __m128 xmm30;
    int64_t j = 0;
    float *a = pack_a;
    while (j + NUM_4 <= m) {
      xmm00 = init ? _mm_setzero_ps() : _mm_loadu_ps(c + j * ldc + i);
      xmm10 = init ? _mm_setzero_ps() : _mm_loadu_ps(c + (j + NUM_1) * ldc + i);
      xmm20 = init ? _mm_setzero_ps() : _mm_loadu_ps(c + (j + NUM_2) * ldc + i);
      xmm30 = init ? _mm_setzero_ps() : _mm_loadu_ps(c + (j + NUM_3) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        xmm0 = _mm_loadu_ps(b + kk * NUM_4);

        xmm4 = _mm_broadcast_ss(a + kk * NUM_4);
        xmm00 = _mm_fmadd_ps(xmm0, xmm4, xmm00);

        xmm4 = _mm_broadcast_ss(a + kk * NUM_4 + NUM_1);
        xmm10 = _mm_fmadd_ps(xmm0, xmm4, xmm10);

        xmm4 = _mm_broadcast_ss(a + kk * NUM_4 + NUM_2);
        xmm20 = _mm_fmadd_ps(xmm0, xmm4, xmm20);

        xmm4 = _mm_broadcast_ss(a + kk * NUM_4 + NUM_3);
        xmm30 = _mm_fmadd_ps(xmm0, xmm4, xmm30);
      }
      _mm_storeu_ps(c + j * ldc + i, xmm00);
      _mm_storeu_ps(c + (j + NUM_1) * ldc + i, xmm10);
      _mm_storeu_ps(c + (j + NUM_2) * ldc + i, xmm20);
      _mm_storeu_ps(c + (j + NUM_3) * ldc + i, xmm30);
      j += NUM_4;
      b = b + NUM_4 * k;
    }
    while (j + NUM_2 <= m) {
      xmm00 = init ? _mm_setzero_ps() : _mm_loadu_ps(c + j * ldc + i);
      xmm10 = init ? _mm_setzero_ps() : _mm_loadu_ps(c + (j + NUM_1) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        xmm0 = _mm_loadu_ps(b + kk * NUM_4);

        xmm4 = _mm_broadcast_ss(b + kk * NUM_2);
        xmm00 = _mm_fmadd_ps(xmm0, xmm4, xmm00);

        xmm4 = _mm_broadcast_ss(b + kk * NUM_2 + NUM_1);
        xmm10 = _mm_fmadd_ps(xmm0, xmm4, xmm10);
      }
      _mm_storeu_ps(c + j * ldc + i, xmm00);
      _mm_storeu_ps(c + (j + NUM_1) * ldc + i, xmm10);
      j += NUM_2;
      b = b + NUM_2 * k;
    }
    while (j + NUM_1 <= m) {
      xmm00 = init ? _mm_setzero_ps() : _mm_loadu_ps(c + j * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        xmm0 = _mm_loadu_ps(b + kk * NUM_4);

        xmm4 = _mm_broadcast_ss(b + kk);
        xmm00 = _mm_fmadd_ps(xmm0, xmm4, xmm00);
      }
      _mm_storeu_ps(c + j * ldc + i, xmm00);
      j += NUM_1;
      b = b + k;
    }
    i += NUM_4;
    b = b + NUM_4 * k;
  }
}
}
#endif
