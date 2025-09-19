/**
 * @file add_custom.cpp
 *
 * Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "kernel_operator.h"
// tensor num for each queue
constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class KernelApplyRotaryPosEmbV3 {
 public:
  __aicore__ inline KernelApplyRotaryPosEmbV3() {}
  __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR cos, GM_ADDR sin, GM_ADDR oquery, GM_ADDR okey,
                              GM_ADDR workspace, ApplyRotaryPosEmbV3TilingData *tiling, AscendC::TPipe *tPipe) {
    pipe = tPipe;
    tilingData = tiling;
    this->blockId = AscendC::GetBlockIdx();
    this->loop = this->blockId < tilingData->tokensTail ? tilingData->tokensPerCore + 1 : tilingData->tokensPerCore;
    this->startOffset = this->blockId < tilingData->tokensTail
                          ? (this->blockId * tilingData->tokensPerCore + this->blockId)
                          : (this->blockId * tilingData->tokensPerCore + tilingData->tokensTail);
    uint32_t maxHiddenSize = tilingData->qHiddenSize + tilingData->kHiddenSize;

    qGm.SetGlobalBuffer((__gm__ T *)query + startOffset * tilingData->qHiddenSize, tilingData->qHiddenSize);
    kGm.SetGlobalBuffer((__gm__ T *)key + startOffset * tilingData->kHiddenSize, tilingData->kHiddenSize);
    qOutGm.SetGlobalBuffer((__gm__ T *)oquery + startOffset * tilingData->qHiddenSize, tilingData->qHiddenSize);
    kOutGm.SetGlobalBuffer((__gm__ T *)okey + startOffset * tilingData->kHiddenSize, tilingData->kHiddenSize);
    cosGm.SetGlobalBuffer((__gm__ T *)cos + startOffset * tilingData->headDim, tilingData->headDim);
    sinGm.SetGlobalBuffer((__gm__ T *)sin + startOffset * tilingData->headDim, tilingData->headDim);

    pipe->InitBuffer(qInQueue, BUFFER_NUM, (tilingData->qHiddenSize + tilingData->kHiddenSize) * sizeof(T));
    pipe->InitBuffer(cosInQueue, BUFFER_NUM, tilingData->headDim * sizeof(T));
    pipe->InitBuffer(sinInQueue, BUFFER_NUM, tilingData->headDim * sizeof(T));
    pipe->InitBuffer(qOutQueue, BUFFER_NUM, (tilingData->qHiddenSize + tilingData->kHiddenSize) * sizeof(T));

    pipe->InitBuffer(originBuf, maxHiddenSize * sizeof(T));
    pipe->InitBuffer(rotaryBuf, maxHiddenSize * sizeof(T));
    pipe->InitBuffer(cosBuf, maxHiddenSize * sizeof(T));
    pipe->InitBuffer(sinBuf, maxHiddenSize * sizeof(T));
  }
  __aicore__ inline void Process() {
    for (uint32_t i = 0; i < loop; i++) {
      CopyIn(i);
      PrepareCosSin();
      PrepareQK();
      Compute();
      CopyOut(i);
    }
  }

 private:
  __aicore__ inline void CopyIn(int32_t index) {
    AscendC::LocalTensor<T> qLocal = qInQueue.AllocTensor<T>();
    AscendC::LocalTensor<T> cosLocal = cosInQueue.AllocTensor<T>();
    AscendC::LocalTensor<T> sinLocal = sinInQueue.AllocTensor<T>();

    AscendC::DataCopy(qLocal, qGm[index * tilingData->qHiddenSize], tilingData->qHiddenSize);
    AscendC::DataCopy(qLocal[tilingData->qHiddenSize], kGm[index * tilingData->kHiddenSize], tilingData->kHiddenSize);

    AscendC::DataCopy(cosLocal, cosGm[index * tilingData->headDim], tilingData->headDim);
    AscendC::DataCopy(sinLocal, sinGm[index * tilingData->headDim], tilingData->headDim);
    qInQueue.EnQue(qLocal);
    cosInQueue.EnQue(cosLocal);
    sinInQueue.EnQue(sinLocal);
  }
  __aicore__ inline void PrepareCosSin() {
    AscendC::LocalTensor<T> cos = cosInQueue.DeQue<T>();
    AscendC::LocalTensor<T> cosTmp = cosBuf.Get<T>();
    for (uint32_t i = 0; i < 2 * (tilingData->qHeadNum + tilingData->kHeadNum); ++i) {
      AscendC::DataCopy(cosTmp[i * tilingData->headDim], cos, tilingData->headDim);
    }
    AscendC::LocalTensor<T> sin = sinInQueue.DeQue<T>();
    AscendC::LocalTensor<T> sinTmp = sinBuf.Get<T>();
    AscendC::DataCopy(sinTmp[tilingData->headDim], sin, tilingData->headDim);
    AscendC::Muls(sinTmp[0], sin, static_cast<T>(-1), static_cast<int32_t>(tilingData->headDim));
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t i = 1; i < tilingData->qHeadNum + tilingData->kHeadNum; ++i) {
      AscendC::DataCopy(sinTmp[i * tilingData->qLastDim], sinTmp, tilingData->qLastDim);
    }
    AscendC::PipeBarrier<PIPE_V>();

    cosInQueue.FreeTensor(cos);
    sinInQueue.FreeTensor(sin);
  }

  __aicore__ inline void PrepareQK() {
    AscendC::LocalTensor<T> queryKey = qInQueue.DeQue<T>();
    AscendC::LocalTensor<T> origin = originBuf.Get<T>();
    AscendC::LocalTensor<T> rotary = rotaryBuf.Get<T>();
    AscendC::GatherMaskParams gatherMask{1, 1, 8, 0};
    uint64_t rsvdCnt = 0;
    uint32_t mask = tilingData->qHiddenSize + tilingData->kHiddenSize;
    for (uint32_t i = 0; i < tilingData->qHeadNum + tilingData->kHeadNum; ++i) {
      AscendC::GatherMask<T>(origin[i * tilingData->qLastDim], queryKey[i * tilingData->qLastDim], 1, true,
                             tilingData->qLastDim, gatherMask, rsvdCnt);
      AscendC::GatherMask<T>(origin[i * tilingData->qLastDim + tilingData->headDim], queryKey[i * tilingData->qLastDim],
                             2, true, tilingData->qLastDim, gatherMask, rsvdCnt);
    }
    AscendC::PipeBarrier<PIPE_V>();
    uint16_t blockLen = tilingData->headDim * sizeof(T) / 32;
    uint16_t blockCount = tilingData->qHeadNum + tilingData->kHeadNum;
    AscendC::DataCopy(rotary, origin[tilingData->headDim], {blockCount, blockLen, blockLen, blockLen});
    AscendC::DataCopy(rotary[tilingData->headDim], origin, {blockCount, blockLen, blockLen, blockLen});
    AscendC::PipeBarrier<PIPE_V>();

    qInQueue.FreeTensor(queryKey);
  }
  __aicore__ inline void Compute() {
    AscendC::LocalTensor<T> qOutLocal = qOutQueue.AllocTensor<T>();
    AscendC::LocalTensor<T> origin = originBuf.Get<T>();
    AscendC::LocalTensor<T> rotary = rotaryBuf.Get<T>();
    AscendC::LocalTensor<T> cos = cosBuf.Get<T>();
    AscendC::LocalTensor<T> sin = sinBuf.Get<T>();
    int32_t count = tilingData->qHiddenSize + tilingData->kHiddenSize;
    AscendC::Mul(origin, origin, cos, count);
    AscendC::Mul(rotary, rotary, sin, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(origin, origin, rotary, count);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::LocalTensor<int32_t> dstOffset = cosBuf.Get<int32_t>();
    for (uint32_t i = 0; i < (tilingData->qHeadNum + tilingData->kHeadNum); ++i) {
      AscendC::ArithProgression<int32_t>(dstOffset[i * tilingData->qLastDim],
                                         static_cast<int32_t>(i * tilingData->qLastDim * sizeof(T)), 2 * sizeof(T),
                                         static_cast<int32_t>(tilingData->headDim));
      AscendC::ArithProgression<int32_t>(dstOffset[i * tilingData->qLastDim + tilingData->headDim],
                                         static_cast<int32_t>((i * tilingData->qLastDim + 1) * sizeof(T)),
                                         2 * sizeof(T), static_cast<int32_t>(tilingData->headDim));
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Scatter(qOutLocal, origin, dstOffset.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0),
                     (tilingData->qHiddenSize + tilingData->kHiddenSize));
    // AscendC::PipeBarrier<PIPE_V>();
    qOutQueue.EnQue(qOutLocal);
  }
  __aicore__ inline void CopyOut(int32_t index) {
    AscendC::LocalTensor<T> out = qOutQueue.DeQue<T>();
    AscendC::DataCopy(qOutGm[index * tilingData->qHiddenSize], out, tilingData->qHiddenSize);
    AscendC::DataCopy(kOutGm[index * tilingData->kHiddenSize], out[tilingData->qHiddenSize], tilingData->kHiddenSize);
    qOutQueue.FreeTensor(out);
  }

 private:
  AscendC::TPipe *pipe;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> qInQueue;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> cosInQueue;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> sinInQueue;
  AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> qOutQueue;
  AscendC::TBuf<AscendC::QuePosition::VECCALC> originBuf;
  AscendC::TBuf<AscendC::QuePosition::VECCALC> rotaryBuf;
  AscendC::TBuf<AscendC::QuePosition::VECCALC> cosBuf;
  AscendC::TBuf<AscendC::QuePosition::VECCALC> sinBuf;
  AscendC::GlobalTensor<T> qGm;
  AscendC::GlobalTensor<T> kGm;
  AscendC::GlobalTensor<T> cosGm;
  AscendC::GlobalTensor<T> sinGm;
  AscendC::GlobalTensor<T> qOutGm;
  AscendC::GlobalTensor<T> kOutGm;
  uint32_t blockId{0};
  uint32_t startOffset{0};
  uint32_t loop{0};
  ApplyRotaryPosEmbV3TilingData *tilingData = nullptr;
};
__aicore__ inline uint32_t CeilDiv(uint32_t x, uint32_t y) {
  if (y > 0) {
    return x % y == 0 ? x / y : ((x / y) + (x * y > 0 ? 1 : 0));
  }
  return x;
}
__aicore__ inline uint32_t RoundUp(uint32_t x, uint32_t y = 16) {
  if (y == 0) {
    return x;
  }
  uint64_t res = static_cast<uint64_t>(CeilDiv(x, y)) * y;
  return res < UINT32_MAX ? static_cast<uint32_t>(res) : UINT32_MAX;
}

__aicore__ inline void CopyGmTilingToUb(__ubuf__ uint8_t **tilingInUb, const __gm__ uint8_t *tilingInGm,
                                        size_t tilingSize, AscendC::TPipe *pipe) {
  uint32_t roundTilingSize = RoundUp(tilingSize, 32);
  AscendC::TBuf<AscendC::TPosition::VECCALC> tilingBuf;
  AscendC::GlobalTensor<uint8_t> tilingGm;

  tilingGm.SetGlobalBuffer((__gm__ uint8_t *)tilingInGm);
  pipe->InitBuffer(tilingBuf, roundTilingSize);

  AscendC::LocalTensor<uint8_t> tilingUb = tilingBuf.Get<uint8_t>();
  AscendC::DataCopy(tilingUb, tilingGm, roundTilingSize);

  *tilingInUb = (__ubuf__ uint8_t *)tilingUb.GetPhyAddr();
}

inline __aicore__ void InitTilingData(const __gm__ uint8_t *p_tilingdata, ApplyRotaryPosEmbV3TilingData *tilingdata) {
#if defined(__CCE_KT_TEST__) || (__CCE_AICORE__ == 220)
  tilingdata->tilingId = (*(const __gm__ uint32_t *)(p_tilingdata + 0));
  tilingdata->useCoreNum = (*(const __gm__ uint32_t *)(p_tilingdata + 4));
  tilingdata->tokensPerCore = (*(const __gm__ uint32_t *)(p_tilingdata + 8));
  tilingdata->tokensTail = (*(const __gm__ uint32_t *)(p_tilingdata + 12));
  tilingdata->qHeadNum = (*(const __gm__ uint32_t *)(p_tilingdata + 16));
  tilingdata->kHeadNum = (*(const __gm__ uint32_t *)(p_tilingdata + 20));
  tilingdata->qHiddenSize = (*(const __gm__ uint32_t *)(p_tilingdata + 24));
  tilingdata->kHiddenSize = (*(const __gm__ uint32_t *)(p_tilingdata + 28));
  tilingdata->headDim = (*(const __gm__ uint32_t *)(p_tilingdata + 32));
  tilingdata->qLastDim = (*(const __gm__ uint32_t *)(p_tilingdata + 36));
  tilingdata->layout = (*(const __gm__ uint32_t *)(p_tilingdata + 40));
  tilingdata->rotaryMode = (*(const __gm__ uint32_t *)(p_tilingdata + 44));
#else
  AscendC::TPipe pipe;
  __ubuf__ uint8_t *tilingdata_in_ub = nullptr;
  CopyGmTilingToUb(&tilingdata_in_ub, p_tilingdata, sizeof(ApplyRotaryPosEmbV3TilingData), &pipe);
  AscendC::PipeBarrier<PIPE_ALL>();
  tilingdata->tilingId = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 0));
  tilingdata->useCoreNum = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 4));
  tilingdata->tokensPerCore = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 8));
  tilingdata->tokensTail = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 12));
  tilingdata->qHeadNum = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 16));
  tilingdata->kHeadNum = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 20));
  tilingdata->qHiddenSize = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 24));
  tilingdata->kHiddenSize = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 28));
  tilingdata->headDim = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 32));
  tilingdata->qLastDim = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 36));
  tilingdata->layout = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 40));
  tilingdata->rotaryMode = (*(__ubuf__ uint32_t *)(tilingdata_in_ub + 44));
  AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" __global__ __aicore__ void apply_rotary_pos_emb_v3(GM_ADDR query, GM_ADDR key, GM_ADDR cos, GM_ADDR sin,
                                                              GM_ADDR outq, GM_ADDR outk, GM_ADDR workspace,
                                                              GM_ADDR tiling) {
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
  AscendC::TPipe pipe;
  if (TILING_KEY_IS(2)) {
    KernelApplyRotaryPosEmbV3<float> op;
    op.Init(query, key, cos, sin, outq, outk, workspace, &tilingData, &pipe);
    op.Process();
  }else if(TILING_KEY_IS(1)) {
    KernelApplyRotaryPosEmbV3<half> op;
    op.Init(query, key, cos, sin, outq, outk, workspace, &tilingData, &pipe);
    op.Process();
  }
  // ApplyRotaryPosEmbV3TilingData tilingData;
  // InitTilingData(tiling, &(tilingData));
  // AscendC::TPipe pipe;
  // KernelApplyRotaryPosEmbV3<float> op;
  // op.Init(query, key, cos, sin, outq, outk, workspace, &tilingData, &pipe);
  // op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// call of kernel function
void apply_rotary_pos_emb_v3_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *query, uint8_t *key,
                                uint8_t *cos, uint8_t *sin, uint8_t *outq, uint8_t *outk, uint8_t *workspace,
                                uint8_t *tiling) {
  apply_rotary_pos_emb_v3<<<blockDim, l2ctrl, stream>>>(query, key, cos, sin, outq, outk, workspace, tiling);
}
#endif
