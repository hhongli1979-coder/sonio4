/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_SCORE_FLASH_ATTENTION_SCORE_H_
#define CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_SCORE_FLASH_ATTENTION_SCORE_H_

#include <set>
#include <string>
#include <utility>
#include <vector>
#include <cstdint>

#include "internal_kernel_mod.h"
#include "ir/tensor.h"
#include "kernel/ascend/acl_ir/acl_convert.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ms_extension/api.h"
#include "ops/base_operator.h"
#include "ops/ops_func_impl/op_func_impl.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "runtime/device/kernel_runtime.h"
#include "utils/check_convert_utils.h"

namespace {

enum FASInputIndex : int {
  kFASQueryIdx = 0,
  kFASKeyIdx,
  kFASValueIdx,
  kFASRealShiftIdx,
  kFASDropMaskIdx,
  kFASPaddingMaskIdx,
  kFASAttnMaskIdx,
  kFASPrefixIdx,
  kFASActualSeqQIdx,
  kFASActualSeqKVIdx,
  kFASHeadNumIdx,
  kFASKeepProbIdx,
  kFASScaleValueIdx,
  kFASPreTokensIdx,
  kFASNextTokensIdx,
  kFASInnerPreciseIdx,
  kFASInputLayoutIdx,
  kFASSparseModeIdx,
  kFASInputsNum
};

enum FASOutputIndex : int {
  kFASOutSoftmaxMax = 0,
  kFASOutSoftmaxSum,
  kFASOutSoftmaxOut,
  kFASOutAttention,
  kFASOutputsNum
};

constexpr int64_t kFASoftmaxLastDim = 8;
}  // namespace

namespace ms_custom_ops {

class OPS_API CustomFlashAttentionScoreOpFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  bool GeneralInferRegistered() const override { return true; }
  std::set<int64_t> GetValueDependArgIndices() const override {
    // attributes affecting shape
    return {kFASHeadNumIdx, kFASInputLayoutIdx};
  }
};

class CustomFlashAttentionScore : public InternalKernelMod {
 public:
  CustomFlashAttentionScore() = default;
  ~CustomFlashAttentionScore() override = default;
  void InitKernelInputsOutputsIndex() override;

 protected:
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs,
                                       const std::vector<KernelTensor *> &ms_inputs,
                                       const std::vector<KernelTensor *> &ms_outputs) override;
  bool UpdateParam(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;
  uint64_t GenerateTilingKey(const std::vector<KernelTensor *> &inputs) override;

 private:
  void ExtractSeqLenFromInput(KernelTensor *const seq_len_tensor, std::vector<int32_t> *seq_len);
  bool NeedUpdateSeqLen(const std::vector<int32_t> &old_seq_len, const std::vector<int32_t> &new_seq_len) const;
  bool UpdateSeqLensIfNeeded(const std::vector<KernelTensor *> &inputs);

  internal::FlashAttentionScoreParam param_{};
  bool created_flag_{false};
};

}  // namespace ms_custom_ops

#endif  // CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_SCORE_FLASH_ATTENTION_SCORE_H_


