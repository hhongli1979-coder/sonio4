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

#ifndef CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_ENCODER_FLASH_ATTENTION_ENCODER_H_
#define CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_ENCODER_FLASH_ATTENTION_ENCODER_H_

#include <string>
#include <vector>
#include <memory>
#include "mindspore/ccsrc/ms_extension/api.h"
#include "mindspore/core/include/ops/base_operator.h"
#include "mindspore/core/include/ops/ops_func_impl/op_func_impl.h"
#include "mindspore/core/include/ops/ops_func_impl/simple_infer.h"
#include "mindspore/core/include/utils/check_convert_utils.h"
#include "internal_kernel_mod.h"
#include "mindspore/core/include/mindapi/ir/tensor.h"
#include "mindspore/ops/kernel/ascend/acl_ir/acl_convert.h"
#include "include/op_creator.h"
#include "include/op_param.h"

namespace ms_custom_ops {

enum FlashAttentionEncoderInputIndex : int {
  kQueryIdx = 0,
  kKeyIdx,
  kValueIdx,
  kLayerIdIdx,
  kMaskIdx,
  kAlibiCoeffIdx,
  kDeqScaleQkIdx,
  kDeqOffsetQkIdx,
  kDeqScalePvIdx,
  kDeqOffsetPvIdx,
  kQuantPIdx,
  kLogNIdx,
  kQSeqLenIdx,
  kKVSeqLenIdx,
  kHeadNumIdx,
  kScaleValueIdx,
  kKvHeadNumIdx,
  kMaskTypeIdx,
  kKernelTypeIdx,
  kWindowSizeIdx,
  kCacheTypeIdx,
  kCacheModeIdx,
  kInputNums
};

enum FlashAttentionEncoderOutputIndex : int { kAttentionOutIdx = 0, kOutputNums };

class OPS_API FlashAttentionEncoderOpFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  bool GeneralInferRegistered() const override { return true; }
  std::set<int64_t> GetValueDependArgIndices() const override {
    return {kQSeqLenIdx, kKVSeqLenIdx, kHeadNumIdx, kScaleValueIdx, kKvHeadNumIdx, kMaskTypeIdx, kKernelTypeIdx,
            kWindowSizeIdx, kCacheTypeIdx, kCacheModeIdx};
  };
};

class CustomFlashAttentionEncoder : public InternalKernelMod {
 public:
  CustomFlashAttentionEncoder() = default;
  ~CustomFlashAttentionEncoder() override = default;

 protected:
  void InitKernelInputsOutputsIndex() override;
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs,
                                       const std::vector<KernelTensor *> &ms_inputs,
                                       const std::vector<KernelTensor *> &ms_outputs) override;
  bool UpdateParam(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;
  uint64_t GenerateTilingKey(const std::vector<KernelTensor *> &inputs) override;

 private:
  bool created_flag_{false};
  internal::SelfAttentionParam param_{};
};

}  // namespace ms_custom_ops

#endif  // CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_ENCODER_FLASH_ATTENTION_ENCODER_H_


