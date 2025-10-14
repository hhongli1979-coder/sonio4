/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the the Apache License, Version 2.0 (the "License");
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

#include "flash_attention_score.h"

namespace ms_custom_ops {

namespace {
inline bool IsNoneTensor(const InferInfoPtr &info) { return info->IsNone(); }

inline bool IsOptionalNone(const InferInfoPtr &info) { return info->IsNone(); }

inline bool IsDynamicRank(const std::vector<int64_t> &shape) {
  return shape.size() == 1 && shape[0] == abstract::Shape::kShapeRankAny;
}
}  // namespace

ShapeArray CustomFlashAttentionScoreOpFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                           const InferInfoPtrList &input_infos) const {
  // Query/Key/Value shapes
  auto query_shape = input_infos[kFASQueryIdx]->GetShape();
  auto key_shape = input_infos[kFASKeyIdx]->GetShape();
  auto value_shape = input_infos[kFASValueIdx]->GetShape();

  // Default softmax shape is dynamic rank
  ShapeVector softmax_shape = {abstract::Shape::kShapeRankAny};

  // If input_layout is provided and static, infer better shapes
  if (!IsOptionalNone(input_infos[kFASInputLayoutIdx])) {
    auto layout = input_infos[kFASInputLayoutIdx]->GetScalarValueWithCheck<int64_t>();
    // If layout is TND or TH, softmax dims depend on sequence dims
    if (layout == internal::FlashAttentionScoreParam::InputLayoutMode::TND) {
      if (!IsDynamicRank(query_shape)) {
        softmax_shape = {query_shape[0], query_shape[1], kFASoftmaxLastDim};
      } else {
        softmax_shape = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, kFASoftmaxLastDim};
      }
    } else if (layout == internal::FlashAttentionScoreParam::InputLayoutMode::TH) {
      if (!IsDynamicRank(query_shape)) {
        softmax_shape = {query_shape[0], query_shape[1] * static_cast<int64_t>(kFASoftmaxLastDim)};
      } else {
        softmax_shape = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
      }
    } else {
      // BSH/BNSD/SBH/BSND: (B, Nq, S1, 8)
      size_t seq_index = 1;  // default BSH
      size_t batch_index = 0;
      if (layout == internal::FlashAttentionScoreParam::InputLayoutMode::SBH) {
        seq_index = 0;
        batch_index = 1;
      } else if (layout == internal::FlashAttentionScoreParam::InputLayoutMode::BNSD) {
        seq_index = 2;
        batch_index = 0;
      }
      if (!IsDynamicRank(query_shape)) {
        // head_num may be unknown at compile time; if provided use it otherwise keep dynamic
        int64_t head_num = abstract::Shape::kShapeDimAny;
        if (!IsOptionalNone(input_infos[kFASHeadNumIdx])) {
          head_num = input_infos[kFASHeadNumIdx]->GetScalarValueWithCheck<int64_t>();
        }
        softmax_shape = {query_shape[batch_index], head_num, query_shape[seq_index], kFASoftmaxLastDim};
      } else {
        softmax_shape = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                         kFASoftmaxLastDim};
      }
    }
  }

  // attention_out shape equals query but value head dim overrides if hidden layout
  auto attention_out_shape = query_shape;
  if (!IsDynamicRank(query_shape) && !IsDynamicRank(value_shape) && attention_out_shape.size() == value_shape.size()) {
    // Best effort: if head dim position is identical, set to value dim when applicable
    if (!attention_out_shape.empty()) {
      attention_out_shape.back() = value_shape.back();
    }
  }

  // Return tuple: softmax_max, softmax_sum, softmax_out, attention_out
  return {softmax_shape, softmax_shape, {1}, attention_out_shape};
}

std::vector<TypeId> CustomFlashAttentionScoreOpFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                   const InferInfoPtrList &input_infos) const {
  auto q_type = input_infos[kFASQueryIdx]->GetType();
  // outputs: float32, float32, q_type, q_type
  return {TypeId::kNumberTypeFloat32, TypeId::kNumberTypeFloat32, q_type, q_type};
}

void CustomFlashAttentionScore::ExtractSeqLenFromInput(KernelTensor *const seq_len_tensor,
                                                       std::vector<int32_t> *seq_len) {
  MS_EXCEPTION_IF_NULL(seq_len_tensor);
  MS_EXCEPTION_IF_NULL(seq_len);
  seq_len->clear();
  TypeId dtype = seq_len_tensor->dtype_id();
  if (dtype == kNumberTypeInt64) {
    const auto &vec64 = seq_len_tensor->GetValueWithCheck<std::vector<int64_t>>();
    seq_len->assign(vec64.begin(), vec64.end());
  } else if (dtype == kNumberTypeInt32) {
    *seq_len = seq_len_tensor->GetValueWithCheck<std::vector<int32_t>>();
  } else {
    MS_LOG(EXCEPTION) << "sequence length data type must be Int32 or Int64, but got " << TypeIdToString(dtype);
  }
}

bool CustomFlashAttentionScore::NeedUpdateSeqLen(const std::vector<int32_t> &old_seq_len,
                                                 const std::vector<int32_t> &new_seq_len) const {
  if (old_seq_len.size() != new_seq_len.size()) {
    return true;
  }
  for (size_t i = 0; i < new_seq_len.size(); ++i) {
    if (old_seq_len[i] != new_seq_len[i]) {
      return true;
    }
  }
  return false;
}

bool CustomFlashAttentionScore::UpdateSeqLensIfNeeded(const std::vector<KernelTensor *> &inputs) {
  bool updated = false;
  // actual_seq_qlen
  if (inputs[kFASActualSeqQIdx]->type_id() != kMetaTypeNone) {
    std::vector<int32_t> q_seq;
    ExtractSeqLenFromInput(inputs[kFASActualSeqQIdx], &q_seq);
    if (NeedUpdateSeqLen(param_.q_seq_len, q_seq)) {
      param_.q_seq_len = std::move(q_seq);
      updated = true;
    }
  }
  // actual_seq_kvlen
  if (inputs[kFASActualSeqKVIdx]->type_id() != kMetaTypeNone) {
    std::vector<int32_t> kv_seq;
    ExtractSeqLenFromInput(inputs[kFASActualSeqKVIdx], &kv_seq);
    if (NeedUpdateSeqLen(param_.kv_seq_len, kv_seq)) {
      param_.kv_seq_len = std::move(kv_seq);
      updated = true;
    }
  }
  return updated;
}

internal::InternalOpPtr CustomFlashAttentionScore::CreateKernel(const internal::InputsImmutableInfoList &inputs_ii,
                                                               const internal::OutputsImmutableInfoList &outputs_ii,
                                                               const std::vector<KernelTensor *> &ms_inputs,
                                                               const std::vector<KernelTensor *> &ms_outputs) {
  // Fill param_ from inputs
  if (ms_inputs.size() < static_cast<size_t>(kFASInputsNum)) {
    MS_LOG(EXCEPTION) << "For op " << kernel_name_ << ", inputs number should be not less than " << kFASInputsNum
                      << ", but got " << ms_inputs.size();
  }

  if (ms_inputs[kFASAttnMaskIdx]->type_id() != kMetaTypeNone) {
    param_.mask_dtype = TransInternalDataType(ms_inputs[kFASAttnMaskIdx]->dtype_id());
    param_.mask_dims = ms_inputs[kFASAttnMaskIdx]->GetShapeVector();
  }

  if (ms_inputs[kFASHeadNumIdx]->type_id() != kMetaTypeNone) {
    param_.head_num = static_cast<int32_t>(ms_inputs[kFASHeadNumIdx]->GetValueWithCheck<int64_t>());
  }
  if (ms_inputs[kFASScaleValueIdx]->type_id() != kMetaTypeNone) {
    param_.tor = ms_inputs[kFASScaleValueIdx]->GetValueWithCheck<float>();
  }
  if (ms_inputs[kFASPreTokensIdx]->type_id() != kMetaTypeNone) {
    param_.pre_tokens = static_cast<int32_t>(ms_inputs[kFASPreTokensIdx]->GetValueWithCheck<int64_t>());
  }
  if (ms_inputs[kFASNextTokensIdx]->type_id() != kMetaTypeNone) {
    param_.next_tokens = static_cast<int32_t>(ms_inputs[kFASNextTokensIdx]->GetValueWithCheck<int64_t>());
  }
  if (ms_inputs[kFASInnerPreciseIdx]->type_id() != kMetaTypeNone) {
    param_.inner_precise = static_cast<int32_t>(ms_inputs[kFASInnerPreciseIdx]->GetValueWithCheck<int64_t>());
  }
  if (ms_inputs[kFASInputLayoutIdx]->type_id() != kMetaTypeNone) {
    param_.input_layout = static_cast<int32_t>(ms_inputs[kFASInputLayoutIdx]->GetValueWithCheck<int64_t>());
  }
  if (ms_inputs[kFASSparseModeIdx]->type_id() != kMetaTypeNone) {
    param_.sparse_mode = static_cast<int32_t>(ms_inputs[kFASSparseModeIdx]->GetValueWithCheck<int64_t>());
  }

  (void)UpdateSeqLensIfNeeded(ms_inputs);

  created_flag_ = true;
  return internal::CreateFlashAttentionScoreOp(inputs_ii, outputs_ii, param_,
                                               internal::kInternalFlashAttentionScoreOpName);
}

bool CustomFlashAttentionScore::UpdateParam(const std::vector<KernelTensor *> &inputs,
                                            const std::vector<KernelTensor *> &outputs) {
  if (created_flag_) {
    created_flag_ = false;
    return true;
  }
  bool need_update = UpdateSeqLensIfNeeded(inputs);
  if (need_update) {
    auto ret = internal_op_->UpdateParam(&param_);
    if (ret != internal::kInternalOk) {
      MS_LOG(ERROR) << "CustomFlashAttentionScore UpdateParam failed, kernel_name: " << kernel_name_;
      return false;
    }
    return true;
  }
  return true;
}

uint64_t CustomFlashAttentionScore::GenerateTilingKey(const std::vector<KernelTensor *> &inputs) {
  return InternalTilingCache::GenerateKey(kernel_name_, inputs, param_.q_seq_len, param_.kv_seq_len);
}

void CustomFlashAttentionScore::InitKernelInputsOutputsIndex() {
  // Map only the tensors that are passed through internal interface
  // Follow internal mapping: inputs -> [query, key, value, real_shift, attn_mask]; outputs -> [attention_out]
  kernel_inputs_index_ = {kFASQueryIdx, kFASKeyIdx, kFASValueIdx, kFASRealShiftIdx, kFASAttnMaskIdx};
  kernel_outputs_index_ = {kFASOutAttention};
}

}  // namespace ms_custom_ops

REG_GRAPH_MODE_OP(flash_attention_score, ms_custom_ops::CustomFlashAttentionScoreOpFuncImpl,
                  ms_custom_ops::CustomFlashAttentionScore);


