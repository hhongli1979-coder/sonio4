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

#ifndef CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_SCORE_FLASH_ATTENTION_SCORE_RUNNER_H_
#define CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_SCORE_FLASH_ATTENTION_SCORE_RUNNER_H_

#include <optional>
#include <string>
#include <vector>
#include <cstdint>

#include "internal_kernel_mod.h"
#include "internal_pyboost_runner.h"
#include "ir/tensor.h"

namespace ms_custom_ops {

class FlashAttentionScoreRunner : public InternalPyboostRunner {
 public:
  using InternalPyboostRunner::InternalPyboostRunner;
  void SetSeqLen(const std::optional<ms::Tensor> &actual_seq_q, const std::optional<ms::Tensor> &actual_seq_kv);
  void SetParam(const int64_t &head_num, const float &scale_value, const int64_t &pre_tokens,
                const int64_t &next_tokens, const int64_t &inner_precise, const int64_t &input_layout,
                const int64_t &sparse_mode);

 protected:
  bool UpdateParam() override;
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs) override;

 private:
  bool created_flag_{false};
  internal::FlashAttentionScoreParam param_{};
};

}  // namespace ms_custom_ops

// Exported function signatures for pybind binding from a single module TU
std::vector<ms::Tensor> npu_flash_attention_score(
  const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &value, const std::optional<ms::Tensor> &real_shift,
  const std::optional<ms::Tensor> &drop_mask, const std::optional<ms::Tensor> &padding_mask,
  const std::optional<ms::Tensor> &attn_mask, const std::vector<int64_t> &prefix,
  const std::optional<ms::Tensor> &actual_seq_qlen, const std::optional<ms::Tensor> &actual_seq_kvlen,
  const int64_t &head_num, const float &keep_prob, const float &scale_value, const int64_t &pre_tokens,
  const int64_t &next_tokens, const int64_t &inner_precise, const int64_t &input_layout, const int64_t &sparse_mode);

std::vector<ms::Tensor> pyboost_flash_attention_score(
  const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &value, const std::optional<ms::Tensor> &real_shift,
  const std::optional<ms::Tensor> &drop_mask, const std::optional<ms::Tensor> &padding_mask,
  const std::optional<ms::Tensor> &attn_mask, const std::vector<int64_t> &prefix,
  const ms::Tensor &actual_seq_qlen, const ms::Tensor &actual_seq_kvlen, const int64_t &head_num, const float &keep_prob,
  const float &scale_value, const int64_t &pre_tokens, const int64_t &next_tokens, const int64_t &inner_precise,
  const int64_t &input_layout, const int64_t &sparse_mode);

#endif  // CCSRC_OPS_MS_KERNELS_INTERNAL_FLASH_ATTENTION_SCORE_FLASH_ATTENTION_SCORE_RUNNER_H_


