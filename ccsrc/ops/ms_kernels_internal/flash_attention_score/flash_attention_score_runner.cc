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

#include "flash_attention_score_runner.h"
#include "ccsrc/utils/utils.h"

namespace ms_custom_ops {

namespace {
inline void ExtractSeqLen(const ms::Tensor &x, std::vector<int32_t> *out) {
  MS_EXCEPTION_IF_NULL(out);
  auto ptr = x.tensor();
  auto data = static_cast<int32_t *>(ptr->data_c());
  if (data == nullptr) {
    MS_LOG(EXCEPTION) << "ExtractSeqLen got nullptr data.";
  }
  out->clear();
  for (size_t i = 0; i < x.numel(); ++i) {
    out->push_back(data[i]);
  }
}
}  // namespace

void FlashAttentionScoreRunner::SetSeqLen(const std::optional<ms::Tensor> &actual_seq_q,
                                          const std::optional<ms::Tensor> &actual_seq_kv) {
  if (actual_seq_q.has_value()) {
    ExtractSeqLen(actual_seq_q.value(), &param_.q_seq_len);
  }
  if (actual_seq_kv.has_value()) {
    ExtractSeqLen(actual_seq_kv.value(), &param_.kv_seq_len);
  }
}

void FlashAttentionScoreRunner::SetParam(const int64_t &head_num, const float &scale_value, const int64_t &pre_tokens,
                                         const int64_t &next_tokens, const int64_t &inner_precise,
                                         const int64_t &input_layout, const int64_t &sparse_mode) {
  param_.head_num = static_cast<int32_t>(head_num);
  param_.tor = scale_value;
  param_.pre_tokens = static_cast<int32_t>(pre_tokens);
  param_.next_tokens = static_cast<int32_t>(next_tokens);
  param_.inner_precise = static_cast<int32_t>(inner_precise);
  param_.input_layout = static_cast<int32_t>(input_layout);
  param_.sparse_mode = static_cast<int32_t>(sparse_mode);
}

bool FlashAttentionScoreRunner::UpdateParam() {
  if (created_flag_) {
    created_flag_ = false;
    return true;
  }
  if (internal_op_ == nullptr) {
    MS_LOG(ERROR) << "FlashAttentionScoreRunner UpdateParam failed, internal_op_ is nullptr.";
    return false;
  }
  auto ret = internal_op_->UpdateParam(&param_);
  if (ret != internal::kInternalOk) {
    MS_LOG(ERROR) << "FlashAttentionScoreRunner UpdateParam failed.";
    return false;
  }
  return true;
}

internal::InternalOpPtr FlashAttentionScoreRunner::CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                                                const internal::OutputsImmutableInfoList &outputs) {
  created_flag_ = true;
  return internal::CreateFlashAttentionScoreOp(inputs, outputs, param_,
                                               internal::kInternalFlashAttentionScoreOpName);
}

}  // namespace ms_custom_ops

namespace {
// Generate output tensors based on inputs and layout
inline ms::Tensor GenSoftmaxTensor(const ms::Tensor &query, const int64_t &input_layout) {
  using Mode = internal::FlashAttentionScoreParam::InputLayoutMode;
  auto qshape = query.shape();
  if (input_layout == Mode::TND) {
    return ms::Tensor(TypeId::kNumberTypeFloat32, {qshape[0], qshape[1], 8});
  }
  if (input_layout == Mode::TH) {
    return ms::Tensor(TypeId::kNumberTypeFloat32, {qshape[0], qshape[1] * 8});
  }
  // default BSH-like
  return ms::Tensor(TypeId::kNumberTypeFloat32, {qshape[0], qshape[1], qshape[2], 8});
}

inline ms::Tensor GenSoftmaxOutPlaceholder() {
  return ms::Tensor(TypeId::kNumberTypeFloat16, {1});
}

inline ms::Tensor GenAttentionOutTensor(const ms::Tensor &query, const ms::Tensor &value) {
  auto qshape = query.shape();
  auto vshape = value.shape();
  auto out_shape = qshape;
  if (!out_shape.empty()) {
    out_shape.back() = vshape.back();
  }
  return ms::Tensor(value.data_type(), out_shape);
}
}  // namespace

std::vector<ms::Tensor> npu_flash_attention_score(
  const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &value, const std::optional<ms::Tensor> &real_shift,
  const std::optional<ms::Tensor> &drop_mask, const std::optional<ms::Tensor> &padding_mask,
  const std::optional<ms::Tensor> &attn_mask, const std::vector<int64_t> &prefix,
  const std::optional<ms::Tensor> &actual_seq_qlen, const std::optional<ms::Tensor> &actual_seq_kvlen,
  const int64_t &head_num, const float &keep_prob, const float &scale_value, const int64_t &pre_tokens,
  const int64_t &next_tokens, const int64_t &inner_precise, const int64_t &input_layout, const int64_t &sparse_mode) {
  const std::string op_name = "FlashAttentionScore";
  auto runner = std::make_shared<ms_custom_ops::FlashAttentionScoreRunner>(op_name);
  MS_EXCEPTION_IF_NULL(runner);

  runner->SetParam(head_num, scale_value, pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);
  runner->SetSeqLen(actual_seq_qlen, actual_seq_kvlen);

  runner->Setup(op_name, query, key, value, GetTensorOrEmpty(real_shift), GetTensorOrEmpty(attn_mask),
                GetTensorOrEmpty(actual_seq_qlen), GetTensorOrEmpty(actual_seq_kvlen), head_num, keep_prob, scale_value,
                pre_tokens, next_tokens, inner_precise, input_layout, sparse_mode);

  auto softmax_max = GenSoftmaxTensor(query, input_layout);
  auto softmax_sum = GenSoftmaxTensor(query, input_layout);
  auto softmax_out = GenSoftmaxOutPlaceholder();
  auto attention_out = GenAttentionOutTensor(query, value);

  std::vector<ms::Tensor> inputs = {query,
                                    key,
                                    value,
                                    GetTensorOrEmpty(real_shift),
                                    GetTensorOrEmpty(drop_mask),
                                    GetTensorOrEmpty(padding_mask),
                                    GetTensorOrEmpty(attn_mask)};
  // prefix passed by attribute-vector interface on runner.Setup; ignored in tensors
  // Launch internal with attention_out only as underlying output
  std::vector<ms::Tensor> internal_outputs = {attention_out};
  runner->GetOrCreateKernel(inputs, internal_outputs);
  runner->Run(inputs, internal_outputs);
  // Return full 4 outputs as API contract
  return {softmax_max, softmax_sum, softmax_out, attention_out};
}

auto pyboost_flash_attention_score(
  const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &value, const std::optional<ms::Tensor> &real_shift,
  const std::optional<ms::Tensor> &drop_mask, const std::optional<ms::Tensor> &padding_mask,
  const std::optional<ms::Tensor> &attn_mask, const std::vector<int64_t> &prefix,
  const ms::Tensor &actual_seq_qlen, const ms::Tensor &actual_seq_kvlen, const int64_t &head_num, const float &keep_prob,
  const float &scale_value, const int64_t &pre_tokens, const int64_t &next_tokens, const int64_t &inner_precise,
  const int64_t &input_layout, const int64_t &sparse_mode) {
  return ms::pynative::PyboostRunner::Call<4>(ms_custom_ops::npu_flash_attention_score, query, key, value, real_shift,
                                              drop_mask, padding_mask, attn_mask, prefix, actual_seq_qlen,
                                              actual_seq_kvlen, head_num, keep_prob, scale_value, pre_tokens,
                                              next_tokens, inner_precise, input_layout, sparse_mode);
}

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
  m.def("flash_attention_score", &pyboost_flash_attention_score, "FlashAttentionScore", pybind11::arg("query"),
        pybind11::arg("key"), pybind11::arg("value"), pybind11::arg("real_shift") = std::nullopt,
        pybind11::arg("drop_mask") = std::nullopt, pybind11::arg("padding_mask") = std::nullopt,
        pybind11::arg("attn_mask") = std::nullopt, pybind11::arg("prefix") = std::vector<int64_t>{},
        pybind11::arg("actual_seq_qlen"), pybind11::arg("actual_seq_kvlen"), pybind11::arg("head_num"),
        pybind11::arg("keep_prob") = 1.0f, pybind11::arg("scale_value") = 1.0f,
        pybind11::arg("pre_tokens") = static_cast<int64_t>(2147483647),
        pybind11::arg("next_tokens") = static_cast<int64_t>(2147483647), pybind11::arg("inner_precise") = 0,
        pybind11::arg("input_layout") = static_cast<int64_t>(0), pybind11::arg("sparse_mode") = 0);
}


