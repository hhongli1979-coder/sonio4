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
#include "ccsrc/ops/ms_kernels_internal/paged_attention/paged_attention_common.h"
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "mindspore/include/custom_op_api.h"
#include "ccsrc/base/ms_kernels_internal/pyboost/internal_pyboost_runner.h"
#include "ccsrc/utils/utils.h"
#include "ccsrc/ops/ms_kernels_internal/utils/attention_utils.h"

namespace ms_custom_ops {
class PagedAttentionRunner : public InternalPyboostRunner {
 public:
  PagedAttentionRunner(const std::string &op_name) : InternalPyboostRunner(op_name) {}
  ~PagedAttentionRunner() = default;

  void SetParam(int32_t q_head_num, float qk_scale, int32_t kv_head_num, int32_t mask_type,
                bool batch_run_status_enable, int32_t quant_type, int32_t out_data_type, bool has_quant_offset,
                int32_t compress_type, int32_t calc_type, int32_t scale_type, int32_t input_layout, uint32_t mla_v_dim,
                const std::vector<int32_t> &q_seq_len, const std::vector<int32_t> &kv_seq_len,
                std::vector<int32_t> &batch_run_status) {
    param_.q_head_num = q_head_num;
    param_.tor = qk_scale;
    param_.kv_head_num = kv_head_num;
    param_.batch_run_status_enable = batch_run_status_enable;
    param_.has_quant_offset = has_quant_offset;
    param_.mla_v_dim = mla_v_dim;
    param_.mask_type = static_cast<internal::CustomASDPagedAttentionParam::MaskType>(mask_type);
    param_.quant_type = static_cast<internal::CustomASDPagedAttentionParam::QuantType>(quant_type);
    param_.out_data_type = static_cast<internal::CustomASDPagedAttentionParam::OutDataType>(out_data_type);
    param_.compress_type = static_cast<internal::CustomASDPagedAttentionParam::CompressType>(compress_type);
    param_.calc_type = static_cast<internal::CustomASDPagedAttentionParam::CaclType>(calc_type);
    param_.scale_type = static_cast<internal::CustomASDPagedAttentionParam::ScaleType>(scale_type);
    param_.input_layout = static_cast<internal::CustomASDPagedAttentionParam::InputLayout>(input_layout);
    auto is_q_changed = CheckAndUpdate(q_seq_len, &(param_.q_seq_len));
    auto is_kv_changed = CheckAndUpdate(kv_seq_len, &(param_.kv_seq_len));
    (void)CheckAndUpdate(batch_run_status, &(param_.batch_run_status));

    need_update_param_ = is_q_changed | is_kv_changed;
  }

  void SetInputFormat(PAInputFormat input_format) { input_format_ = input_format; }

 protected:
  bool UpdateParam() override {
    if (created_flag_) {
      // the q_seq_len and kv_seq_len are inited in CreatedKernel, so there is no need to load them again
      created_flag_ = false;
    }

    if (need_update_param_) {
      auto ret = internal_op_->UpdateParam(&param_);
      if (ret != internal::kInternalOk) {
        MS_LOG(ERROR) << "ASD PagedAttention UpdateParam failed in MlaRunner.";
        return false;
      }
      return true;
    }
  }

  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs) override {
    created_flag_ = true;
    if (input_format_ == PAInputFormat::kKVFormatNZ) {
      auto inputs_new = inputs;
      inputs_new[kPagedAttentionInputKeyCacheIndex].SetFormat(internal::kFormatFRACTAL_NZ);
      inputs_new[kPagedAttentionInputValueCacheIndex].SetFormat(internal::kFormatFRACTAL_NZ);
      inputs_new[kPagedAttentionInputAttnMaskIndex].SetFormat(internal::kFormatFRACTAL_NZ);
      return internal::CreateCustomPagedAttentionOp(inputs_new, outputs, param_,
                                                    internal::kInternalCustomPagedAttention);
    }
    return mindspore::internal::CreateCustomPagedAttentionOp(inputs, outputs, param_,
                                                             internal::kInternalCustomPagedAttention);
  }

 private:
  mindspore::internal::CustomASDPagedAttentionParam param_;
  bool created_flag_{true};
  bool need_update_param_{false};
  PAInputFormat input_format_{kKVFormatND};
};

std::vector<ms::Tensor> paged_attention_atb(
  const ms::Tensor &query, const ms::Tensor &key_cache, const ms::Tensor &value_cache, const ms::Tensor &block_tables,
  const ms::Tensor &context_lens, const std::optional<ms::Tensor> &attn_mask,
  const std::optional<ms::Tensor> &batch_run_status, const std::optional<ms::Tensor> &k_descale,
  const std::optional<ms::Tensor> &k_offset, const std::optional<ms::Tensor> &v_descale,
  const std::optional<ms::Tensor> &v_offset, const std::optional<ms::Tensor> &razor_offset,
  const std::optional<ms::Tensor> &p_scale, const std::optional<ms::Tensor> &log_n,
  const std::optional<ms::Tensor> &q_seq_lens, int64_t q_head_num, double qk_scale, int64_t kv_head_num,
  int64_t mask_type, bool batch_run_status_enable, int64_t quant_type, int64_t out_data_type, bool has_quant_offset,
  int64_t compress_type, int64_t calc_type, int64_t scale_type, int64_t input_layout, int64_t mla_v_dim,
  int64_t input_format) {
  static auto op_name = "PagedAttention";
  auto runner = std::make_shared<PagedAttentionRunner>(op_name);
  MS_EXCEPTION_IF_NULL(runner);

  if (!q_seq_lens.has_value()) {
    MS_LOG(EXCEPTION) << "For " << op_name
                      << ", the q_seq_lens and context_lens can not be None, but got q_seq_lens.has_value(): "
                      << q_seq_lens.has_value();
  }
  if (input_format != PAInputFormat::kKVFormatND && input_format != PAInputFormat::kKVFormatNZ) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the input_format is invalid: " << input_format;
  }
  auto q_seq_lens_value = GetValueFromTensor<std::vector<int32_t>>(q_seq_lens.value(), op_name, "q_seq_lens");
  auto context_lens_value = GetValueFromTensor<std::vector<int32_t>>(context_lens, op_name, "context_lens");
  auto batch_run_status_value =
    GetValueFromTensor<std::vector<int32_t>>(batch_run_status.value(), op_name, "context_lens");
  runner->SetInputFormat(static_cast<PAInputFormat>(input_format));
  runner->SetParam(static_cast<int32_t>(q_head_num), static_cast<float>(qk_scale), static_cast<int32_t>(kv_head_num),
                   static_cast<int32_t>(mask_type), batch_run_status_enable, static_cast<int32_t>(quant_type),
                   static_cast<int32_t>(out_data_type), has_quant_offset, static_cast<int32_t>(compress_type),
                   static_cast<int32_t>(calc_type), static_cast<int32_t>(scale_type),
                   static_cast<int32_t>(input_layout), static_cast<uint32_t>(mla_v_dim), q_seq_lens_value,
                   context_lens_value, batch_run_status_value);

  // Setup the runner with all parameters (including hash calculation)
  runner->Setup(op_name, query, key_cache, value_cache, block_tables, context_lens, attn_mask, batch_run_status,
                k_descale, k_offset, v_descale, v_offset, razor_offset, p_scale, log_n, q_seq_lens, q_head_num,
                qk_scale, kv_head_num, mask_type, batch_run_status_enable, quant_type, out_data_type, has_quant_offset,
                compress_type, calc_type, scale_type, input_layout, mla_v_dim);

  auto output_data_type = query.data_type();
  if (query.data_type() == kNumberTypeInt8 && out_data_type != PAOutDataType::kPA_ACL_DT_UNDEFINED) {
    if (out_data_type == PAOutDataType::kPA_ACL_FLOAT16) {
      output_data_type = kNumberTypeFloat16;
    } else if (out_data_type == PAOutDataType::kPA_ACL_BF16) {
      output_data_type = kNumberTypeBFloat16;
    }
  }
  auto attn_out = ms::Tensor(output_data_type, query.shape());

  std::vector<ms::Tensor> inputs = {query,
                                    key_cache,
                                    value_cache,
                                    block_tables,
                                    GetTensorOrEmpty(attn_mask),
                                    GetTensorOrEmpty(k_descale),
                                    GetTensorOrEmpty(k_offset),
                                    GetTensorOrEmpty(v_descale),
                                    GetTensorOrEmpty(v_offset),
                                    GetTensorOrEmpty(razor_offset),
                                    GetTensorOrEmpty(p_scale),
                                    GetTensorOrEmpty(log_n)};
  std::vector<ms::Tensor> outputs = {attn_out};
  runner->GetOrCreateKernel(inputs, outputs);
  runner->Run(inputs, outputs);
  return outputs;
}

auto pyboost_paged_attention(const ms::Tensor &query, const ms::Tensor &key_cache, const ms::Tensor &value_cache,
                             const ms::Tensor &block_tables, const ms::Tensor &context_lens,
                             const std::optional<ms::Tensor> &attn_mask,
                             const std::optional<ms::Tensor> &batch_run_status,
                             const std::optional<ms::Tensor> &k_descale, const std::optional<ms::Tensor> &k_offset,
                             const std::optional<ms::Tensor> &v_descale, const std::optional<ms::Tensor> &v_offset,
                             const std::optional<ms::Tensor> &razor_offset, const std::optional<ms::Tensor> &p_scale,
                             const std::optional<ms::Tensor> &log_n, const std::optional<ms::Tensor> &q_seq_lens,
                             int64_t q_head_num, double qk_scale, int64_t kv_head_num, int64_t mask_type,
                             bool batch_run_status_enable, int64_t quant_type, int64_t out_data_type,
                             bool has_quant_offset, int64_t compress_type, int64_t calc_type, int64_t scale_type,
                             int64_t input_layout, int64_t mla_v_dim, int64_t input_format) {
  return ms::pynative::PyboostRunner::Call<PAOutputIndex::kPagedAttentionOutputNum>(
    paged_attention_atb, query, key_cache, value_cache, block_tables, context_lens, attn_mask, batch_run_status,
    k_descale, k_offset, v_descale, v_offset, razor_offset, p_scale, log_n, q_seq_lens, q_head_num, qk_scale,
    kv_head_num, mask_type, batch_run_status_enable, quant_type, out_data_type, has_quant_offset, compress_type,
    calc_type, scale_type, input_layout, mla_v_dim, input_format);
}
}  // namespace ms_custom_ops

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
  m.def("paged_attention", &ms_custom_ops::pyboost_paged_attention, "PagedAttention", pybind11::arg("query"),
        pybind11::arg("key_cache"), pybind11::arg("value_cache"), pybind11::arg("block_tables"),
        pybind11::arg("context_lens"), pybind11::arg("attn_mask") = std::nullopt,
        pybind11::arg("batch_run_status") = std::nullopt, pybind11::arg("k_descale") = std::nullopt,
        pybind11::arg("k_offset") = std::nullopt, pybind11::arg("v_descale") = std::nullopt,
        pybind11::arg("v_offset") = std::nullopt, pybind11::arg("razor_offset") = std::nullopt,
        pybind11::arg("p_scale") = std::nullopt, pybind11::arg("log_n") = std::nullopt,
        pybind11::arg("q_seq_lens") = std::nullopt, pybind11::arg("q_head_num") = 0, pybind11::arg("qk_scale") = 1.0,
        pybind11::arg("kv_head_num") = 0, pybind11::arg("mask_type") = 0,
        pybind11::arg("batch_run_status_enable") = false, pybind11::arg("quant_type") = 0,
        pybind11::arg("out_data_type") = -1, pybind11::arg("has_quant_offset") = false,
        pybind11::arg("compress_type") = 0, pybind11::arg("calc_type") = 0, pybind11::arg("scale_type") = 0,
        pybind11::arg("input_layout") = 0, pybind11::arg("mla_v_dim") = 0, pybind11::arg("input_format") = 0);
}
