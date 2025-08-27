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

#include "ccsrc/ops/ms_kernels_internal/utils/attention_utils.h"
#include "ccsrc/base/ms_kernels_internal/graphmode/internal_kernel_mod.h"
#include "mindspore/include/custom_op_api.h"
#include "mindspore/core/include/mindapi/ir/tensor.h"
#include "mindspore/ops/kernel/ascend/acl_ir/acl_convert.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/ccsrc/ms_extension/api.h"
#include "mindspore/core/include/ops/base_operator.h"
#include "mindspore/core/include/ops/ops_func_impl/op_func_impl.h"
#include "mindspore/core/include/ops/ops_func_impl/simple_infer.h"
#include "mindspore/core/include/utils/check_convert_utils.h"
#include "mindspore/ccsrc/include/backend/common/ms_device_shape_transfer.h"

namespace ms_custom_ops {

static void CheckParams(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) {
  auto q_head_num = input_infos[kPagedAttentionInputQHeadNumIndex]->GetScalarValueWithCheck<int64_t>();
  MS_CHECK_VALUE(q_head_num != 0,
                 CheckAndConvertUtils::FormatCommMsg("For PagedAttention the q_head_num should not be 0, but got 0."));
  auto scale_type = input_infos[kPagedAttentionInputScaleTypeIndex]->GetScalarValueWithCheck<int64_t>();
  auto quant_type = input_infos[kPagedAttentionInputQuantTypeIndex]->GetScalarValueWithCheck<int64_t>();
  if (scale_type == PAScaleType::kPA_SCALE_TYPE_LOGN) {
    MS_CHECK_VALUE(
      ((quant_type != PAQuantType::kPA_TYPE_QUANT_QKV_OFFLINE) &&
       (quant_type != PAQuantType::kPA_TYPE_QUANT_QKV_ONLINE)),
      CheckAndConvertUtils::FormatCommMsg(
        "In PA scale type logn mode, quant is 2(Quant_QKV_OFFLINE) or 3(Quant_QKV_ONLINE) is not supported."));
  }
  auto mla_v_head_size = input_infos[kPagedAttentionInputMlaVDimHeadSizeIndex]->GetScalarValueWithCheck<int64_t>();
  MS_CHECK_VALUE(((mla_v_head_size >= 0 && mla_v_head_size <= 576)),
                 CheckAndConvertUtils::FormatCommMsg(
                   "For PagedAttention(MLA mode) the value head size should be [0, 576], but got ", mla_v_head_size));

  auto input_layout = input_infos[kPagedAttentionInputInputLayoutIndex]->GetScalarValueWithCheck<int64_t>();
  MS_CHECK_VALUE(
    ((input_layout == PAInputLayout::kPA_INPUT_LAYOUT_BNSD || input_layout == PAInputLayout::kPA_INPUT_LAYOUT_BSND)),
    CheckAndConvertUtils::FormatCommMsg("For PagedAttention the input layout should be 0(BSND)/1(BNSD), but got ",
                                        input_layout));
  auto calc_type = input_infos[kPagedAttentionInputCalcTypeIndex]->GetScalarValueWithCheck<int64_t>();
  MS_CHECK_VALUE(((calc_type == PACalcType::kPA_CALC_TYPE_SPEC || calc_type == PACalcType::kPA_CALC_TYPE_UNDEFINED)),
                 CheckAndConvertUtils::FormatCommMsg(
                   "For PagedAttention the calc_type should be 0(disable MTP)/1(enable MTP), but got ", calc_type));
  if (calc_type == PACalcType::kPA_CALC_TYPE_SPEC) {
    MS_CHECK_VALUE(
      (quant_type == PAQuantType::kPA_TYPE_QUANT_UNDEFINED),
      CheckAndConvertUtils::FormatCommMsg(
        "In PA MTP scene, quant mode should be 0(TYPE_QUANT_UNQUANT/TYPE_QUANT_UNDEFINED), but now got ", quant_type));
  }
  auto compress_type = input_infos[kPagedAttentionInputCompressTypeIndex]->GetScalarValueWithCheck<int64_t>();
  MS_CHECK_VALUE(
    (compress_type != PACompressType::kPA_COMPRESS_TYPE_MAX),
    CheckAndConvertUtils::FormatCommMsg("In PA compress scene, compress type should not be 3(kPA_COMPRESS_TYPE_MAX)."));
  if (compress_type == PACompressType::kPA_COMPRESS_TYPE_KVHEAD ||
      compress_type == PACompressType::kPA_COMPRESS_TYPE_KVHEAD_ROPE) {
    MS_CHECK_VALUE(
      (quant_type == PAQuantType::kPA_TYPE_QUANT_QKV_OFFLINE || quant_type == PAQuantType::kPA_TYPE_QUANT_QKV_OFFLINE),
      CheckAndConvertUtils::FormatCommMsg("In PA compress scene, quant mode should not be "
                                          "2(kPA_TYPE_QUANT_QKV_OFFLINE)/3(kPA_TYPE_QUANT_QKV_OFFLINE), but now got ",
                                          quant_type));
  }
  auto mask_type = input_infos[kPagedAttentionInputMaskTypeIndex]->GetScalarValueWithCheck<int64_t>();
  if (compress_type == PACompressType::kPA_COMPRESS_TYPE_KVHEAD_ROPE) {
    MS_CHECK_VALUE((mask_type == PAMaskType::kPA_MASK_UNDEFINED),
                   CheckAndConvertUtils::FormatCommMsg("In PA COMPRESS_TYPE_KVHEAD_ROPE scene, mask type should not be "
                                                       "0(PA_MASK_UNDEFINED), but now got ",
                                                       mask_type));
  }
}

static void CheckShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) {
  auto query_shape = input_infos[kPagedAttentionInputQueryIndex]->GetShape();
  auto key_cache_shape = input_infos[kPagedAttentionInputKeyCacheIndex]->GetShape();
  auto value_cache_shape = input_infos[kPagedAttentionInputValueCacheIndex]->GetShape();
  auto block_tables_shape = input_infos[kPagedAttentionInputBlockTablesIndex]->GetShape();
  auto context_len_shape = input_infos[kPagedAttentionInputContextLensIndex]->GetShape();
  if (!input_infos[kPagedAttentionInputQueryIndex]->IsDynamic()) {
    MS_CHECK_VALUE(query_shape.size() == kPAQShapeRank,
                   CheckAndConvertUtils::FormatCommMsg("For PA The rank of query must be ", kPAQShapeRank,
                                                       ", but got shape: ", query_shape));
  }

  if (!input_infos[kPagedAttentionInputKeyCacheIndex]->IsDynamic()) {
    MS_CHECK_VALUE(key_cache_shape.size() == kPAKVCacheRank,
                   CheckAndConvertUtils::FormatCommMsg("For PA The rank of key_cache must be ", kPAKVCacheRank,
                                                       ", but got shape: ", key_cache_shape));
  }

  if (!input_infos[kPagedAttentionInputValueCacheIndex]->IsDynamic()) {
    MS_CHECK_VALUE(value_cache_shape.size() == kPAKVCacheRank,
                   CheckAndConvertUtils::FormatCommMsg("For PA The rank of value_cache must be ", kPAKVCacheRank,
                                                       ", but got shape: ", value_cache_shape));
  }

  if (!input_infos[kPagedAttentionInputBlockTablesIndex]->IsDynamic()) {
    MS_CHECK_VALUE(block_tables_shape.size() == kPABlockTableRank,
                   CheckAndConvertUtils::FormatCommMsg("For PA The rank of block table must be ", kPABlockTableRank,
                                                       ", but got shape: ", block_tables_shape));
  }

  if (!input_infos[kPagedAttentionInputContextLensIndex]->IsDynamic()) {
    MS_CHECK_VALUE(context_len_shape.size() == kPAContextLenRank,
                   CheckAndConvertUtils::FormatCommMsg("For PA The rank of context len must be ", kPAContextLenRank,
                                                       ", but got shape: ", context_len_shape));
  }
}

static void CheckQuantShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) {
  auto quant_type = input_infos[kPagedAttentionInputQuantTypeIndex]->GetScalarValueWithCheck<int64_t>();
  auto key_cache_shape = input_infos[kPagedAttentionInputKeyCacheIndex]->GetShape();
  auto value_cache_shape = input_infos[kPagedAttentionInputValueCacheIndex]->GetShape();
  if (!input_infos[kPagedAttentionInputKeyCacheIndex]->IsDynamic() &&
      !input_infos[kPagedAttentionInputValueCacheIndex]->IsDynamic() && (quant_type != kPA_TYPE_QUANT_UNQUANT)) {
    auto key_head_dim = key_cache_shape[key_cache_shape.size() - 1];
    auto value_head_dim = value_cache_shape[value_cache_shape.size() - 1];
    MS_CHECK_VALUE(
      ((key_head_dim == value_head_dim) && ((key_head_dim > 0) && (key_head_dim <= 256) && (value_head_dim > 0) &&
                                            (value_head_dim <= 256) && (value_head_dim * key_head_dim <= 128 * 128))),
      CheckAndConvertUtils::FormatCommMsg(
        "For PA keycache and value cache must be eqaul in head_dim, and "
        "k_head_dim/v_head_dim in (0, 256], and k_head_dim * v_head_dim <= 128*128.But got k_head_dim:",
        key_head_dim, ", v_head_dim: ", value_head_dim));
  }
}

static void CheckType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) {
  auto quant_type = input_infos[kPagedAttentionInputQuantTypeIndex]->GetScalarValueWithCheck<int64_t>();
  auto query_dtype = input_infos[kPagedAttentionInputQueryIndex]->GetType();
  auto key_cache_dtype = input_infos[kPagedAttentionInputKeyCacheIndex]->GetType();
  auto value_cache_dtype = input_infos[kPagedAttentionInputValueCacheIndex]->GetType();
  if (quant_type == PAQuantType::kPA_TYPE_QUANT_UNQUANT) {
    MS_CHECK_VALUE(((query_dtype == kNumberTypeFloat16) || (query_dtype == kNumberTypeBFloat16)),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For PA in unquant mode, query dtype must be float16/bfloat16, but got type: ", quant_type));
    MS_CHECK_VALUE(
      ((key_cache_dtype == kNumberTypeFloat16) || (key_cache_dtype == kNumberTypeBFloat16)),
      CheckAndConvertUtils::FormatCommMsg(
        "For PA in unquant mode, key cache dtype must be float16/bfloat16, but got type: ", key_cache_dtype));
    MS_CHECK_VALUE(
      ((value_cache_dtype == kNumberTypeFloat16) || (value_cache_dtype == kNumberTypeBFloat16)),
      CheckAndConvertUtils::FormatCommMsg(
        "For PA in unquant mode,value cache dtype must be float16/bfloat16, but got type: ", value_cache_dtype));
  } else if (quant_type == PAQuantType::kPA_TYPE_DEQUANT_FUSION) {
    MS_CHECK_VALUE(((query_dtype == kNumberTypeFloat16) || (query_dtype == kNumberTypeBFloat16)),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For PA in dequant mode, query dtype must be float16/bfloat16, but got type: ", quant_type));
    MS_CHECK_VALUE(((key_cache_dtype == kNumberTypeInt8)),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For PA in dequant mode, key cache dtype must be int8, but got type: ", key_cache_dtype));
    MS_CHECK_VALUE(((value_cache_dtype == kNumberTypeInt8)),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For PA in dequant mode,value cache dtype must be int8, but got type: ", value_cache_dtype));
  } else if (quant_type == PAQuantType::kPA_TYPE_QUANT_QKV_OFFLINE ||
             quant_type == PAQuantType::kPA_TYPE_QUANT_QKV_ONLINE) {
    MS_CHECK_VALUE(((quant_type == kNumberTypeInt8)),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For PA in dequant mode, query dtype must be int8, but got type: ", quant_type));
    MS_CHECK_VALUE(((key_cache_dtype == kNumberTypeInt8)),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For PA in dequant mode, key cache dtype must be int8, but got type: ", key_cache_dtype));
    MS_CHECK_VALUE(((value_cache_dtype == kNumberTypeInt8)),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For PA in dequant mode,value cache dtype must be int8, but got type: ", value_cache_dtype));
  }
}

class OPS_API PagedAttentionFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    if (input_infos.size() != kPagedAttentionInputsNum) {
      MS_LOG(EXCEPTION) << "Paged Attention input args should be equal to " << kPagedAttentionInputsNum
                        << ",but now get " << input_infos.size();
    }

    auto &query_info = input_infos[kPagedAttentionInputQueryIndex];
    auto query_shape = query_info->GetShape();

    CheckShape(primitive, input_infos);
    CheckParams(primitive, input_infos);
    CheckQuantShape(primitive, input_infos);

    if (query_info->IsDynamic() || input_infos[kPagedAttentionInputKeyCacheIndex]->IsDynamic() ||
        input_infos[kPagedAttentionInputValueCacheIndex]->IsDynamic()) {
      return {ShapeVector(abstract::Shape::kShapeRankAny)};
    }

    auto mla_v_dim = input_infos[kPagedAttentionInputMlaVDimHeadSizeIndex]->GetScalarValueWithCheck<int64_t>();
    if (mla_v_dim == 0) {
      return {query_shape};
    }

    auto key_cache_shape = input_infos[kPagedAttentionInputKeyCacheIndex]->GetShape();
    auto k_head_dim = key_cache_shape[key_cache_shape.size() - 1];
    if ((k_head_dim = abstract::Shape::kShapeDimAny) ||
        (query_shape[query_shape.size() - 1] == abstract::Shape::kShapeDimAny)) {
      query_shape[query_shape.size() - 1] = abstract::Shape::kShapeDimAny;

    } else {
      query_shape[query_shape.size() - 1] = query_shape[query_shape.size() - 1] / k_head_dim * mla_v_dim;
    }

    return {query_shape};
  }

  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    CheckType(primitive, input_infos);
    auto quant_type = input_infos[kPagedAttentionInputQuantTypeIndex]->GetScalarValueWithCheck<int64_t>();
    auto query_type = input_infos[kPagedAttentionInputQueryIndex]->GetType();
    if ((quant_type == PAQuantType::kPA_TYPE_QUANT_QKV_ONLINE) ||
        (quant_type == PAQuantType::kPA_TYPE_QUANT_QKV_OFFLINE)) {
      auto out_data_type = input_infos[kPagedAttentionInputOutDataTypeIndex]->GetScalarValueWithCheck<int64_t>();

      switch (out_data_type) {
        case PAOutDataType::kPA_ACL_FLOAT16:
          return {kNumberTypeFloat16};
        case PAOutDataType::kPA_ACL_BF16:
          return {kNumberTypeBFloat16};
        default:
          MS_LOG(EXCEPTION) << "In PA full quant scene, we should set the output data type:1(Float16) or 27(BFloat16)";
      }
    }

    return {query_type};
  }

  bool GeneralInferRegistered() const override { return true; }

  std::set<int64_t> GetValueDependArgIndices() const override {
    return {kPagedAttentionInputContextLensIndex,
            kPagedAttentionInputQSeqLenIndex,
            kPagedAttentionInputQHeadNumIndex,
            kPagedAttentionInputQKScaleIndex,
            kPagedAttentionInputKVHeadNumIndex,
            kPagedAttentionInputMaskTypeIndex,
            kPagedAttentionInputBatchRunStatusEnableIndex,
            kPagedAttentionInputQuantTypeIndex,
            kPagedAttentionInputOutDataTypeIndex,
            kPagedAttentionInputHasQuantOffsetIndex,
            kPagedAttentionInputCompressTypeIndex,
            kPagedAttentionInputCalcTypeIndex,
            kPagedAttentionInputScaleTypeIndex,
            kPagedAttentionInputInputLayoutIndex,
            kPagedAttentionInputMlaVDimHeadSizeIndex,
            kPagedAttentionInputInputFormatIndex};
  }
};

class PagedAttention : public InternalKernelMod {
 public:
  PagedAttention() : InternalKernelMod() {}
  ~PagedAttention() = default;

 protected:
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs,
                                       const std::vector<KernelTensor *> &ms_inputs,
                                       const std::vector<KernelTensor *> &ms_outputs) override {
    param_.q_head_num =
      static_cast<int32_t>(ms_inputs[kPagedAttentionInputQHeadNumIndex]->GetValueWithCheck<int64_t>());
    param_.tor = ms_inputs[kPagedAttentionInputQKScaleIndex]->GetValueWithCheck<float>();
    param_.kv_head_num =
      static_cast<int32_t>(ms_inputs[kPagedAttentionInputKVHeadNumIndex]->GetValueWithCheck<int64_t>());
    param_.mask_type = static_cast<internal::CustomASDPagedAttentionParam::MaskType>(
      ms_inputs[kPagedAttentionInputMaskTypeIndex]->GetValueWithCheck<int64_t>());
    param_.batch_run_status_enable =
      ms_inputs[kPagedAttentionInputBatchRunStatusEnableIndex]->GetValueWithCheck<bool>();
    param_.quant_type = static_cast<internal::CustomASDPagedAttentionParam::QuantType>(
      ms_inputs[kPagedAttentionInputQuantTypeIndex]->GetValueWithCheck<int64_t>());
    param_.out_data_type = static_cast<internal::CustomASDPagedAttentionParam::OutDataType>(
      ms_inputs[kPagedAttentionInputOutDataTypeIndex]->GetValueWithCheck<int64_t>());
    param_.has_quant_offset = ms_inputs[kPagedAttentionInputHasQuantOffsetIndex]->GetValueWithCheck<bool>();
    param_.compress_type = static_cast<internal::CustomASDPagedAttentionParam::CompressType>(
      ms_inputs[kPagedAttentionInputCompressTypeIndex]->GetValueWithCheck<int64_t>());
    param_.calc_type = static_cast<internal::CustomASDPagedAttentionParam::CaclType>(
      ms_inputs[kPagedAttentionInputCalcTypeIndex]->GetValueWithCheck<int64_t>());
    param_.scale_type = static_cast<internal::CustomASDPagedAttentionParam::ScaleType>(
      ms_inputs[kPagedAttentionInputScaleTypeIndex]->GetValueWithCheck<int64_t>());
    param_.input_layout = static_cast<internal::CustomASDPagedAttentionParam::InputLayout>(
      ms_inputs[kPagedAttentionInputInputLayoutIndex]->GetValueWithCheck<int64_t>());
    param_.mla_v_dim =
      static_cast<uint32_t>(ms_inputs[kPagedAttentionInputMlaVDimHeadSizeIndex]->GetValueWithCheck<int64_t>());
    if (param_.calc_type == internal::CustomASDPagedAttentionParam::CaclType::kPACalcTypeSpec) {
      param_.q_seq_len = ms_inputs[kPagedAttentionInputQSeqLenIndex]->GetValueWithCheck<std::vector<int32_t>>();
    }
    param_.kv_seq_len = ms_inputs[kPagedAttentionInputContextLensIndex]->GetValueWithCheck<std::vector<int32_t>>();
    if (param_.batch_run_status_enable) {
      param_.batch_run_status =
        ms_inputs[kPagedAttentionInputBatchRunStatusIndex]->GetValueWithCheck<std::vector<int32_t>>();
    }
    created_flag_ = true;
    // auto input_format_ = inputs[kPagedAttentionInputInputFormatIndex]->GetValueWithCheck<int64_t>();

    // we only use ND in 910B.
    return internal::CreateCustomPagedAttentionOp(inputs, outputs, param_, internal::kInternalCustomPagedAttention);
  }

  bool UpdateParam(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override {
    if (created_flag_) {
      // the q_seq_len and batch_valid_length are inited in CreateKernel, so there is no need to load them again
      created_flag_ = false;
      return true;
    }

    bool need_recreate = false;
    if (param_.calc_type == internal::CustomASDPagedAttentionParam::CaclType::kPACalcTypeSpec) {
      auto q_need_recreate = GetSeqLenAndCheckUpdate(inputs[kPagedAttentionInputQSeqLenIndex], &param_.q_seq_len);
      need_recreate |= q_need_recreate;
    }
    auto kv_need_recreate = GetSeqLenAndCheckUpdate(inputs[kPagedAttentionInputContextLensIndex], &param_.kv_seq_len);
    need_recreate |= kv_need_recreate;
    if (need_recreate) {
      auto ret = internal_op_->UpdateParam(&param_);
      if (ret != internal::kInternalOk) {
        MS_LOG(ERROR) << "ASD PagedAttention UpdateParam failed, kernel_name: " << kernel_name_;
        return false;
      }
      return true;
    }
    return true;
  }

  uint64_t GenerateTilingKey(const std::vector<KernelTensor *> &inputs) override {
    // User defined CacheKey, the inputs should include all the factors which
    // will affect tiling result.
    return InternalTilingCache::GenerateKey(kernel_name_, inputs, param_.q_seq_len, param_.kv_seq_len,
                                            param_.mla_v_dim);
  }

  void InitKernelInputsOutputsIndex() override {
    kernel_inputs_index_ = {
      kPagedAttentionInputQueryIndex,       kPagedAttentionInputKeyCacheIndex, kPagedAttentionInputValueCacheIndex,
      kPagedAttentionInputBlockTablesIndex, kPagedAttentionInputAttnMaskIndex, kPagedAttentionInputKDescalekIndex,
      kPagedAttentionInputKOffsetIndex,     kPagedAttentionInputVDescaleIndex, kPagedAttentionInputVOffsetIndex,
      kPagedAttentionInputRazorOffsetIndex, kPagedAttentionInputPScaleIndex,   kPagedAttentionInputLogNIndex,
    };
    kernel_outputs_index_ = {kPagedAttentionOutputIndex};
  }

 private:
  bool created_flag_{false};
  internal::CustomASDPagedAttentionParam param_;
};
}  // namespace ms_custom_ops

REG_GRAPH_MODE_OP(paged_attention, ms_custom_ops::PagedAttentionFuncImpl, ms_custom_ops::PagedAttention);
