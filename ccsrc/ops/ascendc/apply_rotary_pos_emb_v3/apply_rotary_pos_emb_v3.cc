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

// =============================================================================
// GRAPH MODE IMPLEMENTATION
// =============================================================================

#include "ascendc_kernel_mod.h"
#include "ms_extension/api.h"
#include <map>
#include <string>
#include <vector>

namespace ms_custom_ops {
enum ApplyRotaryPosEmbV3InputIndex : size_t {
  kApplyRotaryPosEmbV3QueryIndex = 0,
  kApplyRotaryPosEmbV3KeyIndex,
  kApplyRotaryPosEmbV3CosIndex,
  kApplyRotaryPosEmbV3SinIndex,
  kApplyRotaryPosEmbV3LayoutIndex,
  kApplyRotaryPosEmbV3RotaryModeIndex,
  kApplyRotaryPosEmbV3InputsNum,
};

enum ApplyRotaryPosEmbV3LayoutMode : size_t {
  LAYOUT_INVALID = 0,
  LAYOUT_BSND_BSH = 1,
  LAYOUT_BNSD = 2,
  LAYOUT_SBND = 3,
};

static std::set<std::string> apply_rotary_pos_emb_v3_rotary_mode_set = {
  "half",
  "quarter",
  "interleave",
};

static std::set<std::string> apply_rotary_pos_emb_v3_layout_mode_set = {
  "BSND",
  "BSH",
  "BNSD",
  "SBND",
};

static size_t GetRopeLayout(std::string layout_str) {
  if (layout_str == "BSH" || layout_str == "BSND") {
    return static_cast<size_t>(ApplyRotaryPosEmbV3LayoutMode::LAYOUT_BSND_BSH);
  } else if (layout_str == "BNSD") {
    return static_cast<size_t>(ApplyRotaryPosEmbV3LayoutMode::LAYOUT_BNSD);
  } else if (layout_str == "SBND") {
    return static_cast<size_t>(ApplyRotaryPosEmbV3LayoutMode::LAYOUT_SBND);
  }
  return static_cast<size_t>(ApplyRotaryPosEmbV3LayoutMode::LAYOUT_INVALID);
}
class OPS_API ApplyRotaryPosEmbV3OpFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    if (input_infos[kApplyRotaryPosEmbV3QueryIndex]->IsDynamicRank() ||
        input_infos[kApplyRotaryPosEmbV3KeyIndex]->IsDynamicRank() ||
        input_infos[kApplyRotaryPosEmbV3CosIndex]->IsDynamicRank() ||
        input_infos[kApplyRotaryPosEmbV3SinIndex]->IsDynamicRank()) {
      return {input_infos[kApplyRotaryPosEmbV3QueryIndex]->GetShape(),
              input_infos[kApplyRotaryPosEmbV3KeyIndex]->GetShape()};
    }
    auto query_shape = input_infos[0]->GetShape();
    auto key_shape = input_infos[1]->GetShape();
    return {query_shape, key_shape};
  }
  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    return {input_infos[0]->GetType(), input_infos[0]->GetType()};
  }

  bool GeneralInferRegistered() const override { return true; }
};

class ApplyRotaryPosEmbV3Ascend : public AscendCKernelMod {
 public:
  ApplyRotaryPosEmbV3Ascend() : AscendCKernelMod(std::move("aclnnApplyRotaryPosEmbV3")) {}
  ~ApplyRotaryPosEmbV3Ascend() = default;

  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override {
    MS_EXCEPTION_IF_NULL(stream_ptr);
    RunOp(stream_ptr, workspace, inputs[kApplyRotaryPosEmbV3QueryIndex], inputs[kApplyRotaryPosEmbV3KeyIndex],
          inputs[kApplyRotaryPosEmbV3CosIndex], inputs[kApplyRotaryPosEmbV3SinIndex], outputs[0], outputs[1], layout_, rotary_mode_);
    return true;
  }
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                        const std::vector<KernelTensor *> &outputs) override {
    auto layout_str = inputs[kApplyRotaryPosEmbV3LayoutIndex]->GetValueWithCheck<std::string>();
    layout_ = GetRopeLayout(layout_str);
    rotary_mode_ = inputs[kApplyRotaryPosEmbV3RotaryModeIndex]->GetValueWithCheck<std::string>();
    GetWorkspaceForResize(inputs[kApplyRotaryPosEmbV3QueryIndex], inputs[kApplyRotaryPosEmbV3KeyIndex],
                          inputs[kApplyRotaryPosEmbV3CosIndex], inputs[kApplyRotaryPosEmbV3SinIndex], layout_,
                          rotary_mode_);
    return;
  }
 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE();
  size_t layout_ = ApplyRotaryPosEmbV3LayoutMode::LAYOUT_INVALID;
  std::string rotary_mode_ = "half";
};
}  // namespace ms_custom_ops

REG_GRAPH_MODE_OP(apply_rotary_pos_emb_v3, ms_custom_ops::ApplyRotaryPosEmbV3OpFuncImpl, ms_custom_ops::ApplyRotaryPosEmbV3Ascend);

// =============================================================================
// PYBOOST MODE IMPLEMENTATION
// =============================================================================

namespace ms_custom_ops {
using namespace mindspore;
using namespace mindspore::device::ascend;
constexpr size_t kApplyRotaryPosEmbV3OutputNum = 2;

std::vector<ms::Tensor> apply_rotary_pos_emb_v3_custom(const ms::Tensor &query, const ms::Tensor &key,
                                                        const ms::Tensor &cos, const ms::Tensor &sin, 
                                                        const std::string layout_str, const std::string rotary_mode) {
  // (void)ApplyRotaryPosEmbV3MakeShape(query.shape(), key.shape(), cos.shape(), sin.shape());
  auto layout_mode = GetRopeLayout(layout_str);
  auto outputs = {ms::Tensor(query.data_type(), query.shape()), ms::Tensor(key.data_type(), key.shape())};
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("aclnnApplyRotaryPosEmbV3");
  runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnApplyRotaryPosEmbV3, query, key, cos, sin, layout_mode, rotary_mode));
  // only set tensor.
  runner->Run({query, key, cos, sin}, outputs);
  return outputs;
}
}  // namespace ms_custom_ops

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
  m.def("apply_rotary_pos_emb_v3",
        PYBOOST_CALLER(ms_custom_ops::kApplyRotaryPosEmbV3OutputNum, ms_custom_ops::apply_rotary_pos_emb_v3_custom));
}