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
#include <string>
#include <vector>

namespace ms_custom_ops {
class OPS_API FusedDeepMoeCustomOpFuncImpl : public OpFuncImpl {
public:
  ShapeArray InferShape(const PrimitivePtr &primitive,
                        const InferInfoPtrList &input_infos) const override {
    auto out_shape = input_infos[0]->GetShape();
    return {out_shape};
  }
  std::vector<TypeId>
  InferType(const PrimitivePtr &primitive,
            const InferInfoPtrList &input_infos) const override {
    return {input_infos[0]->GetType()};
  }

  bool GeneralInferRegistered() const override { return true; }
};

class FusedDeepMoeCustomAscend : public AscendCKernelMod {
public:
  FusedDeepMoeCustomAscend() : AscendCKernelMod(std::move("aclnnFusedDeepMoe")) {}
  ~FusedDeepMoeCustomAscend() = default;

  bool Launch(const std::vector<KernelTensor *> &inputs,
              const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override {
    MS_EXCEPTION_IF_NULL(stream_ptr);
    RunOp(stream_ptr, workspace, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
          inputs[5], inputs[6], inputs[7], inputs[8], inputs[9], inputs[10], inputs[11],
          inputs[12], inputs[13], inputs[14], inputs[15], outputs[0]);
    return true;
  }

  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                        const std::vector<KernelTensor *> &outputs) override {
    GetWorkspaceForResize(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
                          inputs[6], inputs[7], inputs[8], inputs[9], inputs[10], inputs[11],
                          inputs[12], inputs[13], inputs[14], inputs[15], outputs[0]);
  }

private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE();
};
} // namespace ms_custom_ops

REG_GRAPH_MODE_OP(fused_deep_moe, ms_custom_ops::FusedDeepMoeCustomOpFuncImpl,
                  ms_custom_ops::FusedDeepMoeCustomAscend);

// =============================================================================
// PYBOOST MODE IMPLEMENTATION
// =============================================================================

namespace ms_custom_ops {
using namespace mindspore;
using namespace mindspore::device::ascend;
constexpr size_t kFusedDeepMoeOutputNum = 1;

ms::Tensor custom_fused_deep_moe(const ms::Tensor &x, const ms::Tensor &expert_ids, 
                                 const ms::Tensor &gmm1_permuted_weight, const ms::Tensor &gmm1_permuted_weight_scale,
                                 const ms::Tensor &gmm2_weight, const ms::Tensor &gmm2_weight_scale,
                                 const ms::Tensor &expert_smooth_scales, const ms::Tensor &expert_scales,
                                 const string &group_ep, const int64_t &ep_rank_size,
                                 const int64_t &ep_rank_id, const int64_t &moe_expert_num,
                                 const int64_t &share_expert_num, const int64_t &share_expert_rank_num,
                                 const int64_t &quant_mode, const int64_t &global_bs) {
  MS_LOG(WARNING)<<"-------line90-------";
  auto out = ms::Tensor(x.data_type(), x.shape());
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("FusedDeepMoe");
  runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnFusedDeepMoe, x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale,
                                          gmm2_weight, gmm2_weight_scale, expert_smooth_scales, expert_scales, group_ep, ep_rank_size,
                                          ep_rank_id, moe_expert_num, share_expert_num, share_expert_rank_num, quant_mode, global_bs, out));
  MS_LOG(WARNING)<<"-------line96------";
  runner->Run({x, expert_ids, gmm1_permuted_weight, gmm1_permuted_weight_scale, gmm2_weight, gmm2_weight_scale, expert_smooth_scales, expert_scales}, {out});
  return out;
}
} // namespace ms_custom_ops

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
  m.def("fused_deep_moe",
        PYBOOST_CALLER(ms_custom_ops::kFusedDeepMoeOutputNum, ms_custom_ops::custom_fused_deep_moe));
}

