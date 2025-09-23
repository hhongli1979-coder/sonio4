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

#ifndef MS_CUSTOM_OPS_INTERNAL_OP_PYBOOST_RUNNER_H_
#define MS_CUSTOM_OPS_INTERNAL_OP_PYBOOST_RUNNER_H_

#include <functional>
#include <optional>
#include <set>
#include <unordered_map>

#include "internal_pyboost_utils.h"
#include "internal_spinlock.h"
#include "internal_tiling_cache.h"
#include "../adapter_loader.h"
#include "module.h"
#include "mindspore/ccsrc/ms_extension/api.h"
#include "lib/plugin/ascend/ms_kernels_internal/internal_kernel/include/internal.h"
#include "ccsrc/base/ms_kernels_internal/internal_helper.h"
#include "dynamic_op_helper.h"

namespace ms_custom_ops {
using namespace mindspore;
using TensorList = std::vector<ms::Tensor>;

class InternalPyboostRunner : public ms::pynative::PyboostRunner {
 public:
  using ms::pynative::PyboostRunner::PyboostRunner;
  virtual ~InternalPyboostRunner() = default;

  // Generic setup method for configuring the runner with parameters and
  // calculating hash keys
  template <typename... Args>
  void Setup(const std::string &op_name, const Args &...args) {
    // Load internal kernels library early to initialize device environment
    auto &loader = AdapterLoader::GetInstance();
    if (!loader.IsLoaded()) {
      MS_LOG(INFO) << "Loading internal kernels library during InternalPyboostRunner::Setup";
      if (!loader.Initialize()) {
        MS_LOG(ERROR) << "Failed to load internal kernels library in Setup";
        return;
      }
    }

    // Calculate hash keys
    this->op_key_ = CalcInternalOpApiHash(op_name, args...);
    this->tiling_key_ = CalcInternalOpTilingHash(op_name, args...);
  }

  void GetOrCreateKernel(const TensorList &inputs, const TensorList &outputs);

 protected:
  size_t CalcWorkspace() override;

  virtual uint64_t GetOrGenerateOpKey(const uint64_t &op_key) const { return op_key; }

  virtual uint64_t GetOrGenerateOpTilingKey(const uint64_t &tiling_key) const { return tiling_key; }

  virtual bool UpdateParam() { return true; }

 protected:
  void TransDataType(const TensorList &ms_inputs, const TensorList &ms_outputs);

  TilingCacheItemPtr GetOrGenerateTiling();
  virtual DynamicInternalOpPtr CreateKernel(const mindspore::internal::InputsImmutableInfoList &inputs,
                                            const mindspore::internal::OutputsImmutableInfoList &outputs) = 0;
  void TransInternalShapes(mindspore::internal::ShapeInfoList *shapelist, const TensorList &tensorlist,
                           bool is_input = false);

  static void UpdateAddr(std::vector<mindspore::internal::RawDeviceAddr> *addrlist, const TensorList &tensorlist) {
    addrlist->resize(tensorlist.size());
    for (size_t i = 0; i < tensorlist.size(); i++) {
      if (!tensorlist[i].is_defined()) {
        addrlist->at(i) = nullptr;
      } else {
        addrlist->at(i) = tensorlist[i].GetDataPtr();
      }
    }
  }

  void GetWorkspace(const DynamicInternalOpPtr &internal_op, mindspore::internal::WsAddrList *internal_wss_addr);

  void LaunchKernel() override;

  uint64_t op_key_{0};
  uint64_t tiling_key_{0};
  DynamicInternalOpPtr internal_op_{nullptr};
  inline static std::unordered_map<uint64_t, DynamicInternalOpPtr> hash_map_;
  mindspore::internal::DtypeInfoList internal_inputs_dtype_;
  mindspore::internal::DtypeInfoList internal_outputs_dtype_;
  mindspore::internal::ShapeInfoList internal_inputs_shape_;
  mindspore::internal::ShapeInfoList internal_outputs_shape_;
  mindspore::internal::InputsImmutableInfoList inputs_ii_;
  mindspore::internal::OutputsImmutableInfoList outputs_ii_;
  TilingCacheItemPtr tiling_cache_item_{nullptr};

 private:
  void UpdateArgImmutableInfo(mindspore::internal::ArgImmutableInfo *arginfo, const ms::Tensor &tensor,
                              mindspore::internal::DataType dtype);
  void UpdateArgImmutableInfo(std::vector<mindspore::internal::ArgImmutableInfo> *arginfos,
                              const TensorList &tensorlist, bool is_input = false);

  SimpleSpinLock lock_;
};
}  // namespace ms_custom_ops
#endif  // MS_CUSTOM_OPS_INTERNAL_OP_PYBOOST_RUNNER_H_
