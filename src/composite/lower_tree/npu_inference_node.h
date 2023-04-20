/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef AKG_SRC_COMPOSITE_LOWER_TREE_NPU_INFERENCE_NODE_H_
#define AKG_SRC_COMPOSITE_LOWER_TREE_NPU_INFERENCE_NODE_H_
#include "composite/lower_tree/base_node.h"

namespace akg {
namespace lower {
constexpr auto kArgs = "args";
constexpr auto kAkgTbe = "AkgTbe";

class NpuInferenceNode : public BaseLowerNode {
 public:
  explicit NpuInferenceNode(const std::string &target) : BaseLowerNode(target) { name_ = __FUNCTION__; }
  ~NpuInferenceNode() override {}

  void Lower(StageType stage) override;
  NodeRef GetArgs();

  Map<std::string, NodeRef> backward_infos_;
};
}  // namespace lower
}  // namespace akg
#endif  // AKG_SRC_COMPOSITE_LOWER_TREE_NPU_INFERENCE_NODE_H_