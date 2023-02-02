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

#include "composite/lower_tree/npu_inference_node.h"
#include <string>

#include "composite/lower_tree/json_leaf.h"
#include "codegen/lower.h"
#include "codegen/stage_lower.h"
#include "composite/utils/util.h"

namespace akg {
namespace lower {
#ifdef USE_AKG_COMPILE_STUB
void NpuInferenceNode::Lower(StageType stage) {
  LOG(INFO) << "akg tbe node stub";
}

NodeRef NpuInferenceNode::GetArgs() {
  return NodeRef();
}
#endif


BaseLowerNodePtr CreateNpuInferenceLowerNode(const std::string &target, bool, const Map<std::string, NodeRef> &) {
  return std::make_shared<NpuInferenceNode>(target);
}

REG_NODE_CREATOR(kLlvm, kAkgTbe, CreateNpuInferenceLowerNode);
REG_NODE_CREATOR(kCuda, kAkgTbe, CreateNpuInferenceLowerNode);
REG_NODE_CREATOR(kCce, kAkgTbe, CreateNpuInferenceLowerNode);
}  // namespace lower
}  // namespace akg
