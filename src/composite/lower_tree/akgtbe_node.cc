/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "composite/lower_tree/akgtbe_node.h"
#include <string>

#include "composite/lower_tree/json_leaf.h"
#include "codegen/lower.h"
#include "codegen/stage_lower.h"
#include "composite/utils/util.h"

namespace akg {
namespace lower {
void AttachArgsDecorator(Map<std::string, NodeRef> *backward_infos, BaseLowerNode *child) {
  auto func = [backward_infos](BaseLowerNode *node, LowerRunner *next, StageType s) {
    JsonLowerLeaf *leaf = static_cast<JsonLowerLeaf *>(node);
    next->Lower(s);

    auto &attrs = leaf->Attrs();
    if (attrs.find(kFrontendLower) != attrs.end()) {
      LOG(INFO) << "Use AKG Schedule and TBE Codegen";
      backward_infos->Set(kArgs, leaf->info_.args);
    } else {
      LOG(INFO) << "Not found attr";
      backward_infos->Set(kArgs, leaf->info_.args);
    }
  };
  child->VisitLeaf([&func](JsonLowerLeaf *node) { node->Decorate(func); });
}
void AkgTbeNode::Lower(StageType stage) {
  CHECK(children_.size() == 1);
  // children_[0]->Run(this);
  LOG(INFO) << "AttachArgsDecorator";
  AttachArgsDecorator(&backward_infos_, children_[0].get());
  children_[0]->Run(this);

  StageLower stage_lower(children_[0]->Data());

  stage_lower.RunTo(stage);
  node_ref_ = stage_lower.Node();
  data_ = stage_lower.Data();
  current_stage_ = stage;
}

NodeRef AkgTbeNode::GetArgs() {
  std::string args = "args";
  auto res = backward_infos_[args];
  LOG(INFO) << "Return args " << res;
  return res;
}

BaseLowerNodePtr CreateAkgTbeLowerNode(const std::string &target, bool, const Map<std::string, NodeRef> &) {
  return std::make_shared<AkgTbeNode>(target);
}

REG_NODE_CREATOR(kLlvm, kAkgTbe, CreateAkgTbeLowerNode);
REG_NODE_CREATOR(kCuda, kAkgTbe, CreateAkgTbeLowerNode);
REG_NODE_CREATOR(kCce, kAkgTbe, CreateAkgTbeLowerNode);
}  // namespace lower
}  // namespace akg
