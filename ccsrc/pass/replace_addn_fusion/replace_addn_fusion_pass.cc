/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "replace_addn_fusion_pass.h"
#include "mindspore/ccsrc/include/backend/optimizer/pass.h"
#include "mindspore/ccsrc/include/backend/optimizer/pattern_to_pattern.h"
#include "mindspore/ccsrc/include/common/utils/anfalgo.h"
#include "mindspore/core/include/utils/log_adapter.h"
#include "mindspore/core/include/ir/primitive.h"
#include "mindspore/core/include/ir/anf.h"
#include "mindspore/core/include/ir/dtype/type_id.h"

namespace mindspore {
namespace opt {

void ReplaceAddNFusionPass::DefineSrcPattern(SrcPattern *src_pattern) {
  MS_LOG(INFO) << "Defining source pattern for ReplaceAddNFusionPass";
  MS_EXCEPTION_IF_NULL(src_pattern);

  // Define source pattern: AddN(MakeTuple(A, B))
  // In MindSpore, AddN usually receives a MakeTuple node as input
  (*src_pattern)
      .AddVar("A")
      .AddVar("B")
      .AddCNode("maketuple", {std::make_shared<Primitive>("MakeTuple"), "A", "B"})
      .AddCNode("addn", {std::make_shared<Primitive>("AddN"), "maketuple"});

  MS_LOG(INFO) << "Source pattern defined: AddN(MakeTuple(A, B))";
}

AnfNodePtr ReplaceAddNFusionPass::BuildAdd(const PatternMap &m, const AnfNodePtr &default_node) {
  auto addn_node = m.Get("addn")->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(addn_node);

  auto add_node = default_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(add_node);

  // Copy AddN node's scope to maintain execution context
  add_node->set_scope(addn_node->scope());

  // Copy AddN node's abstract information (shape and type) to preserve metadata
  add_node->set_abstract(addn_node->abstract());
  
  return add_node;
}

void ReplaceAddNFusionPass::DefineDstPattern(DstPattern *dst_pattern) {
  MS_LOG(INFO) << "Defining destination pattern for ReplaceAddNFusionPass";
  MS_EXCEPTION_IF_NULL(dst_pattern);

  // Define destination pattern: Add(A, B), and specify build function
  (*dst_pattern).AddCNode("add", {std::make_shared<Primitive>("Add"), "A", "B"}, BuildAdd);

  MS_LOG(INFO) << "Destination pattern defined: Add(A, B)";
}

bool ReplaceAddNFusionPass::CheckMatchedDAG(const PatternMap &pattern_map,
                                            const FuncGraphPtr &func_graph,
                                            const AnfNodePtr &node) const {
  // Validate AddN node existence to ensure pattern matching is correct
  auto addn_node = pattern_map.Get("addn");
  if (!addn_node) {
    MS_LOG(ERROR) << "AddN node not found in pattern match";
    return false;
  }

  // Verify node type to prevent incorrect pattern matching and ensure type safety
  if (!IsAddNNode(addn_node)) {
    MS_LOG(ERROR) << "Node is not an AddN node";
    return false;
  }

  // Retrieve MakeTuple node to validate its structure and inputs
  auto maketuple_node = pattern_map.Get("maketuple");
  if (!maketuple_node) {
    MS_LOG(ERROR) << "MakeTuple node not found in pattern match";
    return false;
  }

  auto maketuple_cnode = maketuple_node->cast<CNodePtr>();
  if (!maketuple_cnode) {
    MS_LOG(ERROR) << "MakeTuple node is not a CNode";
    return false;
  }

  // Ensure exactly 2 operands (A and B) plus the primitive for proper fusion
  if (maketuple_cnode->inputs().size() != 3) {
    MS_LOG(ERROR) << "MakeTuple input count is " << maketuple_cnode->inputs().size() << ", expected 3";
    return false;
  }

  // Skip UInt32 operations to avoid potential precision loss during fusion
  if (IsUInt32Output(addn_node)) {
    MS_LOG(INFO) << "Skipping AddN with UInt32 output type";
    return false;
  }

  MS_LOG(INFO) << "AddN node validation passed";
  return true;
}

bool ReplaceAddNFusionPass::IsAddNNode(const AnfNodePtr &node) {
  if (!node)
    return false;

  if (!node->isa<CNode>())
    return false;

  auto cnode = node->cast<CNodePtr>();
  if (!cnode)
    return false;

  // Retrieve primitive to verify operation type for AddN identification
  auto prim = GetCNodePrimitive(cnode);
  if (!prim)
    return false;

  return prim->name() == "AddN";
}

int ReplaceAddNFusionPass::GetAddNInputCount(const AnfNodePtr &node) {
  if (!node)
    return 0;

  auto cnode = node->cast<CNodePtr>();
  if (!cnode)
    return 0;

  // Subtract 1 to exclude the primitive node and count only operand inputs
  return SizeToInt(cnode->inputs().size()) - 1;
}

bool ReplaceAddNFusionPass::IsUInt32Output(const AnfNodePtr &node) {
  if (!node)
    return false;

  // Get output type to determine if UInt32 handling should be skipped
  auto type = common::AnfAlgo::GetOutputInferDataType(node, 0);
  return type == kNumberTypeUInt32;
}

REGISTER_PASS(ReplaceAddNFusionPass)
} // namespace opt
} // namespace mindspore
