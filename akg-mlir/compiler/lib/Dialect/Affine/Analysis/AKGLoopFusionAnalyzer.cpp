/**
 * Copyright 2035 Huawei Technologies Co., Ltd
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

#include "akg/Dialect/Affine/Analysis/AKGLoopFusionAnalyzer.h"
#include "akg/Dialect/Affine/Analysis/AKGLoopFusionBuilder.h"
#include "akg/Utils/AKGGlobalVars.hpp"

#include <algorithm>
#include <limits>
#include <queue>
#include <set>
#include <unordered_map>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"

using namespace mlir;
using namespace llvm;
using namespace akg;
using namespace akgglobal;

namespace mlir {
namespace akg {
// Topological sort function for fusion plans
// Returns a sorted list of fusion plans based on their dependencies
// Example: Given fusion plans with dependencies: A->B, B->D, A->C, C->D
// Input: dependencies=[(A,B), (B,D), (A,C), (C,D)], numNodes=4
// Process: Start with nodes having no incoming edges (A), then B,C, finally D
// Output: [(A,B), (A,C), (B,D), (C,D)] in topological order
static std::vector<FusionPlan> topologicalSort(const std::vector<FusionPlan> &dependencies, unsigned numNodes) {
  // Remove duplicate edges based on fusedBand.from and fusedBand.to
  std::set<std::pair<unsigned, unsigned>> seenEdges;
  std::vector<FusionPlan> uniqueDependencies;
  for (const auto &plan : dependencies) {
    if (plan.fusedBand.from == plan.fusedBand.to) {
      continue;  // Skip self-loops
    }
    auto edgeKey = std::make_pair(plan.fusedBand.from, plan.fusedBand.to);
    if (seenEdges.find(edgeKey) == seenEdges.end()) {
      seenEdges.insert(edgeKey);
      uniqueDependencies.push_back(plan);
    }
  }

  std::vector<unsigned> inDegree(numNodes + 1, 0);
  
  // Calculate in-degree for each node by counting incoming edges
  for (const auto &edge : uniqueDependencies) {
    unsigned to = edge.fusedBand.to;
    inDegree[to]++;
  }

  // Nodes with zero in-degree are generally output nodes
  std::queue<unsigned> zeroInDegreeNodes;
  std::vector<FusionPlan> sortedEdges;
  
  // Find all nodes with zero in-degree and add them to the queue
  for (unsigned i = 0; i < numNodes; i++) {
    if (inDegree[i] == 0) {
      zeroInDegreeNodes.push(i);
    }
  }

  // Process nodes in topological order
  while (!zeroInDegreeNodes.empty()) {
    // Get the next node with zero in-degree
    unsigned node = zeroInDegreeNodes.front();
    zeroInDegreeNodes.pop();

    // Process all outgoing edges from this node
    for (const auto &edge : uniqueDependencies) {
      if (edge.fusedBand.from == node) {
        sortedEdges.push_back(edge);
        unsigned to = edge.fusedBand.to;
        inDegree[to]--;

        if (inDegree[to] == 0) {
          zeroInDegreeNodes.push(to);
        }
      }
    }
  }
  return sortedEdges;
}

// Comparison function for sorting groups in topological order.
// For global output groups, prioritizes by group template type, otherwise sorts by group ID.
bool GroupCmp(const GroupPtr &g1, const GroupPtr &g2) {
  if (g1->isGlobalOut && g2->isGlobalOut) {
    if (g1->groupTemplate != g2->groupTemplate) {
      return static_cast<int>(g1->groupTemplate) > static_cast<int>(g2->groupTemplate);
    }
  }
  return g1->groupId > g2->groupId;
}

std::vector<LoopTransform> FusionAnalyzer::inferLoopTransforms(const GroupPtr targetGroup, const GroupPtr sourceGroup) {
  std::vector<LoopTransform> res;
  if (targetGroup->groupTemplate == OperatorTemplate::Broadcast) {
    if (sourceGroup->groupTemplate == OperatorTemplate::Elementwise) {
      res.emplace_back(LoopTransform::Replicate);
    }
  } else if (targetGroup->groupTemplate == OperatorTemplate::Transpose) {
    if (sourceGroup->groupTemplate == OperatorTemplate::Reshape) {
      res.emplace_back(LoopTransform::StripMine);
    }
  }
  return res;
}

bool FusionAnalyzer::checkDependencyBetweenGroups(const GroupPtr newGroup, const GroupPtr oldGroup) const {
  for (auto newId : newGroup->nodesId) {
    for (auto oldId : oldGroup->nodesId) {
      bool hasDependency = depGraph.hasDependencePath(newId, oldId);
      if (hasDependency && newId != oldId) {
        llvm::outs() << newId << " and " << oldId << " hasDependency\n";
        return true;
      }
    }
  }
  return false;
}

// Helper function to find all reachable groups from a starting group through fusion plans
// Returns a map from reachable group ID to the shortest path length
static std::unordered_map<unsigned, unsigned> findReachableGroups(
    unsigned startGroupId, const std::vector<FusionPlan> &plans) {
  std::unordered_map<unsigned, unsigned> reachable; // groupId -> path length
  std::queue<std::pair<unsigned, unsigned>> queue; // (groupId, pathLength)
  reachable[startGroupId] = 0;
  queue.push({startGroupId, 0});

  while (!queue.empty()) {
    auto [currentGroup, pathLen] = queue.front();
    queue.pop();

    for (const auto &plan : plans) {
      if (plan.fusedGroup.from == currentGroup) {
        unsigned nextGroup = plan.fusedGroup.to;
        // If we haven't visited this group or found a shorter path
        if (reachable.find(nextGroup) == reachable.end() || reachable[nextGroup] > pathLen + 1) {
          reachable[nextGroup] = pathLen + 1;
          queue.push({nextGroup, pathLen + 1});
        }
      }
    }
  }
  return reachable;
}

std::pair<GroupPtr, GroupPtr> FusionAnalyzer::determineFusionOrder(
    const GroupPtr oldGroup, const GroupPtr newGroup) {
  std::string oldTemplateString = oldGroup->getGroupTemplateString();
  std::string newTemplateString = newGroup->getGroupTemplateString();
  llvm::outs() << "oldGroup " << oldGroup->groupId << " groupTemplate " << oldTemplateString
               << ", new group " << newGroup->groupId << " groupTemplate " << newTemplateString << "\n";
  
  if (oldGroup->groupTemplate == OperatorTemplate::Reduce) {
    return std::make_pair(newGroup, oldGroup);
  }
  if (newGroup->groupTemplate == OperatorTemplate::Reduce) {
    return std::make_pair(oldGroup, newGroup);
  }

  bool oldHasChild = false;
  bool newHasChild = false;
  for (auto prevPlan : fusionPlans) {
    if (prevPlan.fusedGroup.from == oldGroup->groupId) {
      oldHasChild = true;
    }
    if (prevPlan.fusedGroup.from == newGroup->groupId) {
      newHasChild = true;
    }
  }

  if (oldHasChild && !newHasChild) {
    // Example: old: A->B, B->C, new: A->D, output: D->B
    llvm::outs() << "Only old group has child\n";
    return std::make_pair(newGroup, oldGroup);
  } else if(!oldHasChild && newHasChild) {
    // Example: old: A->B, new: A->C, C->D, output: B->C
    llvm::outs() << "Only new group has child\n";
    return std::make_pair(oldGroup, newGroup);
  }

  // Default: Avoid fusing child nodes into parent nodes
  return std::make_pair(newGroup, oldGroup);
}

bool FusionAnalyzer::handleIntersectionPoints(const GroupPtr oldGroup, const GroupPtr newGroup) {
  // Find all reachable groups from oldGroup and newGroup
  auto oldReachable = findReachableGroups(oldGroup->groupId, fusionPlans);
  auto newReachable = findReachableGroups(newGroup->groupId, fusionPlans);

  // Find intersection points (common reachable groups)
  std::vector<unsigned> intersectionPoints;
  for (const auto &[groupId, pathLen] : oldReachable) {
    if (groupId != oldGroup->groupId && newReachable.find(groupId) != newReachable.end()) {
      intersectionPoints.push_back(groupId);
    }
  }

  // If no intersection points, return false
  if (intersectionPoints.empty()) {
    return false;
  }

  // Lambda function to redirect shorter path to longer path's starting group
  auto redirectFusionPlanToTarget = [&](unsigned intersectionId,
                                        const std::unordered_map<unsigned, unsigned> &reachable,
                                        unsigned pathLen,
                                        GroupPtr targetGroup) -> bool {
    for (auto it = fusionPlans.begin(); it != fusionPlans.end(); ++it) {
      if (it->fusedGroup.to == intersectionId) {
        auto fromIt = reachable.find(it->fusedGroup.from);
        if (fromIt != reachable.end() && fromIt->second == pathLen - 1) {
          llvm::outs() << "Modifying plan from group " << it->fusedGroup.from 
                        << " -> " << it->fusedGroup.to 
                        << " to " << it->fusedGroup.from << " -> " << targetGroup->groupId << "\n";
          it->fusedGroup.to = targetGroup->groupId;
          auto group = depGraph.getGroup(it->fusedGroup.from);
          auto targetGroupNodeId = depGraph.getNodeId(targetGroup->getLeadingFor());
          if (group != nullptr) {
            it->fusedBand.to = targetGroupNodeId;
          }
          return true;
        }
      }
    }
    return false;
  };

  // Find the shortest path length to intersection points
  unsigned minOldPathLen = std::numeric_limits<unsigned>::max();
  unsigned minNewPathLen = std::numeric_limits<unsigned>::max();
  
  for (unsigned intersectionId : intersectionPoints) {
    unsigned oldPathLen = oldReachable[intersectionId];
    unsigned newPathLen = newReachable[intersectionId];
    
    llvm::outs() << "Found intersection point: group " << intersectionId 
                  << ", oldGroup path length: " << oldPathLen 
                  << ", newGroup path length: " << newPathLen << "\n";

    // Redirect shorter path to longer path's starting group
    if (oldPathLen < newPathLen) {
      redirectFusionPlanToTarget(intersectionId, oldReachable, oldPathLen, newGroup);
    } else if (newPathLen < oldPathLen) {
      redirectFusionPlanToTarget(intersectionId, newReachable, newPathLen, oldGroup);
    }
    
    // Track minimum path lengths
    if (oldPathLen < minOldPathLen) {
      minOldPathLen = oldPathLen;
    }
    if (newPathLen < minNewPathLen) {
      minNewPathLen = newPathLen;
    }
  }
  
  // Update oldGroup's to field to point to the group with shorter path
  if (minOldPathLen != std::numeric_limits<unsigned>::max() && 
      minNewPathLen != std::numeric_limits<unsigned>::max()) {
    GroupPtr targetGroup = (minNewPathLen < minOldPathLen) ? newGroup : oldGroup;
    
    // Find and update all fusion plans that point to oldGroup
    for (auto it = fusionPlans.begin(); it != fusionPlans.end(); ++it) {
      if (it->fusedGroup.to == oldGroup->groupId) {
        llvm::outs() << "Updating oldGroup's to: from group " << it->fusedGroup.from 
                      << " -> " << it->fusedGroup.to 
                      << " to " << it->fusedGroup.from << " -> " << targetGroup->groupId << "\n";
        it->fusedGroup.to = targetGroup->groupId;
        auto group = depGraph.getGroup(it->fusedGroup.from);
        auto targetGroupNodeId = depGraph.getNodeId(targetGroup->getLeadingFor());
        if (group != nullptr) {
          it->fusedBand.to = targetGroupNodeId;
        }
      }
    }
  }
  return true;
}

void FusionAnalyzer::checkAndFixMultiOut(FusionPlan &fusePlan) {
  // Use iterator-based loop to safely handle deletion
  for (auto it = fusionPlans.begin(); it != fusionPlans.end(); ++it) {
    auto &oldPlan = *it;
    // Check if a for loop is fused into different for loops
    bool multiOut = oldPlan.fusedGroup.from == fusePlan.fusedGroup.from;

    if (multiOut) {
      llvm::outs() << "Original Plan node " << fusePlan.fusedBand.from << " to " << fusePlan.fusedBand.to << "\n";
      llvm::outs() << "Old Plan node " << oldPlan.fusedBand.from << " to " << oldPlan.fusedBand.to << "\n";

      // Handle duplicate plan case
      if (oldPlan.fusedGroup.to == fusePlan.fusedGroup.to) {
        llvm::outs() << "Duplicate：removing oldPlan node " << oldPlan.fusedBand.from << " -> " << oldPlan.fusedBand.to << "\n";
        it = fusionPlans.erase(it);
        break;
      }

      llvm::outs() << "Convert multiout pc plan to sib plan\n";
      // Get group references
      auto oldGroup = depGraph.getGroup(oldPlan.fusedGroup.to);
      auto newGroup = depGraph.getGroup(fusePlan.fusedGroup.to);

      if (handleIntersectionPoints(oldGroup, newGroup)) {
        break;
      }

      // Handle non-dependency case
      auto [srcGroup, dstGroup] = determineFusionOrder(oldGroup, newGroup);
      fusePlan.fusedGroup.from = srcGroup->groupId;
      fusePlan.fusedGroup.to = dstGroup->groupId;
      fusePlan.fusedBand.from = depGraph.getNodeId(srcGroup->getLeadingFor());
      fusePlan.fusedBand.to = depGraph.getNodeId(dstGroup->getLeadingFor());

      oldPlan.fusedGroup.to = srcGroup->groupId;
      oldPlan.fusedBand.to = depGraph.getNodeId(srcGroup->getLeadingFor());
    
      // link all source group to dst group
      for (size_t i = 0; i < fusionPlans.size(); ++i) {
        if (fusionPlans[i].fusedGroup.to == srcGroup->groupId) {
          llvm::outs() << "Update fusePlan!!!\n";
          llvm::outs() << "Old plan node " << fusionPlans[i].fusedBand.from << " -> " << fusionPlans[i].fusedBand.to << "\n";
          fusionPlans[i].fusedGroup.to = dstGroup->groupId;
          fusionPlans[i].fusedBand.to = fusePlan.fusedBand.to;
          llvm::outs() << "Updated plan node " << fusionPlans[i].fusedBand.from << " -> " << fusionPlans[i].fusedBand.to << "\n";
        }
      }
    
      llvm::outs() << "New Plan node " << fusePlan.fusedBand.from << " to " << fusePlan.fusedBand.to << "\n";
      fusePlan.fusionType = "V";
      break;
    }
  }
}

// Applies loop transforms and fuses source group into target group.
// Records the fusion plan and updates group relationships.
void FusionAnalyzer::applyAndFuse(std::vector<LoopTransform> loopTransforms, const GroupPtr targetGroup,
                                  const GroupPtr sourceGroup) {
  for (auto lt : loopTransforms) {
    sourceGroup->nodeTransformRecords[sourceGroup->groupId].emplace_back(lt);
  }

  sourceGroup->fusedGroupId.emplace_back(targetGroup->groupId);

  for (auto fuseTargetId : targetGroup->nodesId) {
    finished.insert(fuseTargetId);
  }
  if (false /*succ*/) {
    for (auto fuseTargetId : sourceGroup->nodesId) {
      finished.insert(fuseTargetId);
    }
  }
  llvm::outs() << "Pre-fusion group " << sourceGroup->groupId << " to " << targetGroup->groupId << "\n";

  // Get the for node IDs of sourceGroup and targetGroup
  auto srcNodeId = depGraph.getNodeId(sourceGroup->getLeadingFor());
  auto dstNodeId = depGraph.getNodeId(targetGroup->getLeadingFor());
  FusionPlan fusePlan;
  fusePlan.fusedGroup = FuseEdge(sourceGroup->groupId, targetGroup->groupId);
  fusePlan.fusedBand = FuseEdge(srcNodeId, dstNodeId);

  checkAndFixMultiOut(fusePlan);

  llvm::outs() << "Add Plan node " << fusePlan.fusedBand.from << " to " << fusePlan.fusedBand.to << "\n";
  fusionPlans.emplace_back(fusePlan);
}

// Gets directly connected predecessor nodes for a given node.
// Filters out nodes that have indirect connections through other nodes.
// Example: Given dependency graph A->B->C, A->D->C, B->D
// Querying node C's direct predecessors:
// - All predecessors: [A, B, D] (sorted descending: [D, B, A])
// - Check B: B->D exists, so B is indirect predecessor, skip
// - Check A: A->B exists, so A is indirect predecessor, skip  
// - Result: only D is direct predecessor
void FusionAnalyzer::getDirectlyPredecessors(unsigned id, std::vector<unsigned> &predecessorIds) {
  std::vector<unsigned> allPredecessorIds;

  depGraph.getPredecessorNodes(id, allPredecessorIds);
  // Sort in descending order to prioritize direct predecessors.
  std::sort(allPredecessorIds.begin(), allPredecessorIds.end(), std::greater<int>());

  std::unordered_set<size_t> skipIdx;
  // i=0: direct predecessor
  for (size_t i = 1; i < allPredecessorIds.size(); ++i) {
    if (skipIdx.count(i)) {
      continue;
    }
    auto pid = allPredecessorIds[i];
    // Predecessor nodes are sorted in descending order, so j < i means checking earlier nodes
    for (size_t j = 0; j < i; ++j) {
      if (skipIdx.count(j)) {
        continue;
      }
      // Check if there exists an edge from pid to allPredecessorIds[j]
      // If edge exists, pid is not a direct predecessor but an indirect one, add to skipIdx
      if (depGraph.hasEdge(pid, allPredecessorIds[j], mlir::Value())) {
        llvm::outs() << "Skip " << id << " cause it has edge to " << allPredecessorIds[j] << "\n";
        skipIdx.insert(i);
        break;
      }
    }
  }
  for (size_t i = 0; i < allPredecessorIds.size(); ++i) {
    if (skipIdx.count(i)) {
      continue;
    }
    predecessorIds.emplace_back(allPredecessorIds[i]);
  }
}

// Checks if the fusion plan is complete.
// Returns true if all nodes have been processed.
bool FusionAnalyzer::finishPlan() { return finished.size() == depGraph.nodes.size(); }

void FusionAnalyzer::plan() {
  initGroups();

  topoSort();

  while (!finishPlan()) {
    auto targetGroup = getFusionTargetGroup();
    if (targetGroup == nullptr) {
      llvm::outs() << "No target group, finish\n";
      break;
    }

    std::vector<unsigned> sourceGroupIds;
    for (auto fuseTargetId : targetGroup->nodesId) {
      std::vector<unsigned> predecessorIds;
      getDirectlyPredecessors(fuseTargetId, predecessorIds);

      for (size_t i = 0; i < predecessorIds.size(); ++i) {
        auto id = predecessorIds[i];
        auto tmp = depGraph.getGroupByNode(id);
        if (tmp != nullptr && tmp->groupId != targetGroup->groupId) {
          if (!std::count(sourceGroupIds.begin(), sourceGroupIds.end(), tmp->groupId)) {
            llvm::outs() << "Fuse source group " << tmp->groupId << " (depends on node " << id << ") into target group "
                         << targetGroup->groupId << " (target node " << fuseTargetId << ")\n";
            sourceGroupIds.emplace_back(tmp->groupId);
          }
        }
      }
    }
    if (sourceGroupIds.empty()) {
      for (auto fuseTargetId : targetGroup->nodesId) {
        finished.insert(fuseTargetId);
      }
      continue;
    }
    for (auto id : sourceGroupIds) {
      auto sourceGroup = groups[id];
      auto loopTransforms = inferLoopTransforms(targetGroup, sourceGroup);
      applyAndFuse(loopTransforms, targetGroup, sourceGroup);
    }
  }
  auto sortedPlan = topologicalSort(fusionPlans, depGraph.nodes.size());
  for (auto p : sortedPlan) {
    llvm::outs() << "Sort plan: node " << p.fusedBand.from << " to " << p.fusedBand.to << "\n";
  }
  fusionPlans = sortedPlan;
}

void FusionAnalyzer::reorderPlans(unsigned numNodes, unsigned srcId, unsigned dstId) {
  // Update plans that reference the destination node
  for (auto &plan : fusionPlans) {
    if (plan.fusedBand.from == dstId) {
      llvm::outs() << "  Updating plan: " << plan.fusedBand.from << "->" << plan.fusedBand.to 
                   << " to " << srcId << "->" << plan.fusedBand.to << "\n";
      plan.fusedBand.from = srcId;
    }
    if (plan.fusedBand.to == dstId) {
      llvm::outs() << "  Updating plan: " << plan.fusedBand.from << "->" << plan.fusedBand.to 
                   << " to " << plan.fusedBand.from << "->" << srcId << "\n";
      plan.fusedBand.to = srcId;
    }
  }
  
  // Remove the completed fusion plan (srcId->dstId)
  fusionPlans.erase(
    std::remove_if(fusionPlans.begin(), fusionPlans.end(),
      [srcId, dstId](const FusionPlan &plan) {
        return plan.fusedBand.from == srcId && plan.fusedBand.to == dstId;
      }),
    fusionPlans.end());


  // Re-sort the remaining plans
  if (!fusionPlans.empty()) {
    auto sortedPlan = topologicalSort(fusionPlans, numNodes);
    llvm::outs() << "Reordered fusion plans after fusion:\n";
    for (auto p : sortedPlan) {
      llvm::outs() << "Sort plan: node " << p.fusedBand.from << " to " << p.fusedBand.to << "\n";
    }
    fusionPlans = sortedPlan;
  }
}


void FusionAnalyzer::initGroups() { groups = depGraph.groups; }

// Performs topological sorting of groups for fusion analysis.
// Groups are sorted according to their priority and dependencies using GroupCmp,
// then all node IDs from sorted groups are collected into topoSortNodeIds.
void FusionAnalyzer::topoSort() {
  topoSortNodeIds.clear();
  std::vector<GroupPtr> allGroups;
  for (auto it : groups) {
    allGroups.push_back(it.second);
  }
  std::sort(allGroups.begin(), allGroups.end(), GroupCmp);
  llvm::outs() << "topoSort: \n";
  for (auto g : allGroups) {
    std::string groupTemplateString = g->getGroupTemplateString();
    llvm::outs() << "group " << g->groupId << " groupTemplate " << groupTemplateString << "\n";
    for (auto node : g->nodesId) {
      topoSortNodeIds.push_back(node);
    }
  }
  llvm::outs() << "topoSortNodeIds: ";
  for (auto it : topoSortNodeIds) {
    llvm::outs() << it << ", ";
  }
  llvm::outs() << "\n";
  return;
}

// Gets the next target group for fusion.
// Returns the group that should be the target of the next fusion operation.
GroupPtr FusionAnalyzer::getFusionTargetGroup() {
  for (auto nodeId : topoSortNodeIds) {
    if (!finished.count(nodeId)) {
      auto g = depGraph.getGroupByNode(nodeId);
      if (g != nullptr) {
        return g;
      }
      finished.insert(nodeId);
    }
  }
  return nullptr;
}

}  // namespace akg
}  // namespace mlir
