/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include <regex>

#include "insert_skip_marker.h"
#include "poly/scop.h"
#include "poly/schedule_tree_util.h"
#include "poly/scop_builder.h"
#include "poly/schedule_analysis/gpu_dma_analysis.h"
#include "poly/schedule_analysis/operator_info_collector.h"
#include "poly/schedule_analysis/band_node_analysis.h"

namespace akg {
namespace ir {
namespace poly {

isl::schedule_node InsertSkipMarker::InsertSkipMarkerImpl(isl::schedule_node node) {
  auto InsertSkipNode = [this](isl::schedule_node each_node) -> isl::schedule_node {
    if (each_node.isa<isl::schedule_node_sequence>()) {
      for (auto i = 0; i < static_cast<int>(each_node.n_children()); ++i) {
        isl::union_set id_domain = each_node.child(i).as<isl::schedule_node_filter>().get_filter();
        each_node = each_node.child(i).child(0);
        bool found_pad_fusion_group = false;
        bool found_elem_fusion_group = false;
        id_domain.foreach_set([&](const isl::set &s) -> void {
          const Node* stmt_node = scop_info_.analysis_result_.GetStatementMap().at(s.get_tuple_id());
          if (stmt_node->IsInstance<Provide>()) {
            auto op = static_cast<const Provide *>(stmt_node);
            if (op->func->func_name() == "Pad") {
              found_pad_fusion_group = true;
            } else {
              for (auto it : provides_ana_) {
                auto provs = it.second;
                for (auto prov : provs) {
                  if (prov.op == op) {
                    std::regex pattern("(ELEMWISE_|BROADCAST_)+");
                    found_elem_fusion_group = std::regex_match(prov.basic_op_type, pattern);
                  }
                }
              }
            }
          }
        });
        if (scop_info_.user_config_.GetEnablePaddingFusion() && found_pad_fusion_group) {
          each_node = each_node.insert_mark(SKIP_MARKER);
        } else if (found_elem_fusion_group) {
          each_node = each_node.insert_mark(SHARED_EPILOGUE_MARKER);
          scop_info_.user_config_.SetEnableTensorCoreFusion(true);
        }
        each_node = each_node.parent().parent();
      }
    }
    return each_node;
  };
  node = MapDescendantTopDown(node, InsertSkipNode);
  if (scop_info_.user_config_.GetEnableTensorCoreFusion() && scop_info_.user_config_.GetMindTrickWasUsed()) {
    if (scop_info_.user_config_.GetEnableConvTensorCore()) {
      if (scop_info_.user_config_.GetEnablePaddingFusion()) {
        node = node.child(1).child(0);
      }
      node = node.child(0);
      node = node.as<isl::schedule_node_band>().split(1);
      node = node.parent();
    }
    scop_info_.user_config_.SetMindTrickWasUsed(false);
  }
  return node;
}

isl::schedule InsertSkipMarker::Run(isl::schedule sch) {
  OpTypeCollector op_type_collector(scop_info_, stmt_);
  op_type_collector.Collect();
  provides_ana_ = std::move(op_type_collector.provides_ana_);
  isl::schedule_node node = GetOuterBand(sch.get_root());
  if (scop_info_.user_config_.GetTarget() == TARGET_CUDA &&
      (scop_info_.user_config_.GetEnableMatmul() ||
      scop_info_.user_config_.GetEnableConvTensorCore())) {
    node = InsertSkipMarkerImpl(node);
  }
  return node.get_schedule();
}

}  // namespace poly
}  // namespace ir
}  // namespace akg