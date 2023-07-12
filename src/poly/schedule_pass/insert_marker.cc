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

#include "insert_marker.h"
#include "poly/scop.h"
#include "poly/schedule_tree_util.h"
#include "poly/scop_builder.h"
#include "poly/schedule_analysis/gpu_dma_analysis.h"
#include "poly/schedule_analysis/operator_info_collector.h"
#include "poly/schedule_analysis/band_node_analysis.h"

namespace akg {
namespace ir {
namespace poly {

isl::schedule_node InsertMarker::InsertSequenceImpl(isl::schedule_node orig_node) {
  isl::schedule_node res_node = orig_node;
  isl::schedule_node root_node = orig_node.root();
  int start_depth = orig_node.get_tree_depth();
  isl::schedule_node_filter filter_node = orig_node.child(0).as<isl::schedule_node_filter>();
  isl::union_set_list filters = isl::union_set_list(root_node.child(0).ctx(), filter_node.get_filter().n_set());
  std::vector<isl::set> vset;

  filter_node.get_filter().foreach_set([&vset](isl::set set) { vset.push_back(set); });
  std::sort(vset.begin(), vset.end(), [](const isl::set &a, const isl::set &b) { 
    return a.get_tuple_name() < b.get_tuple_name();
  });

  for (size_t i = 0; i < vset.size(); ++i) {
    filters = filters.add(vset[i]);
  }

  while (res_node.has_children()) {
    res_node = res_node.child(0);
  }
  res_node = res_node.insert_sequence(filters);
  return res_node.ancestor(res_node.get_tree_depth() - start_depth);
}

isl::schedule_node InsertMarker::InsertMarkerImpl(isl::schedule_node node) {
  auto InsertSkipNode = [this](isl::schedule_node each_node) -> isl::schedule_node {
    if (each_node.isa<isl::schedule_node_sequence>()) {
      for (auto i = 0; i < static_cast<int>(each_node.n_children()); ++i) {
        isl::union_set id_domain = each_node.child(i).as<isl::schedule_node_filter>().get_filter();
        each_node = each_node.child(i).child(0);
        bool found_op = false;
        bool found_pad_fusion_group = false;
        bool found_elem_fusion_group = false;
        bool found_transpose_fusion_group = false;
        bool found_split_fusion_group = false;
        int set_cnt = 0;
        id_domain.foreach_set([&](const isl::set &s) -> void {
          set_cnt += 1;
          const Node* stmt_node = scop_info_.analysis_result_.GetStatementMap().at(s.get_tuple_id());
          if (stmt_node->IsInstance<Provide>()) {
            auto op = static_cast<const Provide *>(stmt_node);
            if (op->func->func_name().find("T_pad") == 0) {
              found_pad_fusion_group = true;
            } else if (op->func->func_name().find("T_split") == 0) {
              found_split_fusion_group = true;
            } else {
              for (auto it : provides_ana_) {
                auto provs = it.second;
                found_op = false;
                for (auto prov : provs) {
                  if (prov.op == op) {
                    std::regex elem_pattern("(PARTIAL_ELEM_|ELEMWISE_|BROADCAST_|exp_|tanh_|PAD_)+");
                    std::regex transpose_pattern("TRANSPOSE_");
                    std::regex init_pattern("INIT|PAD_INIT");
                    found_op = true;
                    found_elem_fusion_group = std::regex_match(prov.basic_op_type, elem_pattern);
                    found_transpose_fusion_group = std::regex_match(prov.basic_op_type, transpose_pattern) ||
                                                   op->func->func_name().find("T_transpose") == 0;
                    break;
                  }
                }
                if (found_op) {
                  break;
                }
              }
            }
          } else if (stmt_node->IsInstance<IfThenElse>()) {
            auto body = static_cast<const IfThenElse *>(stmt_node)->then_case;
            auto op = body.as<Provide>();
            if (op != nullptr) {
              if (op->func->func_name().find("unpad") == 0) {
                found_elem_fusion_group = true;
                scop_info_.user_config_.SetEnableUnPadFusion(true);
              }
              for (auto it : provides_ana_) {
                auto provs = it.second;
                for (auto prov : provs) {
                  if (prov.op == op) {
                    std::regex transpose_pattern("UNPAD_TRANSPOSE_");
                    found_transpose_fusion_group = std::regex_match(prov.basic_op_type, transpose_pattern);
                    break;
                  }
                }
              }
            }
          }
        });
        if (found_pad_fusion_group) {
          each_node = each_node.insert_mark(SKIP_MARKER);
        } else if (found_split_fusion_group && each_node.isa<isl::schedule_node_leaf>()) {
          each_node = each_node.insert_mark(SPLIT_MARKER);
          scop_info_.user_config_.SetEnableSplitFusion(true);
        } else if (found_transpose_fusion_group) {
          each_node = each_node.insert_mark(SKIP_MARKER);
          scop_info_.user_config_.SetEnableTransposeFusion(true);
        } else if (found_elem_fusion_group && each_node.isa<isl::schedule_node_leaf>()) {
          each_node = each_node.insert_mark(EPILOGUE_MARKER);
          scop_info_.user_config_.SetEnableTensorCoreFusion(true);
        }
        each_node = each_node.parent().parent();
      }
    }
    return each_node;
  };
  if (scop_info_.user_config_.GetKernelName().find("Fused_MatMul_Add_Split") == 0) {
    node = InsertSequenceImpl(node);
  }
  node = MapDescendantTopDown(node, InsertSkipNode);
  if ((scop_info_.user_config_.GetEnableTensorCoreFusion() || scop_info_.user_config_.GetEnableTransposeFusion()) &&
       scop_info_.user_config_.GetMindTrickWasUsed()) {
    if (scop_info_.user_config_.GetEnableConvTensorCore()) {
      if (scop_info_.user_config_.GetEnablePaddingFusion()) {
        node = node.child(1).child(0);
      }
      node = node.child(0);
      if (auto band_node = node.as<isl::schedule_node_band>()) {
        if (band_node.n_member() == 2) {
          node = band_node.split(1);
          node = node.parent();
        } else {
          scop_info_.user_config_.SetKhKwNum(1);
        }
      }
    }
    scop_info_.user_config_.SetMindTrickWasUsed(false);
  }
  return node;
}

isl::schedule InsertMarker::Run(isl::schedule sch) {
  OpTypeCollector op_type_collector(scop_info_, stmt_);
  op_type_collector.Collect();
  provides_ana_ = std::move(op_type_collector.provides_ana_);
  isl::schedule_node node = GetOuterBand(sch.get_root());
  if (scop_info_.user_config_.GetTarget() == TARGET_CUDA &&
      (scop_info_.user_config_.GetEnableMatmul() ||
      scop_info_.user_config_.GetEnableConvTensorCore())) {
    node = InsertMarkerImpl(node);
  }
  if (scop_info_.user_config_.GetEnableSoftmaxFusion() &&
      scop_info_.user_config_.GetMindTrickWasUsed()) {
    scop_info_.user_config_.SetMindTrickWasUsed(false);
  }
  return node.get_schedule();
}

}  // namespace poly
}  // namespace ir
}  // namespace akg