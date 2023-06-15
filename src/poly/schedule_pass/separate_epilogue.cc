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

#include "separate_epilogue.h"
#include "poly/schedule_tree_util.h"
#include <numeric>

namespace akg {
namespace ir {
namespace poly {

// Separate the schedule_tree, and separate the following child nodes in turn by recursive method.
// Currently only set, sequence, band, filter, mark, leaf nodes are supported.
isl::schedule_node EpilogueSeparate::SeparateScheduleTree(const isl::schedule_node &cur_node,
                                                          const isl::schedule_node &orig_node,
                                                          const isl::union_set &domain) {
  auto node = cur_node;
  if (orig_node.isa<isl::schedule_node_set>() || orig_node.isa<isl::schedule_node_sequence>()) {
    return SeparateSetOrSequenceNode(node, orig_node, domain);
  } else if (orig_node.isa<isl::schedule_node_band>()) {
    auto band = orig_node.as<isl::schedule_node_band>();
    node = SeparateBandNode(node, band, domain);
  } else if (orig_node.isa<isl::schedule_node_filter>()) {
    auto filter = orig_node.as<isl::schedule_node_filter>();
    if (!filter.get_filter().intersect(domain).is_empty()) {
      node = node.insert_filter(filter.get_filter().intersect(domain)); 
    }
  } else if (orig_node.isa<isl::schedule_node_mark>()) {
    auto mark = orig_node.as<isl::schedule_node_mark>();
    node = node.insert_mark(mark.get_id().get_name());
  } else if (orig_node.isa<isl::schedule_node_leaf>()) {
    return node;
  } else {
    LOG(FATAL) << "Currently only set, sequence, band, filter, mark, leaf nodes are supported.";
  }
  return SeparateChildScheduleTree(node, orig_node, domain);
}

// Separate the following child nodes in turn by recursive method.
isl::schedule_node EpilogueSeparate::SeparateChildScheduleTree(const isl::schedule_node &cur_node,
                                                               const isl::schedule_node &orig_node,
                                                               const isl::union_set &domain) {
  if (orig_node.n_children() == 0) {
    return cur_node;
  }
  return SeparateScheduleTree(cur_node.child(0), orig_node.child(0), domain).parent();
}

isl::schedule_node EpilogueSeparate::SeparateSetOrSequenceNode(const isl::schedule_node &cur_node,
                                                               const isl::schedule_node &orig_node,
                                                               const isl::union_set &domain) {
  std::vector<size_t> new_pos(orig_node.n_children());
  std::vector<size_t> included(orig_node.n_children(), 0);
  std::iota(std::begin(new_pos), std::end(new_pos), 0);

  auto filters = isl::union_set_list(cur_node.ctx(), orig_node.n_children());
  for (size_t i = 0; i < new_pos.size(); ++i) {
    auto child_node = orig_node.child(new_pos[i]);
    if (child_node.isa<isl::schedule_node_filter>()) {
      auto filter = child_node.as<isl::schedule_node_filter>();
      if (!filter.get_filter().intersect(domain).is_empty()) {
        filters = filters.add(filter.get_filter());
        included[i] = 1;
      }
    }
  }

  auto node = cur_node;
  if (orig_node.isa<isl::schedule_node_sequence>()) {
    node = node.insert_sequence(filters);
  } else {
    node = node.insert_set(filters);
  }

  for (size_t i = 0, j = 0; i < new_pos.size(); ++i) {
    if (included[i]) {
      node = SeparateChildScheduleTree(node.child(j), orig_node.child(new_pos[i]), domain).parent();
      j++;
    }
  }
  return node;
}

isl::schedule_node EpilogueSeparate::SeparateBandNode(const isl::schedule_node &cur_node,
                                                      const isl::schedule_node &orig_node,
                                                      const isl::union_set &domain) {
  auto orig_band = orig_node.as<isl::schedule_node_band>();
  isl::union_pw_aff_list mupa = orig_band.get_partial_schedule().intersect_domain(domain).get_union_pw_aff_list();
  isl::union_pw_aff_list new_mupa = isl::union_pw_aff_list();
  isl::schedule_node node;
  isl::space old_space = orig_band.get_space();
  isl::space new_space = isl::space(orig_node.ctx(), 0);
  std::vector visited(orig_band.n_member(), 1);
  if (is_epilogue_) {
    for (size_t i = 0; i < mupa.size(); i++) {
      if (mupa.at(i).max_val() > mupa.at(i).min_val()) {
        new_mupa = new_mupa.is_null() ? isl::union_pw_aff_list(mupa.at(i)) : new_mupa.add(mupa.at(i));
      } else {
        visited[i] = 0;
      }
    }
    if (new_mupa.is_null()) {
      return cur_node.parent();
    }
    new_space = new_space.add_unnamed_tuple_ui(new_mupa.size());
  } else {
    new_mupa = mupa;
    new_space = orig_band.get_space();
  }

  node = cur_node.insert_partial_schedule(isl::multi_union_pw_aff(new_space, new_mupa));
  auto band_node = node.as<isl::schedule_node_band>();
  band_node = band_node.set_permutable(orig_band.permutable());
  for (size_t i = 0, j = 0; i < orig_band.n_member(); ++i) {
    if (visited[i]) {
      band_node = band_node.member_set_coincident(j, orig_band.member_get_coincident(i));
      j++;
    }
  }
  return band_node;
}

isl::schedule_node EpilogueSeparate::Run(const isl::schedule_node &orig_node) {
  isl::schedule_node res_node = orig_node;
  isl::schedule_node root_node = orig_node.root();

  auto node = GetMarkerNode(orig_node, EPILOGUE_MARKER).parent();
  isl::schedule_node_filter epilogue_node = node.as<isl::schedule_node_filter>();
  std::unordered_set<isl::id, isl::IslIdIslHash> epilogue_ids;
  epilogue_node.get_filter().foreach_set([&epilogue_ids](const isl::set &set) -> void {
    epilogue_ids.emplace(set.get_tuple_id());
  });
  
  auto node_list = GetMarkerNodeList(orig_node, SPLIT_MARKER);
  std::unordered_set<isl::id, isl::IslIdIslHash> split_ids;
  for (const auto &node : node_list) {
    if (auto filter_node = node.parent().as<isl::schedule_node_filter>()) {
      filter_node.get_filter().foreach_set([&split_ids](const isl::set &set) -> void {
        split_ids.emplace(set.get_tuple_id());
      });
    }
  }

  isl::union_set old_domain = root_node.child(0).get_domain();
  isl::schedule_node domain_node = isl::schedule_node::from_domain(old_domain);
  res_node = ReConstructChildScheduleTree(domain_node, root_node, orig_node.child(0));
  if (scop_info_.user_config_.GetEnablePaddingFusion()) {
    res_node = res_node.child(0);
    for (unsigned int i = 0; i < res_node.as<isl::schedule_node_sequence>().n_children(); ++i) {
      if (auto filter_node = res_node.child(i).as<isl::schedule_node_filter>()) {
        if (auto mark_node = filter_node.child(0).as<isl::schedule_node_mark>()) {
          if (mark_node.get_id().get_name() != SKIP_MARKER) {
            res_node = res_node.child(i);
            break;
          }
        }
      }
    }
  }
  while (res_node.has_children()) {
    res_node = res_node.child(0);
  }

  // backbone, elementwise
  isl::union_set_list filters = isl::union_set_list(root_node.child(0).ctx(), 2);
  isl::schedule_node_sequence sequence_node = epilogue_node.parent().as<isl::schedule_node_sequence>();
  isl::union_set backbone_filter_set = isl::union_set::empty(root_node.child(0).ctx());
  isl::union_set epilogue_filter_set = isl::union_set::empty(root_node.child(0).ctx());
  isl::union_set split_filter_set = isl::union_set::empty(root_node.child(0).ctx());
  for (unsigned int i = 0; i < sequence_node.n_children(); ++i) {
    isl::schedule_node_filter child = sequence_node.child(i).as<isl::schedule_node_filter>();
    child.get_filter().foreach_set([&](const isl::set &set) -> void {
      if (epilogue_ids.find(set.get_tuple_id()) != epilogue_ids.end()) {
        epilogue_filter_set = epilogue_filter_set.unite(set);
      } else if (split_ids.find(set.get_tuple_id()) != split_ids.end()) {
        split_filter_set = split_filter_set.unite(set);
        epilogue_filter_set = epilogue_filter_set.unite(set);
      } else {
        backbone_filter_set = backbone_filter_set.unite(set);
      }
    });
  }
  filters = filters.add(backbone_filter_set);
  filters = filters.add(epilogue_filter_set);
  res_node = res_node.insert_sequence(filters);
  size_t start_depth = res_node.get_tree_depth();
  res_node = res_node.child(0).child(0).insert_sequence(isl::union_set_list(backbone_filter_set));
  res_node = SeparateChildScheduleTree(res_node.child(0), orig_node, backbone_filter_set);

  is_epilogue_ = true;
  res_node = res_node.ancestor(res_node.get_tree_depth() - start_depth);
  epilogue_filter_set = epilogue_filter_set.subtract(split_filter_set);
  // caution: here we assume there is a elementwise op before split op, like batchmatmul+add+split
  if (scop_info_.user_config_.GetEnableSplitFusion()) {
    res_node = res_node.child(1).child(0);
    filters = isl::union_set_list(root_node.child(0).ctx(), 2);
    filters = filters.add(epilogue_filter_set);
    filters = filters.add(split_filter_set);
    res_node = res_node.insert_sequence(filters);
    res_node = SeparateChildScheduleTree(res_node.child(0), orig_node, epilogue_filter_set);
    res_node = SeparateChildScheduleTree(res_node.child(1), orig_node, split_filter_set);
  } else {
    res_node = SeparateChildScheduleTree(res_node.child(1), orig_node, epilogue_filter_set).child(0).child(0);
  }
  res_node = res_node.ancestor(res_node.get_tree_depth() - start_depth);
  res_node = DeleUselessMarker(res_node, {EPILOGUE_MARKER, SPLIT_MARKER});
  return res_node.child(0).child(0).child(0);
}

}  // namespace poly
}  // namespace ir
}  // namespace akg