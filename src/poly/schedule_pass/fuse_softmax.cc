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

#include "fuse_softmax.h"
#include "poly/schedule_tree_util.h"

namespace akg {
namespace ir {
namespace poly {

isl::schedule_node SoftmaxFuse::Run(const isl::schedule_node &orig_node) {
  // this transformation only wants to enable codegen with reducelib for elmentwise+reduce+reduce+elementwise cases
  isl::schedule_node res_node = orig_node;
  isl::schedule_node root_node = orig_node.root();
  int start_depth = orig_node.get_tree_depth();

  isl::union_set old_domain = root_node.child(0).get_domain();
  isl::schedule_node domain_node = isl::schedule_node::from_domain(old_domain);
  res_node = ReConstructChildScheduleTree(domain_node, root_node, orig_node);

  auto sequence_node = orig_node.child(0).as<isl::schedule_node_sequence>();
  isl::multi_union_pw_aff fused_mupa = isl::multi_union_pw_aff();
  isl::union_set_list filters = isl::union_set_list(root_node.child(0).ctx(), 2);

  sequence_node.foreach_descendant_top_down([&fused_mupa](const isl::schedule_node &each_node) -> bool {
    if (auto band_node = each_node.as<isl::schedule_node_band>()) {
      fused_mupa = fused_mupa.is_null() ? band_node.get_partial_schedule() :
                   fused_mupa.union_add(band_node.get_partial_schedule());
      return false;
    }
    return true;
  });

  isl::union_set reducemax_filter;
  isl::union_set reducesum_filter;
  for (unsigned int i = 1; i < sequence_node.n_children(); i++) {
    isl::schedule_node_filter filter = sequence_node.child(i).as<isl::schedule_node_filter>();
    if (reducesum_filter.is_null()) {
      reducesum_filter = filter.get_filter();
    } else {
      reducesum_filter = reducesum_filter.unite(filter.get_filter());
    }
  }

  reducemax_filter = sequence_node.child(0).as<isl::schedule_node_filter>().get_filter();
  filters = filters.add(reducemax_filter);
  filters = filters.add(reducesum_filter);

  while (res_node.has_children()) {
    res_node = res_node.child(0);
  }

  res_node = res_node.insert_sequence(filters);
  auto orig_band_node = orig_node.as<isl::schedule_node_band>();

  for (unsigned int i = 0; i < res_node.as<isl::schedule_node_sequence>().n_children(); i++) {
    int sequence_depth = res_node.get_tree_depth();
    auto filter_node = res_node.as<isl::schedule_node_sequence>().child(i).as<isl::schedule_node_filter>();
    filters = isl::union_set_list(root_node.child(0).ctx(), filter_node.n_children());
    filter_node.get_filter().foreach_set([&](const isl::set &set) -> void {
      filters = filters.add(set);
    });
    auto child_node = filter_node.child(0);

    child_node = child_node.insert_partial_schedule(
      orig_band_node.get_partial_schedule().flat_range_product(fused_mupa).intersect_domain(filter_node.get_filter()));
    auto band_node = child_node.as<isl::schedule_node_band>();
    band_node = band_node.set_permutable(1);
    for (size_t i = 0; i < band_node.n_member(); ++i) {
      if (i < band_node.n_member() - 1) {
        band_node = band_node.member_set_coincident(i, 1);
      } else {
        band_node = band_node.member_set_coincident(i, 0);
      }
    }
    res_node = band_node.child(0).insert_sequence(filters);
    res_node = res_node.ancestor(res_node.get_tree_depth() - sequence_depth);
  }

  res_node = res_node.ancestor(res_node.get_tree_depth() - start_depth);
  
  return res_node;
}

}  // namespace poly
}  // namespace ir
}  // namespace akg