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

#include "fuse_epilogue.h"
#include "poly/schedule_tree_util.h"

namespace akg {
namespace ir {
namespace poly {

isl::schedule_node EpilogueFuse::Run(const isl::schedule_node &orig_node) {
  // this transformation only wants to enable codegen with reducelib for reduce+elementwise cases in softmax
  isl::schedule_node res_node = orig_node;
  isl::schedule_node root_node = orig_node.root();

  isl::union_set old_domain = root_node.child(0).get_domain();
  isl::schedule_node domain_node = isl::schedule_node::from_domain(old_domain);
  res_node = ReConstructChildScheduleTree(domain_node, root_node, orig_node);

  auto sequence_node = orig_node.child(0).as<isl::schedule_node_sequence>();
  isl::multi_union_pw_aff fused_mupa = isl::multi_union_pw_aff();
  isl::union_set_list filters = isl::union_set_list(root_node.child(0).ctx(),
                                                    orig_node.as<isl::schedule_node_band>().get_domain().n_set());

  sequence_node.foreach_descendant_top_down([&fused_mupa, &filters](const isl::schedule_node &each_node) -> bool {
    if (auto band_node = each_node.as<isl::schedule_node_band>()) {
      if (auto filter_node = each_node.parent().as<isl::schedule_node_filter>()) {
        filter_node.get_filter().foreach_set([&](const isl::set &set) -> void {
          filters = filters.add(set);
        });
      }
      fused_mupa = fused_mupa.is_null() ? band_node.get_partial_schedule() :
                   fused_mupa.union_add(band_node.get_partial_schedule());
      return false;
    }
    return true;
  });

  while (res_node.has_children()) {
    res_node = res_node.child(0);
  }

  auto orig_band_node = orig_node.as<isl::schedule_node_band>();
  res_node = res_node.insert_partial_schedule(orig_band_node.get_partial_schedule().flat_range_product(fused_mupa));
  auto band_node = res_node.as<isl::schedule_node_band>();
  band_node = band_node.set_permutable(1);
  for (size_t i = 0; i < band_node.n_member(); ++i) {
    if (i < band_node.n_member() - 1) {
      band_node = band_node.member_set_coincident(i, 1);
    } else {
      band_node = band_node.member_set_coincident(i, 0);
    }
  }
  res_node = band_node.child(0).insert_sequence(filters);
  return res_node.parent();
}

}  // namespace poly
}  // namespace ir
}  // namespace akg