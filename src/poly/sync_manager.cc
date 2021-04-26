/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "sync_manager.h"
#include "poly_util.h"
#include "scop_info.h"

namespace akg {
namespace ir {
namespace poly {

isl::id SyncManager::MakeUniqueId(SyncLevel level) {
  if (level == SyncLevel::WARP) {
    // For now, tvm codegen does not support warp sync.
    // So, used shared sync instead of warp sync.
    return GetSyncId();
  } else {
    return GetSyncId();
  }
}

isl::id SyncManager::GetSyncId() const {
  static size_t count = 0;
  auto sync_id = std::string(SYNC_PREFIX) + std::to_string(count++);
  return isl::id(ctx_, sync_id);
}

isl::id SyncManager::GetWarpSyncId() const {
  static size_t count = 0;
  auto sync_id = std::string(WARP_SYNC_PREFIX) + std::to_string(count++);
  return isl::id(ctx_, sync_id);
}

isl::schedule_node SyncManager::InsertExtensionNode(const isl::schedule_node &node, SyncLevel level, bool after) {
  auto space = GetExtensionSpace(node, level);
  isl::schedule_node graft = isl::schedule_node::from_extension(space);
  auto extension_node = node;
  if (after) {
    extension_node = extension_node.graft_after(graft);
  } else {
    extension_node = extension_node.graft_before(graft);
  }
  return extension_node.ancestor(extension_distance_from_original_pos_);
}

isl::map SyncManager::GetExtensionSpace(const isl::schedule_node &node, SyncLevel level) {
  auto sync_id = MakeUniqueId(level);
  auto prefix = ShortScheduleMupa(node.root(), node.parent());
  auto schedule_space = prefix.get_space();
  auto space = schedule_space.params().add_named_tuple_id_ui(sync_id, 0);
  auto extension_space = isl::map::universe(schedule_space.map_from_domain_and_range(space));
  return extension_space;
}

bool SyncManager::IsRepeatSync(const isl::schedule_node orig_node) {
  // Determine whether there are repeated sync.
  auto node = orig_node;
  auto is_repeat_sync = false;
  while (node.has_children()) {
    node = node.child(node.n_children() - 1);
  }

  if (node.has_parent() && node.parent().isa<isl::schedule_node_filter>()) {
    auto filter = node.parent().as<isl::schedule_node_filter>().get_filter();
    filter.foreach_set([&is_repeat_sync](isl::set s) {
      if (s.get_tuple_name().find_first_of(SYNC_PREFIX) == 0) {
        is_repeat_sync = true;
        return;
      }
    });
  }
  return is_repeat_sync;
}

isl::schedule SyncManager::InsertPromotionSync(const isl::schedule &sch) {
  std::unordered_set<std::string> write_shared_tensor;
  auto InsertSyncForSequence = [this, &write_shared_tensor](isl::schedule_node node) -> isl::schedule_node {
    if (!node.isa<isl::schedule_node_sequence>()) {
      return node;
    }

    if (node.n_children() <= 1) {
      return node;
    }

    bool find_read_or_write = false;
    for (int i = node.n_children() - 1; i >= 0; --i) {
      auto filter_node = node.child(i).as<isl::schedule_node_filter>();
      CHECK(filter_node) << "Expected filters below sequence";
      // Transform isl::union_set to a vector of isl::set
      isl::union_set uset = filter_node.get_filter();
      std::vector<isl::set> vset;
      uset.foreach_set([&vset](isl::set s) { vset.push_back(s); });
      if (!vset.empty() &&
          ((vset[0].get_tuple_name() == READ_ID_NAME) || (vset[0].get_tuple_name() == WRITE_ID_NAME))) {
        find_read_or_write = true;
      }
      auto tmp = uset.unwrap().range();
      auto filter_name = vset[0].get_tuple_name();
      tmp.foreach_set([filter_name, &write_shared_tensor](const isl::set &s) -> void {
        std::string tensor_name = s.get_tuple_name();
        if (filter_name == SHARED_WRITE_ID_NAME) {
          size_t pos = 0;
          if ((pos = tensor_name.find(LOCAL_SUFFIX)) != std::string ::npos) {
            tensor_name = tensor_name.erase(pos, tensor_name.size() - pos);
          }
          write_shared_tensor.emplace(tensor_name);
        }
      });
    }

    if (!find_read_or_write) {
      return node;
    }

    std::string cur_filter_name = "";
    std::string next_filter_name = "";
    for (int i = node.n_children() - 1; i >= 0; --i) {
      auto filter_node = node.child(i).as<isl::schedule_node_filter>();
      isl::union_set uset = filter_node.get_filter();
      std::vector<isl::set> vset;
      uset.foreach_set([&vset](isl::set s) { vset.push_back(s); });
      // Get current filter name
      if (!vset.empty()) {
        cur_filter_name = vset[0].get_tuple_name();
      }
      // Do not insert sync after the filter node
      if (cur_filter_name == next_filter_name) {
        continue;
      }
      next_filter_name = cur_filter_name;

      if (IsRepeatSync(filter_node)) {
        continue;
      }

      // Insert sync after the filter node
      node = InsertExtensionNode(filter_node.child(0), SyncLevel::BLOCK, true).child(0);
    }
    return node;
  };
  auto final_sch = sch.get_root().map_descendant_bottom_up(InsertSyncForSequence).get_schedule();
  final_sch = InsertSharedWriteTensorSync(final_sch, write_shared_tensor);
  return final_sch;
}

isl::schedule SyncManager::InsertSharedWriteTensorSync(const isl::schedule &sch,
                                                       const std::unordered_set<std::string> write_shared_tensor) {
  auto InsertSharedWriteTensorSyncForFilter = [this,
                                               write_shared_tensor](isl::schedule_node node) -> isl::schedule_node {
    if (!node.isa<isl::schedule_node_sequence>()) {
      return node;
    }

    if (node.n_children() <= 1) {
      return node;
    }

    for (int i = node.n_children() - 1; i >= 0; --i) {
      auto filter_node = node.child(i).as<isl::schedule_node_filter>();
      isl::union_set uset = filter_node.get_filter();
      std::vector<isl::set> vset;
      uset.foreach_set([&vset](isl::set s) { vset.push_back(s); });
      // Get current filter name
      std::string cur_filter_name = "";
      if (vset.empty()) {
        continue;
      }
      cur_filter_name = vset[0].get_tuple_name();

      if (cur_filter_name != SHARED_READ_ID_NAME && cur_filter_name != WRITE_ID_NAME) {
        continue;
      }

      bool is_use_write_shared = false;
      auto promotion_target = uset.unwrap().range();
      promotion_target.foreach_set(
        [cur_filter_name, write_shared_tensor, &is_use_write_shared](const isl::set &s) -> void {
          std::string tensor_name = s.get_tuple_name();
          for (auto it = write_shared_tensor.begin(); it != write_shared_tensor.end(); ++it) {
            auto promotion_name = (cur_filter_name == SHARED_READ_ID_NAME) ? *it + LOCAL_SUFFIX : *it + SHARE_SUFFIX;
            is_use_write_shared = (tensor_name == promotion_name) ? true : is_use_write_shared;
          }
        });

      if (!is_use_write_shared) {
        continue;
      }

      if (filter_node.has_previous_sibling() && IsRepeatSync(filter_node.previous_sibling())) {
        continue;
      }

      // Insert sync before the filter node
      node = InsertExtensionNode(filter_node.child(0), SyncLevel::BLOCK, false).child(0);
    }
    return node;
  };
  auto final_sch = sch.get_root().map_descendant_bottom_up(InsertSharedWriteTensorSyncForFilter).get_schedule();
  return final_sch;
}

}  // namespace poly
}  // namespace ir
}  // namespace akg
