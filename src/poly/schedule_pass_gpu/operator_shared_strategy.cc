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

#include "operator_shared_strategy.h"
#include "poly/schedule_tree_util.h"
#include "poly/scop.h"
#include "poly/dma_inject.h"
#include "poly/poly_util.h"
#include <vector>
#include <numeric>

namespace akg {
namespace ir {
namespace poly {

std::set<std::string> OperatorSharedStrategy::GetInitPromotedTensor() {
  std::set<std::string> init_tensors;
  auto RecordPromotedTensor = [&init_tensors, this](StmtIdHashMap tensor_map) -> void {
    for (const auto &item : tensor_map) {
      for (const auto &item_id : item.second) {
        init_tensors.emplace(item_id.get_name());
      }
    }
  };

  auto read_map = scop_info_.StmtReadMap();
  auto write_map = scop_info_.StmtWriteMap();
  RecordPromotedTensor(read_map);
  RecordPromotedTensor(write_map);
  return init_tensors;
}

void OperatorSharedStrategy::RecordInitPromotedTensor() {
  std::set<std::string> init_tensors = GetInitPromotedTensor();
  for (auto tensor : init_tensors) {
    auto id = isl::id(scop_info_.ctx_, tensor);
    if (all_tensors_.count(id) == 0) {
      all_tensors_[id] = TensorPriority::OTHERS;
    }
  }
}

std::set<std::string> OperatorSharedStrategy::GetMiddelPromotedTensor() {
  std::set<std::string> init_tensors = GetInitPromotedTensor();

  auto origin_binds = scop_info_.user_config_.GetOriginBind();
  std::set<std::string> orig_tensors;

  for (const auto &item : origin_binds) {
    if (!item.first.defined()) continue;
    auto id = isl::id(scop_info_.ctx_, item.first->op->name);
    orig_tensors.insert(id.get_name());
  }
  std::set<std::string> middle_tensors;
  std::set_difference(init_tensors.begin(), init_tensors.end(), orig_tensors.begin(), orig_tensors.end(),
                      std::inserter(middle_tensors, middle_tensors.begin()));
  return middle_tensors;
}

void OperatorSharedStrategy::RecordMiddelPromotedTensor() {
  std::set<std::string> middle_tensors = GetMiddelPromotedTensor();

  for (auto tensor : middle_tensors) {
    auto id = isl::id(scop_info_.ctx_, tensor);
    if (all_tensors_.count(id) == 0 || all_tensors_[id] < TensorPriority::MIDDLE) {
      all_tensors_[id] = TensorPriority::MIDDLE;
    }
  }
}

void OperatorSharedStrategy::RecordCustomPromotedTensors() {
  std::unordered_set<std::string> configed_tensors = scop_info_.user_config_.GetSharedTensors();

  for (const auto &item : configed_tensors) {
    auto id = isl::id(scop_info_.ctx_, item);
    if (all_tensors_.count(id) == 0 || all_tensors_[id] < TensorPriority::CUSTOM) {
      all_tensors_[id] = TensorPriority::CUSTOM;
    }
  }
}

void OperatorSharedStrategy::DeleteNotPromotedTensors() {
  std::unordered_set<std::string> tensors = scop_info_.user_config_.GetNotPromoteTensors();

  for (const auto &item : tensors) {
    auto id = isl::id(scop_info_.ctx_, item);
    if (all_tensors_.count(id) != 0) {
      all_tensors_.erase(id);
    }
  }
}

void OperatorSharedStrategy::RecordUniversalPromotedTensors() {
  RecordInitPromotedTensor();
  RecordMiddelPromotedTensor();
  RecordCustomPromotedTensors();
  DeleteNotPromotedTensors();
}

std::vector<std::pair<isl::id, TensorPriority>> OperatorSharedStrategy::SortPromotedTensorInfo() {
  auto Compute = [](std::pair<isl::id, TensorPriority> a, std::pair<isl::id, TensorPriority> b) -> bool {
    if (a.second == b.second) {
      return a.first.get_name() < b.first.get_name();
    }
    return a.second > b.second;
  };

  std::vector<std::pair<isl::id, TensorPriority>> tensor_list;
  for (auto it = all_tensors_.begin(); it != all_tensors_.end(); it++) {
    tensor_list.push_back(std::pair<isl::id, TensorPriority>(it->first, it->second));
  }

  std::sort(tensor_list.begin(), tensor_list.end(), Compute);
  return tensor_list;
}

bool OperatorSharedStrategy::CoalescingAccessWay(const isl::schedule_node &node, const isl::schedule_node &root,
                                                 const TensorFootprintCluster &cluster) {
  isl::union_map original = cluster.OrigianlAccessRelations();
  size_t tensor_dim = cluster.foot_print_.GetBoxDim();
  std::vector<isl::schedule_node> thread_marker = CollectFnNode(IsThreadMappedMark, root);
  for (auto item : thread_marker) {
    if (!(item.isa<isl::schedule_node_mark>()) && !(item.has_children()) &&
        !(item.child(0).isa<isl::schedule_node_filter>())) {
      continue;
    }
    isl::schedule_node thread_filter = item.child(0);
    if (!thread_filter.has_children()) {
      continue;
    }
    isl::schedule_node thread_band = thread_filter.child(0);
    if (!thread_band.has_children()) {
      continue;
    }
    isl::schedule_node inner_band = thread_band.child(0);
    size_t num_mapped_thread = inner_band.schedule_depth() - thread_band.schedule_depth();
    if (num_mapped_thread == 0) {
      continue;
    }
    size_t inner_depth = inner_band.schedule_depth();
    auto active_domains = CollectDomain(thread_band);
    auto local_access = original.intersect_domain(active_domains);
    auto schedule = ShortSchedule(inner_band);
    auto schedule_access = local_access.apply_domain(schedule);
    for (auto access : schedule_access.get_map_list()) {
      if (!IsSubsetForIncreaseDim(access, tensor_dim - 1, inner_depth - 1)) {
        return true;
      }
    }
  }
  return false;
}

bool OperatorSharedStrategy::IsLastAxis(const isl::schedule_node &orig_node, const isl::id &id) {
  if (!orig_node.isa<isl::schedule_node_band>()) {
    return false;
  }

  auto node = orig_node;
  auto band_node = node.as<isl::schedule_node_band>();
  auto n_parallel_axis = CountConsecutiveCoincident(band_node);
  node = band_node.split(n_parallel_axis);

  // Get read tensor information.
  auto reads_access = scop_info_.analysis_result_.GetReads().domain_factor_domain();
  bool is_contain = false;
  reads_access.range().foreach_set([id, &is_contain](const isl::set &set) -> void {
    if (set.get_tuple_id() == id) {
      is_contain = true;
      return;
    }
  });
  if (!is_contain) {
    return false;
  }

  int last_axis = GetLastAxis(node, reads_access);
  int band_n_member = static_cast<int>(band_node.n_member()) - 1;
  return last_axis != band_n_member;
}

bool OperatorSharedStrategy::CheckPromotion(const isl::schedule_node &current_node, const isl::schedule_node &node,
                                            const TensorFootprintCluster &cluster, const isl::id &id) {
  auto partial_sched_mupa = ShortScheduleMupa(current_node.root(), current_node);
  if (ReuseTensorCluster(cluster, partial_sched_mupa) || CoalescingAccessWay(current_node, node, cluster) ||
      IsLastAxis(current_node, id)) {
    return true;
  }
  return false;
}

void OperatorSharedStrategy::RecordPromotedTensorInfo(const isl::schedule_node &orig_node,
                                                      const std::string &mark_name) {
  std::vector<std::pair<isl::id, TensorPriority>> all_tensors = SortPromotedTensorInfo();
  if (all_tensors.size() <= 0) {
    return;
  }

  isl::union_map reads = scop_info_.analysis_result_.GetReads();
  isl::union_map writes = scop_info_.analysis_result_.GetWrites();
  isl::union_map copyin = scop_info_.analysis_result_.GetCopyin();
  isl::union_map fake_copyin = scop_info_.analysis_result_.GetFakeCopyin();

  std::vector<isl::schedule_node> nodes = CollectMarkNode(orig_node, mark_name);

  // Collect block config.
  auto block_cfg = scop_info_.user_config_.GetBlockConfig();
  CHECK(block_cfg != nullptr) << "block config is null";
  auto replace_cfg = scop_info_.user_config_.GetReplaceConfig();
  MappingStrategyAxisMap mapping_strategy = scop_info_.user_config_.GetOuterMappingStrategy(band_index_);
  std::unordered_set<std::string> non_repeated_idx = GetNonRepeatedIdx(mapping_strategy);
  auto mapping_filter_info = GetMappingFilterInfo(orig_node.root(), block_cfg, replace_cfg, non_repeated_idx);

  for (const auto &node : nodes) {
    auto tree = node.parent();
    CHECK(!IsAncestorMapToThread(tree)) << "shared memory promotion cannot below thread_marker.";
    auto partial_sched = LocalSchedule(tree);
    if (!mapping_filter_info.is_empty()) {
      partial_sched = partial_sched.intersect_domain(mapping_filter_info);
    }

    GpuMemType gpu_mem_type = GpuMemType::SHARED;
    MemType mem_type = MemType::SHARED_;
    if (is_local_) {
      gpu_mem_type = GpuMemType::LOCAL;
      mem_type = MemType::LOCAL_;
    }

    for (const auto &item : all_tensors) {
      auto id = item.first;

      isl::id dst_tensor_id = GetGpuIndexDstId(gpu_mem_type, id);
      if (scop_info_.IsCopyinTensor(id.get_name()) && band_index_ != 0) {
        dst_tensor_id = GetGpuIndexDstId(gpu_mem_type, id, band_index_);
      }
      std::vector<size_t> buffer_sizes;
      std::vector<std::pair<isl::id, MemType>> data_stream;
      data_stream.push_back(std::make_pair(id, MemType::DDR));
      data_stream.push_back(std::make_pair(id, mem_type));
      BufferDefInfo promoted_info = BufferDefInfo{id,
                                                  dst_tensor_id,
                                                  id,
                                                  MemType::DDR,
                                                  mark_name,
                                                  false,
                                                  false,
                                                  data_stream,
                                                  Tensor(),
                                                  Handle(),
                                                  buffer_sizes,
                                                  nullptr,
                                                  isl::union_map::empty(isl::space(scop_info_.ctx_, 0))};
      promoted_info.footprints_cluster =
        TensorFootprintCluster::HoistBufferFootprintCluster(partial_sched, id, reads, copyin, writes, fake_copyin);
      if (promoted_info.footprints_cluster == nullptr ||
          (item.second <= TensorPriority::OTHERS &&
           !CheckPromotion(tree, orig_node, *promoted_info.footprints_cluster, id))) {
        continue;
      }

      promoted_info.footprint_cluster_map.emplace_back(std::make_pair(tree, promoted_info.footprints_cluster));
      scop_info_.analysis_result_.buffer_def_infos_.push_back(promoted_info);
    }
  }
}

void OperatorSharedStrategy::CreateClusterList(const isl::schedule_node &node) {
  RecordUniversalPromotedTensors();
  for (const auto &mark_name : mark_names_) {
    RecordPromotedTensorInfo(node, mark_name);
  }
}

void ReduceSharedStrategy::CreateClusterList(const isl::schedule_node &node) {
  RecordMiddelPromotedTensor();
  RecordCustomPromotedTensors();
  DeleteNotPromotedTensors();

  RecordReduceTensors();
  for (const auto &mark_name : mark_names_) {
    RecordPromotedTensorInfo(node, mark_name);
  }
}

void ReduceSharedStrategy::RecordReduceTensors() {
  /*************************************************
   * In order to enable cuda atomic operator, add
   * these tensors for shared memory promotion list
   *************************************************/
  auto atomic_tensors = scop_info_.analysis_result_.GetAtomicTensors();
  if (!atomic_tensors.empty()) {
    for (const auto &item : atomic_tensors) {
      auto id = isl::id(scop_info_.ctx_, item.tensor_name);
      if (all_tensors_.count(id) == 0 || all_tensors_[id] < TensorPriority::SPECIAL) {
        all_tensors_[id] = TensorPriority::SPECIAL;
      }
    }
  }

  /***********************************************
   * For the condition that it is without cuda
   * atomic usage, but with reduce operation.
   * Also need to add these tensors for shared memory
   * promotion list.
   *********************************************/
  auto reduce_out_tensors = scop_info_.analysis_result_.GetReduceTensorInfoMap();
  for (const auto &item : reduce_out_tensors) {
    auto id = isl::id(scop_info_.ctx_, item.second.write_tensor_name);
    if (all_tensors_.count(id) == 0 || all_tensors_[id] < TensorPriority::SPECIAL) {
      all_tensors_[id] = TensorPriority::SPECIAL;
    }
  }
}

void BatchMatmulSharedStrategy::CreateClusterList(const isl::schedule_node &node) {
  RecordUniversalPromotedTensors();
  RecordBatchMatmulTensors();

  auto DeleteTensorSets = [this](const bool hoist_tensor_c) -> void {
    auto it = all_tensors_.begin();
    while (it != all_tensors_.end()) {
      auto id_name = it->first.get_name();
      if (!hoist_tensor_c) {
        if (GetTensorMark(id_name, scop_info_) == TENSOR_C) {
          it = all_tensors_.erase(it);
          continue;
        }
      } else {
        if (GetTensorMark(id_name, scop_info_) != TENSOR_C) {
          it = all_tensors_.erase(it);
          continue;
        }
      }
      ++it;
    }
  };
  auto tmp_all_tensors = all_tensors_;
  for (const auto &mark_name : mark_names_) {
    bool hoist_tensor_c = mark_name == PROMOTE_GLOBAL_TO_SHARED_C;
    all_tensors_ = tmp_all_tensors;
    DeleteTensorSets(hoist_tensor_c);
    RecordPromotedTensorInfo(node, mark_name);
  }
}

void BatchMatmulSharedStrategy::RecordBatchMatmulTensors() {
  auto tensors = GetMatmulTensorsName(scop_info_);
  auto RecordPromotedTensor = [&tensors, this](const std::string &matrix_name) -> void {
    if (tensors.count(matrix_name) == 0) {
      return;
    }
    auto id = isl::id(scop_info_.ctx_, tensors[matrix_name]);
    if (all_tensors_.count(id) == 0 || all_tensors_[id] < TensorPriority::SPECIAL) {
      all_tensors_[id] = TensorPriority::SPECIAL;
    }
  };

  RecordPromotedTensor(MATRIX_A);
  RecordPromotedTensor(MATRIX_B);
  RecordPromotedTensor(MATRIX_C);
}

void CpuMemoryStrategy::CreateClusterList(const isl::schedule_node &node) {
  RecordUniversalPromotedTensors();

  auto it = all_tensors_.begin();
  while (it != all_tensors_.end()) {
    auto id_name = it->first.get_name();
    if (GetTensorMark(id_name, scop_info_) == TENSOR_C) {
      it = all_tensors_.erase(it);
      continue;
    }
    ++it;
  }

  auto DeleteTensorSets = [this](const bool hoist_tensor_a) -> void {
    auto it = all_tensors_.begin();
    while (it != all_tensors_.end()) {
      auto id_name = it->first.get_name();
      if (!hoist_tensor_a) {
        if (GetTensorMark(id_name, scop_info_) != TENSOR_B) {
          it = all_tensors_.erase(it);
          continue;
        }
      } else {
        if (GetTensorMark(id_name, scop_info_) != TENSOR_A) {
          it = all_tensors_.erase(it);
          continue;
        }
      }
      ++it;
    }
  };
  auto tmp_all_tensors = all_tensors_;
  for (const auto &mark_name : mark_names_) {
    bool hoist_tensor_a = mark_name == PROMOTE_GLOBAL_TO_REGISTER_A;
    all_tensors_ = tmp_all_tensors;
    DeleteTensorSets(hoist_tensor_a);
    RecordPromotedTensorInfo(node, mark_name);
  }
}

}  // namespace poly
}  // namespace ir
}  // namespace akg
