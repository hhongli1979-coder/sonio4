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

#ifndef CPU_MEMORY_MANAGER_H_
#define CPU_MEMORY_MANAGER_H_

#include "poly/schedule_pass.h"
#include "common/common_util.h"

namespace akg {
namespace ir {
namespace poly {

using TensorClusters = std::pair<isl::id, std::vector<std::shared_ptr<TensorFootprintCluster>>>;

/*
 * Manager shared memory in GPU.
 */
class CpuMemoryManager : public SchedulePass {
 public:
  explicit CpuMemoryManager(ScopInfo &scop_info) : scop_info_(scop_info) { pass_name_ = __FUNCTION__; };
  ~CpuMemoryManager() {}

  virtual isl::schedule Run(isl::schedule sch);

  isl::schedule_node ManageToShareBelow(const isl::schedule &root_sch, isl::schedule_node &node);

  void GatherBufferFootprintDefInfo(const isl::schedule_node &node, BufferDefInfo &tensor_info);

  isl::schedule_node HoistClusters(const isl::schedule_node &root, const isl::schedule_node &node);

  isl::schedule_node HoistMemory(isl::schedule_node &tree, GpuMemType type, const isl::id &tensor_id,
                                 TensorFootprintCluster &cluster, bool force_last_extension_odd);

  bool CoalescingAccessWay(const isl::schedule_node &root, const isl::schedule_node &node,
                           const TensorFootprintCluster &cluster);

  isl::schedule_node HoistSharedMemoryOnMark(const isl::schedule_node &root);

  isl::schedule InsertVectorizedMarker(const isl::schedule &sch);

 private:
  ScopInfo &scop_info_;
  bool hoist_tensor_c_{false};
  bool is_matmul_{false};
};

}  // namespace poly
}  // namespace ir
}  // namespace akg

#endif
