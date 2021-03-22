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

#include "emit_pass.h"
#include "gpu_isl_emitter_reduce.h"

namespace akg {
namespace ir {
namespace poly {
Stmt GpuIslEmitterTensorCore::Emit(const isl::ast_node &node) {
  Stmt stmt = GpuIslEmitter::Emit(node);

  if (info_.user_config_.GetEnableTensorCoreUsePoly()) {
    stmt = EmitForTensorCore(stmt, tensor_core_info_, info_);
  } else {
    tensor_core_info_.cast_tensors_ = info_.analysis_result_.GetCastTensors();
    stmt = EmitForTensorCoreDesignOne(stmt, tensor_core_info_);
  }

  return stmt;
}

Stmt GpuIslEmitterTensorCore::EmitMark(const isl::ast_node_mark &node) {
  std::string mark = node.get_id().get_name();
  // add for tensor core
  if ((mark == MATRIX_A) || (mark == MATRIX_B) || (mark == MATRIX_C) || (mark == WARP_MARKER) || (mark == FRAGMENT_A) ||
      (mark == FRAGMENT_B) || (mark == FRAGMENT_C)) {
    Stmt stmt = EmitAst(node.get_node());
    if (!stmt.defined()) {
      return Stmt();
    }
    return AttrStmt::make(Expr("INFO"), mark, StringImm::make(mark), stmt);
  }
  return GpuIslEmitter::EmitMark(node);
}

Expr GpuIslEmitterTensorCore::AdaptPolyNewVar(std::string name) {
  Expr e;
  std::string t0_string = T0;
  int suffix_len = t0_string.size() + 1;
  auto tensor_name = name.substr(0, name.size() - suffix_len);
  if (!info_.user_config_.GetReplaceConfig().count(tensor_name)) {
    return e;
  }
  auto mapping_cfg = (info_.user_config_.GetReplaceConfig()[tensor_name]);
  CHECK(mapping_cfg) << "mapping config is null.";
  int mx = mapping_cfg->GetX().second;
  if (name.find(WARP_COMPUTE) != std::string::npos) {
    if (name.find(T0) != std::string::npos) {
      e = Div::make(iter_name_map_[T0], WARP_SIZE);
      e = Mod::make(e, mx);
      return e;
    } else if (name.find(T1) != std::string::npos) {
      e = Div::make(iter_name_map_[T0], WARP_SIZE);
      e = Div::make(e, mx);
      return e;
    }
  }

  return GpuIslEmitter::AdaptPolyNewVar(name);
}

void GetNameWithoutShared(isl::id &tensor_id, ScopInfo &info) {
  if (info.user_config_.GetEnableMatmul()) {
    size_t pos = tensor_id.get_name().find(SHARE_SUFFIX);
    std::string substr = tensor_id.get_name().substr(0, pos);
    if (pos != 0) tensor_id = isl::id(tensor_id.ctx(), substr);
  }
}

isl::multi_aff GpuIslEmitterTensorCore::TensorAccessMultAff(isl::id &tensor_id, const Array<Expr> &tensor_index,
                                                            const isl::id &node_id) {
  GetNameWithoutShared(tensor_id, info_);
  return IslEmitter::TensorAccessMultAff(tensor_id, tensor_index, node_id);
}

}  // namespace poly
}  // namespace ir
}  // namespace akg
