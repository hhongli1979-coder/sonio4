/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include <tvm/ir.h>
#include <tvm/ir_mutator.h>
#include <ir_pass.h>

#include "codegen/util.h"

namespace akg {
namespace ir {
constexpr int BIT32 = 32;

class HalideInfoOrderEncoder : public IRMutator {
 public:
  explicit HalideInfoOrderEncoder(const Map<std::string, NodeRef> &attrs) {
    if (attrs.count(kHalideInfoMap)) {
      auto halide_info_map = Downcast<Map<Expr, Expr>>(attrs.at(kHalideInfoMap));
      for (auto it : halide_info_map) {
        Expr info_idx = it.first;
        Expr tensor_name = it.second;
        CHECK(tensor_name.as<StringImm>());
        CHECK(info_idx.as<IntImm>());
        halide_info_map_[tensor_name.as<StringImm>()->value].insert(info_idx.as<IntImm>()->value);
      }
    }
  }

 private:
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    auto realize = op->body.as<Realize>();
    if (realize != nullptr && !halide_info_map_.empty() &&
        halide_info_map_.find(realize->func->func_name()) != halide_info_map_.end()) {
      auto index = halide_info_map_[realize->func->func_name()].begin();
      auto value = Expr(*index);
      halide_info_map_[realize->func->func_name()].erase(index);
      Stmt body = IRMutator::Mutate_(op, s);
      auto res = AttrStmt::make(make_zero(Int(BIT32)), kInfoNumber, value, body);
      return res;
    }
    return IRMutator::Mutate_(op, s);
  }
  std::unordered_map<std::string, std::set<int>> halide_info_map_;
};

Stmt EncodeHalideInfoOrder(const Stmt stmt, const Map<std::string, NodeRef> &attrs) {
  return HalideInfoOrderEncoder(attrs).Mutate(stmt);
}
}  // namespace ir
}  // namespace akg
