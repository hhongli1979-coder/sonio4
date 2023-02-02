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

#include <tvm/ir_mutator.h>
#include <tvm/ir.h>
#include <tvm/ir_pass.h>
#include "tvm.h"

#include "common/common_util.h"
#include "pass/utils.h"
#include "poly/dsa_utils.h"
#include "poly/poly_util.h"

namespace akg {
namespace ir {
namespace poly {
class FixRealizeScope : public IRMutator {
 public:
  FixRealizeScope() {}
  ~FixRealizeScope() override = default;

  enum class AttrStatus { NO_OP = -1, ELIM, CHECK };

  Stmt Run(const Stmt &s) { return this->Mutate(s); }

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key == "realize_scope" && op->value.as<StringImm>()) {
      attr_status_ = AttrStatus::NO_OP;
      if (op->value.as<StringImm>()->value == "") {
        attr_status_ = AttrStatus::ELIM;
        auto stmt = IRMutator::Mutate_(op, s);
        CHECK(stmt.as<AttrStmt>());
        return stmt.as<AttrStmt>()->body;
      } else {
        auto node = op->node.as<PlaceholderOpNode>();
        attr_status_ = AttrStatus::CHECK;
        auto stmt = IRMutator::Mutate_(op, s);
        auto realize_scope = "local." + GetCurrentScopeInRealize(node->name);
        if (realize_scope != op->value.as<StringImm>()->value) {
          LOG(INFO) << "Found mismatch realize scope: " << realize_scope << " vs " << op->value.as<StringImm>()->value;
          CHECK(stmt.as<AttrStmt>());
          auto body = stmt.as<AttrStmt>()->body;
          return AttrStmt::make(op->node, op->attr_key, Expr(realize_scope), body, op->bounds);
        } else {
          return stmt;
        }
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    if (attr_status_ == AttrStatus::ELIM) {
      attr_status_ = AttrStatus::NO_OP;
      auto stmt = IRMutator::Mutate_(op, s);
      CHECK(stmt.as<Realize>());
      return stmt.as<Realize>()->body;
    }
    return IRMutator::Mutate_(op, s);
  }

 private:
  AttrStatus attr_status_{AttrStatus::NO_OP};
  std::string GetCurrentScopeInRealize(const std::string &func_name) {
    if (func_name.empty()) {
      return "";
    }
    auto sp = akg::common::Split(func_name, "_");
    if (sp.size() <= 1) {
      return "";
    }
    return sp[sp.size() - 1];
  }
};

/**
 * This pass fixes poly's codegen:
 * 1. Fix realize scope in attr to be the same as actual realize;
 * 2. Remove attr with empty realize scope and corresponding realize;
 */
Stmt DsaHalideFixer(const Stmt &s, bool enable_c_init) {
  Stmt stmt = FixRealizeScope().Run(s);
  if (enable_c_init) {
    const int INT32 = 32;
    std::string init_bias_attr_key = "akg_c_init_bias";
    stmt = AttrStmt::make(make_zero(Int(INT32)), init_bias_attr_key, make_const(Int(INT32), 1), stmt);
  }
  return stmt;
}
}  // namespace poly
}  // namespace ir
}  // namespace akg
