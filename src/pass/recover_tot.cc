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

#include <dmlc/common.h>
#include <tvm/ir.h>
#include <tvm/expr.h>
#include <tvm/operation.h>
#include <tvm/ir_visitor.h>
#include <tvm/ir_mutator.h>
#include <tvm/expr_operator.h>
#include <tvm/ir_pass.h>
#include <tvm/buffer.h>
#include <tvm/target_info.h>
#include <tvm/build_module.h>
#include <tvm/runtime/device_api.h>

#include <unordered_map>

#include "common/common_util.h"
#include "pass/utils.h"
#include "ir_pass.h"

namespace akg {
namespace ir {
namespace {
bool IsTargetAttrStmt(const AttrStmt *op, const std::string &input_name) {
  auto op_value = op->value.as<StringImm>();
  if (op_value == nullptr || op_value->value != "promote_vectorization") {
    return false;
  }
  auto for_stmt = op->body.as<For>();
  if (for_stmt == nullptr) {
    return false;
  }
  auto attr_stmt = for_stmt->body.as<AttrStmt>();
  if (attr_stmt == nullptr) {
    return false;
  }
  auto attr_value = attr_stmt->value.as<StringImm>();
  if (attr_value == nullptr || attr_value->value != "GMRead") {
    return false;
  }
  auto provide_stmt = attr_stmt->body.as<Provide>();
  if (provide_stmt == nullptr) {
    return false;
  }
  auto input_call = provide_stmt->value.as<Call>();
  if (input_call == nullptr) {
    return false;
  }
  if (input_call->name != input_name) {
    return false;
  }
  return true;
}

struct RecoverInfo {
  std::string inner_realize_name;  // input_0_local
  Expr index_of_index_tensor;      // threadidx.x
  bool loop_var_in_index{false};
  Expr min;     // 0
  Expr extent;  // 8
};

class TotVisitor : public IRVisitor {
 public:
  TotVisitor(const Map<std::string, NodeRef> &tot, RecoverInfo *recover) : tot_info_(tot), recover_info_(recover) {}
  ~TotVisitor() override = default;

  void Visit_(const Realize *op) override {
    recover_info_->inner_realize_name = op->func->func_name();
    this->Visit(op->body);
  }

  void Visit_(const AttrStmt *op) {
    if (!IsTargetAttrStmt(op, tot_info_.at("gatherInput0").as<StringImm>()->value)) {
      this->Visit(op->body);
      return;
    }
    auto for_stmt = op->body.as<For>();
    auto attr_stmt = for_stmt->body.as<AttrStmt>();
    auto provide_stmt = attr_stmt->body.as<Provide>();
    auto input_call = provide_stmt->value.as<Call>();

    loop_var_ = for_stmt->loop_var;
    recover_info_->min = for_stmt->min;
    recover_info_->extent = for_stmt->extent;
    recover_info_->index_of_index_tensor = input_call->args[tot_info_.at("gatherAxis").as<UIntImm>()->value];

    auto Find = [this](const NodeRef &node) {
      if (const auto var = node.as<Variable>()) {
        if (node.get() == loop_var_.get()) {
          recover_info_->loop_var_in_index = true;
        }
      }
    };
    PostOrderVisit(recover_info_->index_of_index_tensor, Find);
  }

 private:
  const Map<std::string, NodeRef> &tot_info_;
  RecoverInfo *recover_info_{nullptr};
  Var loop_var_;
};

class TotMutator : public IRMutator {
 public:
  TotMutator(const Map<std::string, NodeRef> &tot_info, const Stmt &stmt, const Buffer &new_b, const Tensor &new_t)
      : tot_info_(tot_info), stmt_(stmt), new_b_(new_b), new_t_(new_t) {}
  ~TotMutator() override = default;

  void CollectRecoverInfo() {
    TotVisitor tot_visitor(tot_info_, &recover_info_);
    tot_visitor.Visit(stmt_);
    index_type_ = Int(tot_info_.at("gatherIndexIntBits").as<IntImm>()->value);
  }

  // In case Vectorization is on
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (!IsTargetAttrStmt(op, tot_info_.at("gatherInput0").as<StringImm>()->value)) {
      Stmt body = this->Mutate(op->body);
      return AttrStmt::make(op->node, op->attr_key, op->value, body);
    }
    auto for_stmt = op->body.as<For>();              // cc12
    auto attr_stmt = for_stmt->body.as<AttrStmt>();  // GMRead
    auto provide_stmt = attr_stmt->body.as<Provide>();
    auto input_call = provide_stmt->value.as<Call>();  // input0

    auto tensor_call = Call::make(new_t_->dtype, new_t_->op->name, Array<Expr>{recover_info_.index_of_index_tensor},
                                  Call::CallType::Halide, new_t_->op);

    // case 1: insert GMRead attrstmt for scalar index_local before target attrstmt
    auto provide = Provide::make(index_tensor_->op, 0, tensor_call, Array<Expr>{Expr(0)});
    auto new_attr = AttrStmt::make(Expr(""), "GMRead", Expr("GMRead"), provide);
    // case 2: insset GMRead attrstmt and promote_vec attrstmt for tensor index_local
    if (recover_info_.loop_var_in_index) {
      provide = Provide::make(index_tensor_->op, 0, tensor_call, Array<Expr>{for_stmt->loop_var});
      auto attr = AttrStmt::make(Expr(""), "GMRead", Expr("GMRead"), provide);
      auto new_for =
        For::make(for_stmt->loop_var, for_stmt->min, for_stmt->extent, for_stmt->for_type, for_stmt->device_api, attr);
      new_attr = AttrStmt::make(op->node, op->attr_key, op->value, new_for);
    }

    // replace one arg of input_call by index_tensor_local
    Array<Expr> index{Expr(0)};
    if (recover_info_.loop_var_in_index) {
      index = Array<Expr>{for_stmt->loop_var};
    }
    Array<Expr> new_args;
    for (size_t i = 0; i < input_call->args.size(); ++i) {
      if (i == tot_info_.at("gatherAxis").as<UIntImm>()->value) {
        new_args.push_back(
          Call::make(index_tensor_->dtype, index_tensor_->op->name, index, Call::CallType::Halide, index_tensor_->op));
        continue;
      }
      new_args.push_back(input_call->args[i]);
    }
    auto update_input_call =
      Call::make(input_call->type, input_call->name, new_args, input_call->call_type, input_call->func);
    auto update_provide_stmt =
      Provide::make(provide_stmt->func, provide_stmt->value_index, update_input_call, provide_stmt->args);
    auto update_attr_stmt = AttrStmt::make(attr_stmt->node, attr_stmt->attr_key, attr_stmt->value, update_provide_stmt);
    auto update_for_stmt = For::make(for_stmt->loop_var, for_stmt->min, for_stmt->extent, for_stmt->for_type,
                                     for_stmt->device_api, update_attr_stmt);
    auto update_target_attr_stmt = AttrStmt::make(op->node, op->attr_key, op->value, update_for_stmt);

    return Block::make(new_attr, update_target_attr_stmt);
  }

  // In case Vectorization is on
  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    // insert attrstmt and realize
    if (recover_info_.inner_realize_name == op->func->func_name()) {
      Expr min = 0;
      Expr extent = 1;
      if (recover_info_.loop_var_in_index) {
        min = recover_info_.min;
        extent = recover_info_.extent;
      }
      Expr size = extent - min;
      Region bounds{Range::make_by_min_extent(min, extent)};
      index_tensor_ =
        placeholder(Array<Expr>{size}, index_type_, tot_info_.at("gatherIndex").as<StringImm>()->value + "_local");
      auto new_body = this->Mutate(op->body);
      auto realize =
        Realize::make(index_tensor_->op, index_tensor_->value_index, index_type_, bounds, const_true(1), new_body);
      auto attr = AttrStmt::make(index_tensor_->op, "realize_scope", Expr("local"), realize);
      return Realize::make(op->func, op->value_index, op->type, op->bounds, op->condition, attr);
    }
    Stmt body = this->Mutate(op->body);
    return Realize::make(op->func, op->value_index, op->type, op->bounds, op->condition, body);
  }

  // In case Vectorization is off
  Expr Mutate_(const Call *op, const Expr &e) final {
    if (op->name == tot_info_.at("gatherInput0").as<StringImm>()->value) {
      Array<Expr> new_args;
      for (size_t i = 0; i < op->args.size(); ++i) {
        if (i == tot_info_.at("gatherAxis").as<UIntImm>()->value) {
          new_args.push_back(Call::make(new_t_->dtype, new_t_->op->name, Array<Expr>{op->args[i]},
                                        Call::CallType::Halide, new_t_->op));
          continue;
        }
        new_args.push_back(op->args[i]);
      }
      return Call::make(op->type, op->name, new_args, op->call_type, op->func);
    }
    return IRMutator::Mutate_(op, e);
  }

 private:
  const Map<std::string, NodeRef> &tot_info_;
  const Stmt &stmt_;
  RecoverInfo recover_info_;
  Tensor index_tensor_;
  const Buffer &new_b_;
  const Tensor &new_t_;
  air::DataType index_type_;
};
}  // namespace

Stmt RecoverTOT(const Stmt &stmt, const Map<std::string, NodeRef> &tot_info, const Buffer &new_b, const Tensor &new_t) {
  TotMutator tot_mutator(tot_info, stmt, new_b, new_t);
  tot_mutator.CollectRecoverInfo();
  return tot_mutator.Mutate(stmt);
}
}  // namespace ir
}  // namespace akg
