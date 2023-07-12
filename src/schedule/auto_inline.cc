/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
/*
 * 2021.10.28 - Add auto inline logic for hybrid and extern op
 */
#include <tvm/ir_visitor.h>
#include <tvm/operation.h>
#include <tvm/schedule_pass.h>
#include <tvm.h>
#include <vector>
#include <stack>

#include "build_module.h"
#include "picojson.h"
#include <dirent.h>
#include <fstream>

namespace air {
namespace schedule {
bool IsElemWise(const Operation &op);
}  // namespace schedule
}  // namespace air

namespace akg {
namespace schedule {
using air::Stage;
constexpr int BIT32 = 32;

// filter for op can not be inlined
class InlineFilter : public IRVisitor {
 public:
  InlineFilter() {}
  ~InlineFilter() override = default;

  void Visit_(const Call *op) final {
    if (op->name == "tvm_if_then_else" || op->name == "proposal_sort") {
      is_filtered_ = true;
      return;
    }
    IRVisitor::Visit_(op);
  }

  void Visit_(const Cast *op) final {
    if (op->value.type() == Int(8) || op->value.type() == UInt(8)) {
      is_filtered_ = true;
      return;
    }
  }

  void Visit_(const Select *op) final {
    is_filtered_ = true;
    return;
  }

  bool is_filtered_{false};
};

struct Constraint {
  std::string statement;
  picojson::array meta;
  picojson::array coefficients;
  bool is_pad;
  bool processed;
};

bool IsStartsWith(const std::string &str, const std::string &prefix) {
  if (str.size() < prefix.size()) {
    return false;
  }
  std::string compare = str.substr(0, prefix.size());
  return (compare == prefix);
}

// op can not be inlined
bool CantInline(const Operation &op, const Target &target) {
  if (target->device_type != kDLCce) {
    return false;
  }
  if (const auto compute = op.as<ComputeOpNode>()) {
    InlineFilter v;
    for (auto &e : compute->body) {
      v.Visit(e);
      if (v.is_filtered_) {
        return true;
      }
    }
  }
  return false;
}

bool IsInjective(const Operation &op) {
  if (const auto compute = op.as<ComputeOpNode>()) {
    return compute->reduce_axis.size() == 0;
  }
  return false;
}

bool IsConvInline(const Operation &op, const std::unordered_set<std::string> &inputs) {
  if (const auto compute = op.as<ComputeOpNode>()) {
    if (inputs.count(compute->name)) {
      bool can_inline = true;
      for (auto &e : compute->body) {
        auto call = e.as<Call>();
        if (!(call && call->call_type == Call::Halide)) {
          can_inline = false;
          g_attrs.Set(kEnablePaddingFusion, air::make_const(Int(BIT32), true));
        }
      }
      return can_inline;
    } else {
      return true;
    }
  }
  return false;
}

// Returns true if each of the subsequent stage either performs distributive operation on the output tensor,
// or does not operate on the tensor at all.
bool CheckDistributive(const Array<Stage> &stages, size_t i) {
  auto op = stages[i]->op;
  auto CheckFunc = [&op](const NodeRef &n) {
    if (auto call = n.as<Call>()) {
      if (call->func.defined() && call->func.same_as(op)) {
        return true;
      }
    }
    return false;
  };
  for (size_t j = i + 1; j < stages.size(); ++j) {
    if (auto compute = stages[j]->op.as<ComputeOpNode>()) {
      for (auto e: compute->body) {
        bool has_func = false;
        PostOrderVisit(e, [&has_func, &CheckFunc](const NodeRef &n) {
          if (CheckFunc(n)) {
            has_func = true;
          }
        });
        if (!has_func) continue;
        if (auto mul = e.as<Mul>()) {
          if (!CheckFunc(mul->a) && !CheckFunc(mul->b)) {
            return false;
          }
        } else if (auto div = e.as<Div>()) {
          if (!CheckFunc(div->a) && !CheckFunc(div->b)) {
            return false;
          }
        }
      }
      return CheckDistributive(stages, j);
    } else {
      auto extern_op = stages[j]->op.as<air::ExternOpNode>();
      auto hybrid_op = stages[j]->op.as<air::HybridOpNode>();
      Stmt body;
      if (extern_op != nullptr) {
        body = extern_op->body;
      } else if (hybrid_op != nullptr) {
        body = hybrid_op->body;
      } else {
        continue;
      }
      bool has_func = false;
      PostOrderVisit(body, [&has_func, &CheckFunc](const NodeRef &n) {
        if (CheckFunc(n)) {
          has_func = true;
        }
      });
      if (has_func) {
        return false;
      }
    }
  }
  return true;
}

bool IsReduceInline(const Array<Stage> &stages, size_t i) {
  auto compute = stages[i]->op.as<ComputeOpNode>();
  if (compute == nullptr || !compute->body[0]->IsInstance<air::ir::Reduce>()) {
    return false;
  }
  return CheckDistributive(stages, i);
}

class ConvInputDetector : public IRVisitor {
 public:
  ConvInputDetector() {}
  ~ConvInputDetector() override = default;

  void Visit_(const Call *op) final {
    if (op->call_type == Call::Halide) {
      conv_inputs_.insert(op->name);
      return;
    }
    IRVisitor::Visit_(op);
  }

  std::unordered_set<std::string> conv_inputs_;
};

void GetConvInputName(const Operation &op, std::unordered_set<std::string> &inputs) {
  if (const auto compute = op.as<ComputeOpNode>()) {
    ConvInputDetector v = ConvInputDetector();
    for (auto &e : compute->body) {
      v.Visit(e);
    }
    inputs = v.conv_inputs_;
  }
}

class CSE {
 public:
  std::unordered_set<Operation> FindCommonSubexpr(Schedule sch) {
    for (const Stage &s : sch->stages) {
      op_list.insert(s->op);
    }
    for (const auto &op : sch->outputs) {
      count_used_number(op);
    }
    for (const auto &op : counter) {
      if (op.second > 1) {
        RemoveShortCommonExpr(op.first, op.first);
      }
    }
    std::unordered_set<Operation> common_op;
    for (const auto &op : counter) {
      if (op.first.as<ComputeOpNode>() != nullptr && op.second > 1) {
        common_op.insert(op.first);
      }
    }
    return common_op;
  }

 private:
  void count_used_number(const Operation &op) {
    if (const auto compute = op.as<ComputeOpNode>()) {
      for (const auto parent : op->InputTensors()) {
        if (op_list.count(parent->op) == 0) continue;
        if (counter.count(parent->op) == 0) counter[parent->op] = 0;
        counter[parent->op]++;
        count_used_number(parent->op);
      }
    }
  }

  void RemoveShortCommonExpr(const Operation op, const Operation root) {
    if (const auto cur_op = op.as<ComputeOpNode>()) {
      for (const auto parent : cur_op->InputTensors()) {
        if (counter.count(parent->op) && counter[root] > 3) {
          counter[parent->op] -= counter[root];
        }
        RemoveShortCommonExpr(parent->op, root);
      }
    }
  }

  std::unordered_set<Operation> op_list;
  std::unordered_map<Operation, int> counter;
};

std::unordered_set<Operation, NodeHash, NodeEqual> GetFilterOp(const Array<Expr> &filter_exprs) {
  std::unordered_set<Operation, NodeHash, NodeEqual> filter_op;
  for (const auto &arg : filter_exprs) {
    PostOrderVisit(arg, [&filter_op](const NodeRef &node) {
      if (auto call = node.as<Call>()) {
        if (call->func.defined() && call->func->IsInstance<ComputeOpNode>()) {
          filter_op.insert(Downcast<Operation>(call->func));
        }
      }
    });
  }
  return filter_op;
}

class GetCubeMatmulInput : public IRVisitor {
 public:
  Array<Expr> Run(Schedule sch) {
    for (Stage s : sch->stages) {
      auto op = s->op;
      if (op->tag == "dense" || op->tag == "batch_matmul" || op->tag == "matmul") {
        auto compute_op = op.as<ComputeOpNode>();
        CHECK(compute_op);
        for (const auto &e : compute_op->body) {
          Visit(e);
        }
      }
    }
    return input_exprs_;
  }

 private:
  void Visit_(const Reduce *op) override {
    if (op->combiner.defined() && op->combiner->result.size() > 0) {
      auto call = op->combiner->result[0].as<Call>();
      // "mad" : call of cube matmul in the cce
      if (call && call->name == "mad" && call->call_type == Call::PureIntrinsic) {
        auto mad_real_args = op->source;
        for (auto arg : mad_real_args) {
          input_exprs_.push_back(arg);
        }
      }
    }
    return IRVisitor::Visit_(op);
  }

  Array<Expr> input_exprs_;
};

picojson::array ParseAndUpdateConstraintsForPad(const picojson::array &constraints, std::vector<size_t> &front_pad) {
  picojson::array new_constraints;
  size_t cur_pad_num = 0;
  int non_pad_idx = front_pad.size();

  std::vector<Constraint> constraint_info;
  for (const auto &constraint : constraints) {
    Constraint info;
    CHECK(constraint.is<picojson::object>());
    const picojson::object &constraint_obj = constraint.get<picojson::object>();
    for (const auto &item : constraint_obj) {
      if (item.first == "statement") {
        CHECK(item.second.is<std::string>());
        info.statement = item.second.get<std::string>();
      } else if (item.first == "meta") {
        CHECK(item.second.is<picojson::array>());
        info.meta = item.second.get<picojson::array>();
      } else if (item.first == "coefficients") {
        CHECK(item.second.is<picojson::array>());
        info.coefficients = item.second.get<picojson::array>();
        info.is_pad = !(info.coefficients.begin()->get<std::string>().find("1") != std::string::npos);
      }
    }
    info.processed = false;
    constraint_info.push_back(info);
  }

  picojson::object new_constraint;
  while (cur_pad_num < front_pad.size()) {
    for (auto &info : constraint_info) {
      if (info.is_pad && !info.processed && (front_pad[cur_pad_num] == info.coefficients.size() - 1)) {
        new_constraint["statement"] = picojson::value("S_" + std::to_string(cur_pad_num));
        new_constraint["meta"] = picojson::value(info.meta);
        new_constraint["coefficients"] = picojson::value(info.coefficients);
        new_constraints.push_back(picojson::value(new_constraint));
        cur_pad_num += 1;
        info.processed = true;
      }
    }
  }

  for (auto &info : constraint_info) {
    if (!info.processed) {
      new_constraint["statement"] = picojson::value("S_" + std::to_string(non_pad_idx));
      new_constraint["meta"] = picojson::value(info.meta);
      new_constraint["coefficients"] = picojson::value(info.coefficients);
      new_constraints.push_back(picojson::value(new_constraint));
      non_pad_idx += 1;
    }
  }

  return new_constraints;
}

void AutoInline(Schedule sch, const Target &target, bool enable_cse) {
  std::unordered_set<Operation, NodeHash, NodeEqual> uninlinable;
  std::unordered_set<Operation, NodeHash, NodeEqual> no_inject_inline;
  bool has_csr = false;
  for (size_t i = 0; i < sch->stages.size(); ++i) {
    if (auto extern_op = sch->stages[i]->op.as<air::ExternOpNode>()) {
      if (extern_op->attrs.count("csr_op")) {
        has_csr = true;
      }
    }
  }
  for (const Stage &s : sch->stages) {
    if (const auto op = s->op.as<air::HybridOpNode>()) {
      // disable inline the inputs of an op in the following two cases:
      // 1. if the op has the attr disable_inline_inject,
      //    that is the op refusing any inline injecting from inputs
      // 2. if the target is cce, as any inline inputs will be recreated
      //    by the tothreeaddress pass
      if (op->attrs.count("disable_inline_inject") && !has_csr) {
        for (Tensor t : op->inputs) {
          if (!t->op->IsInstance<PlaceholderOpNode>()) no_inject_inline.insert(t->op);
        }
      } else if (target->device_type == kDLCce) {
        for (Tensor t : op->inputs) {
          uninlinable.insert(t->op);
        }
      }
    }
    if (const auto op = s->op.as<air::ExternOpNode>()) {
      if (op->attrs.count("disable_inline_inject") && !has_csr) {
        for (Tensor t : op->inputs) {
          if (!t->op->IsInstance<PlaceholderOpNode>()) no_inject_inline.insert(t->op);
        }
      } else if (target->device_type == kDLCce) {
        for (Tensor t : op->inputs) {
          uninlinable.insert(t->op);
        }
      }
    }
  }

  bool has_conv = false;
  std::unordered_set<std::string> conv_inputs;
  bool has_matmul = false;
  std::unordered_set<std::string> matmul_inputs;
  for (const Stage &s : sch->stages) {
    if (s->op->name == "Conv") {
      has_conv = true;
      GetConvInputName(s->op, conv_inputs);
    } else if (s->op->tag == "matmul") {
      has_matmul = true;
      GetConvInputName(s->op, matmul_inputs);
    }
  }

  std::unordered_set<Operation> common_subexpr;
  if (target->device_type != kDLCce && enable_cse) {
    common_subexpr = CSE().FindCommonSubexpr(sch);
  }

  // For the CCE, do not perform the inline for input exprs of some calls
  if (target->device_type == kDLCce) {
    auto input_exprs = GetCubeMatmulInput().Run(sch);
    auto filter_op = GetFilterOp(input_exprs);
    uninlinable.insert(filter_op.begin(), filter_op.end());
  }

  std::vector<size_t> front_pad;
  bool before_backbone = true;

  for (size_t i = 0; i < sch->stages.size(); ++i) {
    auto s = sch->stages[i];
    if (no_inject_inline.count(s->op)) {
      s->no_inline_inject = true;
      continue;
    }

    // for cases like batchmatmul,add,reshape,transpose
    // we should split it into (batchmatmul),(add),(reshape,transpose)
    // for cases like batchmatmul,add,transpose
    // we should split it into (batchmatmul),(add),(transpose)
    // for cases like batchmatmul,add,split
    // we should split it into (batchmatmul),(add),(split)
    auto NeedSplit = [&]() -> bool {
      return (i < sch->stages.size() - 1 && sch->stages[i + 1]->op->name.find("T_reshape") == 0 &&
          i < sch->stages.size() - 2 && sch->stages[i + 2]->op->name.find("T_transpose") == 0) ||
          (i < sch->stages.size() - 1 && sch->stages[i]->op->name.find("T_reshape") != 0 &&
          sch->stages[i + 1]->op->name.find("T_transpose") == 0) ||
          (i < sch->stages.size() - 1 && sch->stages[i + 1]->op->name.find("T_split") == 0);
    };

    auto DisableInline = [&]() -> bool {
      return i < sch->stages.size() - 1 && sch->stages[i + 1]->op->tag == "comm_reduce";
    };

    if (s->op->tag == "injective,pad" && before_backbone) {
      front_pad.push_back(s->op->root_iter_vars().size());
    }
    if (s->op->name == "Conv" || s->op->tag == "matmul") {
      before_backbone = false;
    }

    if (!s.is_scheduled() &&
        ((IsInjective(s->op) || air::schedule::IsElemWise(s->op)) ||
          (IsReduceInline(sch->stages, i) && has_csr)) && !CantInline(s->op, target) &&
        !s->is_output && uninlinable.count(s->op) == 0 && 
        !(has_conv && (!IsConvInline(s->op, conv_inputs) || s->op->tag == "injective,pad")) &&
        !(has_matmul && (!(IsConvInline(s->op, matmul_inputs) && !NeedSplit()) || s->op->tag == "injective,pad")) &&
        (s->op->attrs.count("no_inline") == 0 && common_subexpr.count(s->op) == 0) &&
        !((g_attrs.GetBool(kDisableInlineReduce, false) && DisableInline()))) {
      static_cast<void>(s.compute_inline());
    }
  }

  auto mindtrick_dir = std::getenv("MS_AKG_MIND_TRICKS_DIR");
  if (mindtrick_dir && (front_pad.size() > 0) && g_attrs.count(kOrigKernelName) > 0 &&
      !g_attrs[kOrigKernelName].as<StringImm>()->value.empty() && g_attrs.GetBool(kEnableUpdateMindTricks, false)) {
    DIR *const dir = opendir(mindtrick_dir);
    if (dir) {
      std::vector<std::string> files;
      for (auto entry = readdir(dir); entry; entry = readdir(dir)) {
        const std::string &filename = std::string(entry->d_name);
        if (filename.length() > 5 && filename.compare(filename.length() - 5, 5, ".json") == 0 &&
            IsStartsWith(filename, g_attrs[kOrigKernelName].as<StringImm>()->value)) {
          const std::string mindtrick_path = std::string(mindtrick_dir) + "/" + filename;
          std::ifstream mindtrick_stream(mindtrick_path);
          picojson::value mindtrick_json;
          std::string err = picojson::parse(mindtrick_json, mindtrick_stream);
          CHECK(err.empty()) << "json parse error, error message: " << err;
          mindtrick_stream.close();

          picojson::object new_mindtrick_obj;
          const picojson::object &mindtrick_obj = mindtrick_json.get<picojson::object>();

          for (const auto &item : mindtrick_obj) {
            if (item.first == "operator") {
              CHECK(item.second.is<std::string>());
              new_mindtrick_obj["operator"] = picojson::value(item.second.get<std::string>());
            } else if (item.first == "name") {
              CHECK(item.second.is<std::string>());
              new_mindtrick_obj["name"] = picojson::value(item.second.get<std::string>());
            } else if (item.first == "soft constraints") {
              CHECK(item.second.is<picojson::array>());
              new_mindtrick_obj["soft constraints"] = picojson::value(
                ParseAndUpdateConstraintsForPad(item.second.get<picojson::array>(), front_pad));
            }
          }

          std::ofstream of(mindtrick_path);
          of << picojson::value(new_mindtrick_obj).serialize() << std::endl;
          of.close();
          break;
        }
      }
    }
  }
}
}  // namespace schedule
}  // namespace akg
