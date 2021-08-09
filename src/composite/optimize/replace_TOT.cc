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

#include "composite/optimize/replace_TOT.h"

namespace akg {
// rename Gather to IdentityTot
class ReplaceOps : public IRMutator {
 public:
  explicit ReplaceOps(BuildInfo &inf) : inf_(inf) {}
  ~ReplaceOps() override = default;

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) {
    if (op->attr_key == "attrs") {
      auto attrs = Downcast<Map<std::string, NodeRef>>(op->node);
      if (attrs.find("axis") != attrs.end()) {
        if (attrs["axis"].as<IntImm>()) {
          axis_ = attrs["axis"].as<IntImm>()->value;
        }
        Stmt body = IRMutator::Mutate(op->body);
        return AttrStmt::make(op->node, op->attr_key, op->value, body);
      }
    }
    return s;
  }

  /*
  attr axis: 0
  output(108365,8) = Gather(input_0(19717, 8), input_1(108365))
  -------------->
  attr axis: 0
  output(108365,8) = IdentityTot(input_0(108365, 8))
  */
  Stmt Mutate_(const Provide *op, const Stmt &s) {
    auto call = op->value.as<Call>();
    if (call == nullptr || call->name != "Gather") {
      return IRMutator::Mutate_(op, s);
    }
    ++inf_.opt.tot_info.gather_num;
    Array<Expr> Gather_args = call->args;
    auto input0 = Gather_args[0].as<Call>();
    inf_.opt.tot_info.gather_input0.push_back(input0->name);
    auto indices_tensor = Gather_args[1].as<Call>();
    inf_.opt.tot_info.gather_input1.push_back(indices_tensor->name);
    inf_.opt.tot_info.gather_input1_size.push_back(indices_tensor->args[0]);
    if (indices_tensor->type.bits() == 32) {
      inf_.opt.tot_info.gather_input1_bits.push_back(Integer(32));
    } else if (indices_tensor->type.bits() == 64) {
      inf_.opt.tot_info.gather_input1_bits.push_back(Integer(64));
    }
    inf_.opt.tot_info.gather_axis.push_back(axis_);
    std::vector<std::string> old_inp_names(inf_.input_names);
    inf_.input_names.clear();
    for (auto name : old_inp_names) {
      if (name != indices_tensor->name) {
        inf_.input_names.push_back(name);
      }
    }
    auto input = Gather_args[0].as<Call>();
    auto output_shape = op->args;
    auto t = placeholder(output_shape, op->value.type(), input->name);
    auto new_input = Call::make(t->dtype, t->op->name, t->shape, Call::CallType::Halide, t->op);
    return Provide::make(op->func, 0,
                         Call::make(op->value.type(), "IdentityTot", Array<Expr>{new_input}, Call::CallType::PureIntrinsic),
                         op->args);
  }
 private:
  BuildInfo &inf_;
  int64_t axis_{0};
};

Stmt ReplaceTOT::Run(const Stmt &s) {
  return ReplaceOps(info_).Mutate(s);
}
}  // namespace akg
