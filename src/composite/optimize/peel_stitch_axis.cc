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

#include "composite/optimize/peel_stitch_axis.h"

namespace akg {
class CompositePeel {
 public:
  CompositePeel(Stmt stmt) : stmt_(stmt) {}
  void Analyze(){};
  NodeRef GetPeelingSpace() {
    Array<Expr> space;
    space.push_back(Expr(1));
    space.push_back(Expr(2));
    return space;
  };
  Stmt GetPeelingBody(StitchAxis stitch_axis) { return stmt_; }
  Stmt GetPeelingBody(const NodeRef &peeling) { return stmt_; }
  Stmt stmt_;
};
Stmt PeelStitchAxis::Run(const Stmt &stmt) { return CompositePeel(stmt).GetPeelingBody(info_.opt.stitch_axis); }

Map<std::string, NodeRef> GetPeeledDesc(const Stmt &stmt, const NodeRef &peeling,
                                        const Map<std::string, NodeRef> &build_info) {
  CompositePeel peel(stmt);
  auto peeled_body = peel.GetPeelingBody(peeling);
  return DumpToJson(peeled_body, build_info);
}

NodeRef CompositePeelAnalyze(const Stmt &stmt) {
  CompositePeel peel(stmt);
  peel.Analyze();
  auto peeling_space = peel.GetPeelingSpace();
  return peeling_space;
}
TVM_REGISTER_GLOBAL("get_peeled_desc").set_body_typed(GetPeeledDesc);
TVM_REGISTER_GLOBAL("composite_peel_analyze").set_body_typed(CompositePeelAnalyze);
}  // namespace akg
