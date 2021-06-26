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
#include "composite/dimension_peeling.h"

namespace akg {
Stmt PeelStitchAxis::Run(const Stmt &stmt) {
  if (!info_.opt.tuning && info_.opt.peeling.empty()) {
    return stmt;
  }
  DimensionPeeler peeler;
  peeler.Analyze(stmt);
  if (info_.opt.tuning) {
    auto peeling_space = peeler.GetPeelSpace();
    Array<Expr> parsed_peeling_space;
    for (const auto &it : peeling_space) {
      parsed_peeling_space.push_back(Peeling2Str(it));
    }
    info_.opt.peeling_space = parsed_peeling_space;
    return stmt;
  }
  info_.opt.peel_info.peeled_tensors = peeler.GetPeelTensors(info_.opt.peeling);
  auto parsed_peeling = Str2Peeling(info_.opt.peeling);
  return peeler.GetPeelBody(parsed_peeling);
}
}  // namespace akg
