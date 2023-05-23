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

#ifndef POLY_SEPARATE_EPILOGUE_H_
#define POLY_SEPARATE_EPILOGUE_H_

#include "poly/schedule_pass.h"

namespace akg {
namespace ir {
namespace poly {

class EpilogueSeparate {
  public:
    explicit EpilogueSeparate(ScopInfo &scop_info) : scop_info_(scop_info) {}
    ~EpilogueSeparate() {}

    isl::schedule_node Run(const isl::schedule_node &node);
    bool is_epilogue_ = false;

  protected:
    ScopInfo &scop_info_;

  private:
    isl::schedule_node SeparateScheduleTree(const isl::schedule_node &cur_node, const isl::schedule_node &orig_node,
                                            const isl::union_set &domain);
    isl::schedule_node SeparateChildScheduleTree(const isl::schedule_node &cur_node, const isl::schedule_node &orig_node,
                                                 const isl::union_set &domain);
    isl::schedule_node SeparateSetOrSequenceNode(const isl::schedule_node &cur_node, const isl::schedule_node &orig_node,
                                                 const isl::union_set &domain);
    isl::schedule_node SeparateBandNode(const isl::schedule_node &cur_node, const isl::schedule_node &orig_node,
                                        const isl::union_set &domain);
};

}   // namespace poly
}   // namespace ir
}   // namespace akg

#endif  // POLY_SEPARATE_EPILOGUE_H_