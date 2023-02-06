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
/**
 * This pass fixes poly's codegen:
 * 1. Fix realize scope in attr to be the same as actual realize;
 * 2. Remove attr with empty realize scope and corresponding realize;
 */
#ifdef USE_AKG_COMPILE_STUB
Stmt DsaHalideFixer(const Stmt &s, bool enable_c_init) {
 return s;
}
#endif
}  // namespace poly
}  // namespace ir
}  // namespace akg
