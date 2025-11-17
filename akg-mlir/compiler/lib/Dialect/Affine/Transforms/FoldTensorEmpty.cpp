/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "akg/Dialect/Affine/Transforms/FoldTensorEmpty.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
#define GEN_PASS_DECL_FOLDTENSOREMPTY
#define GEN_PASS_DEF_FOLDTENSOREMPTY
#include "akg/Dialect/Affine/Passes.h.inc"
}  // namespace mlir

using namespace mlir;

namespace {
class FoldTensorEmpty : public impl::FoldTensorEmptyBase<FoldTensorEmpty> {
  void runOnOperation() override;
};
} // namespace

void FoldTensorEmpty::runOnOperation() {
  MLIRContext *context = &getContext();
  RewritePatternSet patterns(context);
  tensor::populateFoldTensorEmptyPatterns(patterns);
  // if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
  if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
    return signalPassFailure();
}

std::unique_ptr<Pass> mlir::createFoldTensorEmptyPass() {
  return std::make_unique<FoldTensorEmpty>();
}
