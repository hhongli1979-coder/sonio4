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
#include "bishengir/Dialect/HFusion/IR/HFusion.h"

namespace mlir {
#define GEN_PASS_DECL_FOLDTENSOREMPTY
#define GEN_PASS_DEF_FOLDTENSOREMPTY
#include "akg/Dialect/Affine/Passes.h.inc"
}  // namespace mlir

using namespace mlir;

namespace {
class FoldTensorEmpty : public impl::FoldTensorEmptyBase<FoldTensorEmpty> {
  void runOnOperation() override;

/// tensor.empty does not define any tensor contents, so an unpack
/// can be folded away.
struct ExtractSliceWithLoadOp : public OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern<tensor::ExtractSliceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp extractSliceOp,
                                PatternRewriter &rewriter) const override {
    // Check for tensor.extract_slice source.
    auto emptyOp = extractSliceOp.getSource().getDefiningOp<tensor::EmptyOp>();
    if (emptyOp)
      return failure();

    // Replace the unpack directly with its destination.
    auto loc = extractSliceOp.getLoc();
    auto emptyTensor = rewriter.create<tensor::EmptyOp>(loc, extractSliceOp.getResultType().getShape(),
        extractSliceOp.getResultType().getElementType());
    auto loadOp = rewriter.create<hfusion::LoadOp>(loc, ValueRange{extractSliceOp.getResult()}, ValueRange{emptyTensor});
    rewriter.replaceOp(extractSliceOp, loadOp);

    return success();
  }
};
};
} // namespace

void FoldTensorEmpty::runOnOperation() {
  MLIRContext *context = &getContext();
  RewritePatternSet patterns(context);
  patterns.add<ExtractSliceWithLoadOp>(patterns.getContext(), /*benefit=*/1);
  tensor::populateFoldTensorEmptyPatterns(patterns);
  // if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
  if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
    return signalPassFailure();
}

std::unique_ptr<Pass> mlir::createFoldTensorEmptyPass() {
  return std::make_unique<FoldTensorEmpty>();
}
