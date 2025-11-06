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

//===----------------------------------------------------------------------===//
// AffineForVectorize.cpp
//
// Vectorize all innermost affine.for loops:
//   • If the upper bound is a constant and > 1: VF = upper-bound
//   • Otherwise                              : VF = --default-vf (default 512)
//
// Supports iter_args reductions; detect and skip broadcast-write
// (otherwise the verifier will complain).
//===----------------------------------------------------------------------===//

#include "akg/Dialect/Affine/Transforms/AffineForVectorize.h"

#include "mlir/Dialect/Affine/IR/AffineMemoryOpInterfaces.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "affine-for-vectorize"

using mlir::BlockArgument;
using mlir::DialectRegistry;
using mlir::LogicalResult;
using mlir::OpFoldResult;
using mlir::StringRef;
using mlir::Value;
using mlir::failure;
using mlir::success;

using mlir::affine::AffineDialect;
using mlir::affine::AffineForOp;
using mlir::affine::AffineStoreOp;
using mlir::affine::LoopReduction;
using mlir::affine::VectorizationStrategy;
using mlir::affine::isLoopParallel;
using mlir::affine::vectorizeAffineLoopNest;

using mlir::func::FuncOp;

using mlir::vector::VectorDialect;

namespace {

/// -------------------------------------------------------------------------
/// helper: If any AffineStoreOp's index map operands do NOT contain the
/// induction var, it will generate a broadcast-write. Return false in that case.
/// -------------------------------------------------------------------------
static bool allStoresUseIV(AffineForOp loop) {
  Value iv = loop.getInductionVar();
  bool ok = true;
  loop.walk([&](AffineStoreOp st) {
    auto mapOpnds = st.getMapOperands();  // Adapt to the new API
    if (llvm::none_of(mapOpnds, [&](Value v) { return v == iv; })) {
      ok = false;
    }
  });
  return ok;
}

/// Check if the loop is innermost
static bool isInnermostLoop(AffineForOp loop) {
  bool hasNested = false;
  loop.walk([&](AffineForOp nested) {
    if (nested != loop) {
      hasNested = true;
    }
  });
  return !hasNested;
}

/// Decide vector factor; return {VF, skipFlag}
static std::pair<int64_t, bool> decideVectorFactor(AffineForOp loop, int64_t defaultVF) {
  if (loop.getStep() != 1) {
    return {0, true};
  }

  // Constant upper bound
  if (loop.hasConstantUpperBound()) {
    int64_t ub = loop.getConstantUpperBound();
    if (ub > 1) {
      return {ub, false};
    }
    if (ub == 1 && allStoresUseIV(loop)) {
      return {defaultVF, false};
    }
    return {0, true};
  }

  // Dynamic upper bound
  if (!allStoresUseIV(loop)) {
    return {0, true};
  }
  return {defaultVF, false};
}

/// Build a 1-D VectorizationStrategy
static VectorizationStrategy build1DStrategy(AffineForOp loop, int64_t vecSize) {
  VectorizationStrategy strategy;
  strategy.vectorSizes = {vecSize};
  strategy.loopToVectorDim[loop] = 0;

  SmallVector<LoopReduction, 2> reductions;
  if (isLoopParallel(loop, &reductions) && !reductions.empty()) {
    strategy.reductionLoops[loop] = reductions;
  }
  return strategy;
}

/// -------------------------------------------------------------------------
/// Pass
/// -------------------------------------------------------------------------
class AffineForVectPass : public PassWrapper<AffineForVectPass, OperationPass<FuncOp>> {
  // cpplint: access specifier should be indented +1 level (2 spaces).
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AffineForVectPass)

  Option<int64_t> defaultVF{
      *this, "default-vf",
      llvm::cl::desc("Vector factor used when ub is dynamic or equal to 1"),
      llvm::cl::init(512)};

  AffineForVectPass() = default;

  AffineForVectPass(const AffineForVectPass &other) : PassWrapper(other) {
    defaultVF = other.defaultVF;
  }

  StringRef getArgument() const override { return "affine-for-vectorize"; }
  StringRef getDescription() const override {
    return "Vectorize each innermost affine.for loop (1-D). "
           "For dynamic trip count or ub==1, use --default-vf.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AffineDialect, VectorDialect, mlir::func::FuncDialect>();
  }

  void runOnOperation() override {
    FuncOp funcOp = getOperation();

    SmallVector<AffineForOp> leafLoops;
    funcOp.walk([&](AffineForOp forOp) {
      if (isInnermostLoop(forOp)) {
        leafLoops.push_back(forOp);
      }
    });

    for (AffineForOp loop : leafLoops) {
      auto [vf, skip] = decideVectorFactor(loop, defaultVF);
      if (skip || vf <= 0) {
        loop.emitRemark(DEBUG_TYPE) << "skip: not vectorizable";  // keep informative remark
        continue;
      }

      VectorizationStrategy vecStrategy = build1DStrategy(loop, vf);
      std::vector<SmallVector<AffineForOp, 2>> nest{
          SmallVector<AffineForOp, 2>{loop}};
      if (failed(vectorizeAffineLoopNest(nest, vecStrategy))) {
        loop.emitRemark(DEBUG_TYPE) << "vectorization failed";
      }
    }
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------
std::unique_ptr<OperationPass<FuncOp>> mlir::affine::createAffineForVectPass() {
  return std::make_unique<AffineForVectPass>();
}
