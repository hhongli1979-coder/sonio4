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

/*===- ArithOnlyElementwiseTensorize.cpp -----------------------*- C++ -*-===*\
|  Promote element-wise arith./math.* operations in the innermost affine.for
|  loop to tensor semantics
|    1. affine.load   → memref.subview (slice along the innermost induction
|                       variable as a 1-D view) + bufferization.to_tensor
|    2. element-wise  → pure tensor computation (supports both arith + math)
|    3. affine.store  → bufferization.to_memref + memref.copy back to the same
|                       subview
|    4. Scalar constant broadcasting is kept intact
|    5. All logs go through llvm::errs()
|    6. The innermost loop is deleted once the pass succeeds
\*===----------------------------------------------------------------------===*/

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#define DEBUG_TYPE "arith-only-elementwise-tensorize"

using namespace mlir;
using llvm::errs;

// Commonly-used Affine ops
using mlir::affine::AffineForOp;
using mlir::affine::AffineLoadOp;
using mlir::affine::AffineStoreOp;
using mlir::affine::AffineYieldOp;

//==============================================================================
// Helper: decide whether an op is element-wise arith / math
//==============================================================================
static bool isElementwiseNumericOp(Operation *op) {
  if (!op || !op->getDialect() || op->getNumRegions() != 0)
    return false;

  // Allow only arith or math dialect
  Dialect *dial = op->getDialect();
  if (!isa<arith::ArithDialect>(dial) && !isa<math::MathDialect>(dial))
    return false;

  // arith.constant is allowed (for broadcasting)
  if (isa<arith::ConstantOp>(op))
    return true;

  // Op must be side-effect free
  if (auto mem = dyn_cast<MemoryEffectOpInterface>(op); mem && !mem.hasNoEffect())
    return false;

  auto isNumScalarOrTensor = [](Type t) {
    if (auto rt = t.dyn_cast<RankedTensorType>())
      return rt.getElementType().isIntOrFloat();
    return t.isIntOrFloat();
  };
  for (Type t : op->getResultTypes())
    if (!isNumScalarOrTensor(t)) return false;
  for (Value v : op->getOperands())
    if (!isNumScalarOrTensor(v.getType())) return false;

  return true;
}

static bool isInnermost(AffineForOp forOp) {
  bool nested = false;
  forOp.getBody()->walk([&](AffineForOp) { nested = true; });
  return !nested;
}

static RankedTensorType memrefToTensorType(MemRefType mty) {
  if (!mty.hasStaticShape())
    return {};
  return RankedTensorType::get(mty.getShape(), mty.getElementType());
}

//==============================================================================
// TensorizeState
//==============================================================================
struct TensorizeState {
  explicit TensorizeState(MLIRContext *ctx) : builder(ctx) {}

  OpBuilder builder;
  IRMapping valueTensorReplacement;
  DenseSet<Operation *> coveredOps;
  SmallVector<Operation *> newOps;

  void trackNewOp(Operation *op) { newOps.push_back(op); }

  void rollbackNewOps() {
    for (Operation *op : llvm::reverse(newOps))
      if (op && op->use_empty())
        op->erase();
    newOps.clear();
  }

  void registerOpTensorReplacement(Operation *oldOp, Operation *newOp) {
    errs() << "[tensorize] map op\n" << *oldOp << "\n → \n" << *newOp << "\n";
    coveredOps.insert(oldOp);
    for (auto [o, n] : llvm::zip(oldOp->getResults(), newOp->getResults()))
      valueTensorReplacement.map(o, n);
  }

  void registerValueTensorReplacement(Value oldV, Value newV) {
    errs() << "[tensorize] map value " << oldV << " → " << newV << "\n";
    valueTensorReplacement.map(oldV, newV);
  }

  void coverSideEffectingOp(Operation *oldOp, Operation *newOp) {
    errs() << "[tensorize] cover side effect op\n" << *oldOp << "\nwith\n"
           << *newOp << "\n";
    coveredOps.insert(oldOp);
  }
};

//==============================================================================
// Broadcast a scalar constant to a tensor constant
//==============================================================================
static FailureOr<arith::ConstantOp>
createTensorConstantFromScalar(arith::ConstantOp cst, RankedTensorType tty,
                               OpBuilder &b) {
  Attribute attr = cst.getValue();

  if (auto dense = attr.dyn_cast<DenseElementsAttr>()) {
    if (dense.getType() == tty)
      return b.create<arith::ConstantOp>(cst.getLoc(), dense);
    return failure();
  }

  Attribute elemAttr = attr;
  Type elemTy = tty.getElementType();
  if (auto intAttr = attr.dyn_cast<IntegerAttr>())
    elemAttr = (elemTy == intAttr.getType())
                   ? elemAttr
                   : IntegerAttr::get(elemTy, intAttr.getInt());
  else if (auto floatAttr = attr.dyn_cast<FloatAttr>())
    elemAttr = (elemTy == floatAttr.getType())
                   ? elemAttr
                   : FloatAttr::get(elemTy, floatAttr.getValue());
  else
    return failure();

  SmallVector<Attribute> vec(tty.getNumElements(), elemAttr);
  auto dense = DenseElementsAttr::get(tty, vec);
  return b.create<arith::ConstantOp>(cst.getLoc(), dense);
}

/// Build a 1-D subview sliced along the innermost dimension:
///   memref<d0×d1×…×d{r-2}×d{r-1}>  ↦  memref<d{r-1}>
/// For the first (rank-1) dims, offset is 0 when size == 1; otherwise a
/// dynamic index can be used.
static FailureOr<Value>
buildSubview1D(OpBuilder &b, Location loc,
               Value memref, ValueRange indices) {
  auto srcTy = memref.getType().dyn_cast<MemRefType>();
  if (!srcTy || !srcTy.hasStaticShape())
    return failure();

  const unsigned rank = srcTy.getRank();
  if (rank == 0)
    return failure();

  SmallVector<OpFoldResult> offsets, sizes,
                            strides(rank, b.getIndexAttr(1));

  bool needDynamicOffset = false;   // whether a dynamic offset is needed

  // ---- Handle the first (rank-1) dimensions ----
  for (unsigned i = 0; i < rank - 1; ++i) {
    if (srcTy.getDimSize(i) == 1) {
      offsets.push_back(b.getIndexAttr(0));                 // fixed 0
    } else if (i < indices.size()) {
      offsets.push_back(indices[i]);                        // dynamic index
      needDynamicOffset = true;
    } else {
      offsets.push_back(b.getIndexAttr(0));                 // default 0
    }
    sizes.push_back(b.getIndexAttr(1));                     // take size 1
  }

  // ---- Innermost dimension: full slice ----
  offsets.push_back(b.getIndexAttr(0));
  sizes  .push_back(b.getIndexAttr(srcTy.getShape().back()));

  // If any previous offset is dynamic, the linear offset is dynamic; otherwise 0
  auto ctx      = b.getContext();
  auto elemTy   = srcTy.getElementType();
  auto memSpace = srcTy.getMemorySpace();

  MemRefType resTy;
  if (needDynamicOffset) {
    auto layout = StridedLayoutAttr::get(
        ctx, ShapedType::kDynamic /* offset:? */, {1});
    resTy = MemRefType::get({srcTy.getShape().back()},
                            elemTy, layout, memSpace);
  } else {
    // Default layout ⇒ offset = 0, stride = 1
    resTy = MemRefType::get({srcTy.getShape().back()},
                        elemTy,
                        AffineMapAttr() /* layout = none */,
                        memSpace);
  }

  auto sub = b.create<memref::SubViewOp>(loc, resTy,
                                         memref, offsets, sizes, strides);
  return sub.getResult();
}

//==============================================================================
// Concrete op tensorization
//==============================================================================
static FailureOr<Operation *> tensorizeOneOp(Operation *op, TensorizeState &S);

static FailureOr<Operation *> handleLoad(AffineLoadOp ld, TensorizeState &S) {
  auto svOr =
      buildSubview1D(S.builder, ld.getLoc(), ld.getMemRef(), ld.getIndices());
  if (failed(svOr))
    return failure();
  Value sv = *svOr;

  auto tty = memrefToTensorType(cast<MemRefType>(sv.getType()));
  if (!tty)
    return failure();

  auto toT = S.builder.create<bufferization::ToTensorOp>(ld.getLoc(), tty, sv);
  S.trackNewOp(toT);
  S.registerValueTensorReplacement(ld.getResult(), toT.getResult());
  S.coveredOps.insert(ld.getOperation());
  return toT.getOperation();
}

static FailureOr<Operation *> handleStore(AffineStoreOp st, TensorizeState &S) {
  auto svOr =
      buildSubview1D(S.builder, st.getLoc(), st.getMemRef(), st.getIndices());
  if (failed(svOr))
    return failure();
  Value sv = *svOr;

  auto subTy = cast<MemRefType>(sv.getType());
  auto tensorTy = memrefToTensorType(subTy);
  if (!tensorTy)
    return failure();

  Value val = st.getValueToStore();
  Value tVal = S.valueTensorReplacement.lookupOrNull(val);
  if (!tVal) {
    if (auto cst = val.getDefiningOp<arith::ConstantOp>()) {
      auto tcst = createTensorConstantFromScalar(cst, tensorTy, S.builder);
      if (failed(tcst))
        return failure();
      S.trackNewOp(tcst->getOperation());
      S.registerOpTensorReplacement(cst, *tcst);
      tVal = tcst->getResult();
    }
  }
  if (!tVal || tVal.getType() != tensorTy)
    return failure();

  auto tmpMem =
      S.builder.create<bufferization::ToMemrefOp>(st.getLoc(), subTy, tVal);
  S.trackNewOp(tmpMem);
  auto copy = S.builder.create<memref::CopyOp>(st.getLoc(), tmpMem, sv);
  S.trackNewOp(copy);

  S.coverSideEffectingOp(st.getOperation(), copy.getOperation());
  st.erase();
  return copy.getOperation();
}

// Clone an element-wise op into its tensor version (arith or math)
static FailureOr<Operation *> cloneElemOpAsTensor(Operation *op,
                                                  ArrayRef<Value> operands,
                                                  RankedTensorType rtt,
                                                  TensorizeState &S) {
  OperationState st(op->getLoc(), op->getName());
  st.addOperands(operands);
  st.addAttributes(op->getAttrs());
  SmallVector<Type> resTys(op->getNumResults(), rtt);
  st.addTypes(resTys);

  Operation *newOp = S.builder.create(st);
  S.trackNewOp(newOp);
  S.registerOpTensorReplacement(op, newOp);
  return newOp;
}

static FailureOr<Operation *> handleElemOp(Operation *op, TensorizeState &S) {
  RankedTensorType tgtTy = nullptr;
  for (Value v : op->getOperands())
    if (auto tv = S.valueTensorReplacement.lookupOrNull(v))
      if (auto tt = tv.getType().dyn_cast<RankedTensorType>()) {
        tgtTy = tt;
        break;
      }
  if (!tgtTy)
    return failure();

  SmallVector<Value> newOperands;
  newOperands.reserve(op->getNumOperands());
  for (Value v : op->getOperands()) {
    if (auto tv = S.valueTensorReplacement.lookupOrNull(v)) {
      if (tv.getType() != tgtTy)
        return failure();
      newOperands.push_back(tv);
      continue;
    }
    if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
      auto tcst = createTensorConstantFromScalar(cst, tgtTy, S.builder);
      if (failed(tcst))
        return failure();
      S.trackNewOp(tcst->getOperation());
      S.registerOpTensorReplacement(cst, *tcst);
      newOperands.push_back(tcst->getResult());
      continue;
    }
    return failure();
  }
  return cloneElemOpAsTensor(op, newOperands, tgtTy, S);
}

static FailureOr<Operation *> tensorizeOneOp(Operation *op, TensorizeState &S) {
  if (auto ld = dyn_cast<AffineLoadOp>(op))
    return handleLoad(ld, S);
  if (auto st = dyn_cast<AffineStoreOp>(op))
    return handleStore(st, S);
  if (isElementwiseNumericOp(op))
    return handleElemOp(op, S);
  return failure();
}

//==============================================================================
// body eligibility (only allow load / store / arith / math / yield)
//==============================================================================
static bool isBodyEligible(AffineForOp forOp) {
  for (Operation &op : forOp.getBody()->getOperations()) {
    if (isa<AffineYieldOp>(op))
      continue;
    if (isa<AffineLoadOp, AffineStoreOp>(op))
      continue;
    if (isElementwiseNumericOp(&op))
      continue;
    return false;
  }
  return true;
}

//==============================================================================
// Pass
//==============================================================================
namespace {
#define GEN_PASS_DEF_ARITHONLYELEMENTWISETENSORIZE
#define GEN_PASS_DECL_ARITHONLYELEMENTWISETENSORIZE
#include "akg/Dialect/Affine/Passes.h.inc"

struct ArithOnlyElementwiseTensorizePass
    : public impl::ArithOnlyElementwiseTensorizeBase<
          ArithOnlyElementwiseTensorizePass> {

  // Dialect dependencies
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect,
                    affine::AffineDialect,
                    bufferization::BufferizationDialect,
                    memref::MemRefDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    SmallVector<AffineForOp> inners;
    func.walk([&](AffineForOp f) {
      if (isInnermost(f))
        inners.push_back(f);
    });

    for (AffineForOp forOp : inners) {
      if (!isBodyEligible(forOp))
        continue;

      errs() << "\n[tensorize] ===== try loop =====\n" << forOp << "\n";
      TensorizeState S(forOp.getContext());
      S.builder.setInsertionPoint(forOp);

      bool fail = false;
      for (Operation &oref :
           llvm::make_early_inc_range(forOp.getBody()->getOperations())) {
        if (isa<AffineYieldOp>(oref)) {
          S.coveredOps.insert(&oref);
          continue;
        }
        if (failed(tensorizeOneOp(&oref, S))) {
          errs() << "[tensorize] failed on\n" << oref << "\n";
          fail = true;
          break;
        }
      }

      if (fail) {
        S.rollbackNewOps();
        continue;
      }

      bool allCovered = true;
      for (Operation &op : forOp.getBody()->getOperations())
        if (!isa<AffineYieldOp>(op) && !S.coveredOps.contains(&op)) {
          errs() << "[tensorize] uncovered op\n" << op << "\n";
          allCovered = false;
          break;
        }
      if (!allCovered) {
        S.rollbackNewOps();
        continue;
      }

      errs() << "[tensorize] success, erase loop\n";
      forOp.erase();
    }
  }
};
} // namespace

//==============================================================================
// Factory
//==============================================================================
namespace mlir {
namespace affine {
std::unique_ptr<Pass> createArithOnlyElementwiseTensorizePass() {
  return std::make_unique<ArithOnlyElementwiseTensorizePass>();
}
} // namespace affine
} // namespace mlir