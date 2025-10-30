/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

 #include "akg/Dialect/Linalg/Transforms/MatchAndMarkReductionOps.h"

 #include "akg/Utils/AKGGlobalVars.hpp"
 #include "akg/Utils/AnalysisCommon.hpp"
 #include "llvm/IR/Module.h"
 #include "llvm/Pass.h"
 #include "llvm/Support/Debug.h"
 #include "mlir/Dialect/Affine/IR/AffineOps.h"
 #include "mlir/Dialect/Arith/IR/Arith.h"
 #include "mlir/Dialect/Func/IR/FuncOps.h"
 #include "mlir/Dialect/Linalg/IR/Linalg.h"
 #include "mlir/Dialect/MemRef/IR/MemRef.h"
 #include "mlir/Dialect/SCF/IR/SCF.h"
 #include "mlir/IR/AffineMap.h"
 #include "mlir/IR/Builders.h"
 #include "mlir/IR/BuiltinDialect.h"
 #include "mlir/IR/BuiltinOps.h"
 #include "mlir/IR/Value.h"
 #include "mlir/Pass/Pass.h"
 #include "mlir/Pass/PassRegistry.h"
 #include "mlir/Transforms/DialectConversion.h"
 
 namespace mlir {
 #define GEN_PASS_DECL_MATCHANDMARKREDUCTIONOPS
 #define GEN_PASS_DEF_MATCHANDMARKREDUCTIONOPS
 #include "akg/Dialect/Linalg/Passes.h.inc"
 }  // namespace mlir
 
 using namespace mlir;
 using namespace akgglobal;
 
 namespace mlir {
 namespace linalg {
 namespace {
 
 static bool isReductionPattern(Operation *op) {
   if (op->getNumOperands() != 2 || op->getNumResults() != 1)
     return false;
 
   // 必须处于某个 affine.for 循环内
   Operation *parentLoop = nullptr;
   Operation *current = op->getParentOp();
   while (current) {
     if (isa<affine::AffineForOp>(current)) {
       parentLoop = current;
       break;
     }
     current = current->getParentOp();
   }
   if (!parentLoop) return false;
 
   // 找到把结果 c 写回的 store（样例为 affine.store %4, %alloc_0[...]）
   affine::AffineStoreOp storeOp = nullptr;
   for (auto *user : op->getResult(0).getUsers()) {
     if (auto s = dyn_cast<affine::AffineStoreOp>(user)) {
       storeOp = s;
       // llvm::dbgs() << "  Found store user: " << *user << "\n";
       break;
     }
   }
   if (!storeOp) {
     // llvm::dbgs() << "  -> Not identified as reduction pattern (no store user)\n";
     return false;
   }
 
   // 输出 memref 的 rank
   auto outMemrefType = dyn_cast<MemRefType>(storeOp.getMemRef().getType());
   if (!outMemrefType) return false;
   int32_t outRank = outMemrefType.getRank();
 
   auto getLoadRank = [](Value v) -> std::optional<int64_t> {
     if (auto load = v.getDefiningOp<affine::AffineLoadOp>()) {
       if (auto mt = dyn_cast<MemRefType>(load.getMemRef().getType()))
         return mt.getRank();
     }
     if (auto mload = v.getDefiningOp<memref::LoadOp>()) {
       if (auto mt = dyn_cast<MemRefType>(mload.getMemRef().getType()))
         return mt.getRank();
     }
     return std::nullopt;
   };
 
   Value a = op->getOperand(0);
   Value b = op->getOperand(1);
   auto aRank = getLoadRank(a);
   auto bRank = getLoadRank(b);
 
   if (!aRank.has_value() || !bRank.has_value()) {
     return false;
   }
 
   bool higherThenOutA = (*aRank > outRank);
   bool higherThenOutB = (*bRank > outRank);
   bool equalOutA = (*aRank == outRank);
   bool equalOutB = (*bRank == outRank);
 
   // 判定规约：一高一等于输出维度
   if ((higherThenOutA && equalOutB) || (higherThenOutB && equalOutA)) {
     return true;
   }
   return false;
 }
 
 static void MatchAndMarkRedOpInLinalg(Operation *funcOp) {
   OpBuilder builder(funcOp);
   (void)funcOp->walk([&](linalg::GenericOp genericOp) {
     auto iteratorTypes = genericOp.getIteratorTypesArray();
     SmallVector<mlir::Attribute> intAttrs;
     int axis = 0;
     int reduceAxis = 0;
     bool is_reduction_x = false;
     for (auto it : iteratorTypes) {
       if (it == utils::IteratorType::reduction) {
         reduceAxis++;
         auto intAttr = builder.getIntegerAttr(builder.getIndexType(), axis);
         intAttrs.push_back(intAttr);
         if (static_cast<size_t>(axis) == iteratorTypes.size() - 1) {
           is_reduction_x = true;
         }
       }
       axis++;
     }
     ArrayAttr axesAttr = builder.getArrayAttr(intAttrs);
     // if has reduction axis
     if (axesAttr.size() >= 1) {
       Operation *yield_op = &genericOp.getRegion().front().getOperations().back();
       Operation *op = yield_op->getOperand(0).getDefiningOp();
       op->setAttr(kReductionAxesStr, axesAttr);
       ReduceDirection reduceDirection = ReduceDirection::UNKNOWN;
       if (reduceAxis == axis) {
         reduceDirection = ReduceDirection::ALL;
       } else if (is_reduction_x) {
         reduceDirection = ReduceDirection::X;
       } else {
         reduceDirection = ReduceDirection::Y;
       }
       auto strAttr = builder.getStringAttr(reduceDirectionMap.at(reduceDirection));
       op->setAttr(kReductionTypeStr, strAttr);
       GpuScheduleTool::getInstance().setReduceDirection((size_t)reduceDirection);
     }
   });
 } //gpu/cpu
 
 // Update reduction_axes in affine dialect
 static void MatchAndMarkRedOpInAffine(Operation *funcOp) {
   OpBuilder builder(funcOp);
   
   // First pass: identify reduction operations and mark them
   (void)funcOp->walk([&](Operation *op) {
     if (isReductionPattern(op)) {
       // Mark this operation as a reduction
       op->setAttr(kReductionAxesStr, builder.getArrayAttr({}));
     } else {
     }
     
   });
   
   // Second pass: collect reduction axes and update attributes
   SmallVector<Operation *, 8> reduceLoops = CommonUtils::collectReductionAxes(funcOp);
   for (auto reduceLoop : reduceLoops) {
     reduceLoop->setAttr("reduceLoop", builder.getUnitAttr());
   }
   
   (void)funcOp->walk([&](Operation *redOp) {
     if (!isa<mlir::func::FuncOp>(redOp) && redOp->hasAttr(kReductionAxesStr)) {
       SmallVector<bool, 8> redFlags(false);
       SmallVector<bool, 8> sizeOneFlags(false);
       auto curOp = redOp;
       while (curOp) {
         if (isa<affine::AffineForOp>(curOp)) {
           bool isSizeOne = false;
           if (auto forOp = dyn_cast<affine::AffineForOp>(curOp)) {
             auto maybeLb = forOp.getConstantLowerBound();
             auto maybeUb = forOp.getConstantUpperBound();
             if (maybeUb - maybeLb == 1) {
               isSizeOne = true;
             }
           }
           if (curOp->hasAttr("reduceLoop")) {
             redFlags.push_back(true);       
           } else {
             redFlags.push_back(false);
           }
           sizeOneFlags.push_back(isSizeOne);
         }
         curOp = curOp->getParentOp();
       }
       std::reverse(redFlags.begin(), redFlags.end());
       std::reverse(sizeOneFlags.begin(), sizeOneFlags.end());
 
       // re-set reduction_axes properly
       SmallVector<mlir::Attribute> intAttrs;
       for (size_t i = 0; i < redFlags.size(); i++) {
         if (redFlags[i]) {
           auto intAttr = builder.getIntegerAttr(builder.getIndexType(), i);
           intAttrs.push_back(intAttr);
         }
       }
       ArrayAttr axesAttr = builder.getArrayAttr(intAttrs);
       redOp->setAttr(kReductionAxesStr, axesAttr);
       
       // Determine reduction direction
       ReduceDirection reduceDirection = ReduceDirection::UNKNOWN;
 
       // 规则：若每一层循环不是规约就是尺寸为1，则视作 ALL
       bool allEffectiveReduce = !redFlags.empty();
       for (size_t i = 0; i < redFlags.size(); ++i) {
         if (!(redFlags[i] || sizeOneFlags[i])) {
           allEffectiveReduce = false;
           break;
         }
       }
 
       if (allEffectiveReduce) {
         reduceDirection = ReduceDirection::ALL;
       } else if (!redFlags.empty() && redFlags.back()) {
         // 否则若最内层为规约则视为 X
         reduceDirection = ReduceDirection::X;
       } else {
         // 其余存在规约但不满足上述条件时归为 Y
         bool anyReduce = llvm::any_of(redFlags, [](bool v) { return v; });
         if (anyReduce) {
           reduceDirection = ReduceDirection::Y;
         }
       }
       
       auto strAttr = builder.getStringAttr(reduceDirectionMap.at(reduceDirection));
       redOp->setAttr(kReductionTypeStr, strAttr);
       GpuScheduleTool::getInstance().setReduceDirection((size_t)reduceDirection);
     }
   });
 }
 
 struct MatchAndMarkReductionOps : public impl::MatchAndMarkReductionOpsBase<MatchAndMarkReductionOps> {
   MatchAndMarkReductionOps() = default;
   explicit MatchAndMarkReductionOps(const std::string dialect) { this->dialect = dialect; }
   void runOnOperation() override {
     Operation *funcOp = getOperation();
 
     if (!(funcOp->hasAttr(kOperatorTypeStr) &&
           dyn_cast<StringAttr>(funcOp->getAttr(kOperatorTypeStr)) == kReduceStr)) {
       return;
     }
     if (this->dialect == "linalg") {
       MatchAndMarkRedOpInLinalg(funcOp);
     } else if (this->dialect == "affine") {
       MatchAndMarkRedOpInAffine(funcOp);
     } else {
       std::string errorMsg = "MatchAndMarkReductionOps got a unknown dialect = " + this->dialect + ", pass failed.";
       funcOp->emitError(errorMsg);
     }
   }
 };
 
 }  // namespace
 }  // namespace linalg
 }  // namespace mlir
 
 std::unique_ptr<mlir::OperationPass<mlir::func::FuncOp>> mlir::createMatchAndMarkReductionOpsPass() {
   return std::make_unique<linalg::MatchAndMarkReductionOps>();
 }
 
 std::unique_ptr<mlir::OperationPass<mlir::func::FuncOp>> mlir::createMatchAndMarkReductionOpsPass(std::string dialect) {
   return std::make_unique<linalg::MatchAndMarkReductionOps>(dialect);
 }