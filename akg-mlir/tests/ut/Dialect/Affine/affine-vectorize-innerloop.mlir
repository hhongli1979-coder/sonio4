// RUN: akg-opt %s --arith-only-elementwise-tensorize | FileCheck %s

// CHECK-LABEL: func.func @Fused_Add_fusion_14801536921559377402(%arg0: tensor<1x3072xbf16>) -> tensor<1x3072xbf16> attributes {OperatorType = "Broadcast", compute_capability = "", hacc.function_kind = #hacc.function_kind<HOST>, mindspore_kernel, process = "aicore"} {
// CHECK-NEXT:   %cst = arith.constant 1.880160e+14 : bf16
// CHECK-NEXT:   %0 = bufferization.to_memref %arg0 : memref<1x3072xbf16>
// CHECK-NEXT:   %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x3072xbf16>
// CHECK-NEXT:   %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<1x3072xbf16>
// CHECK-NEXT:   affine.for %arg1 = 0 to 1 {
// CHECK-NEXT:     %subview = memref.subview %alloc[0, 0] [1, 3072] [1, 1] : memref<1x3072xbf16> to memref<3072xbf16>
// CHECK-NEXT:     %cst_1 = arith.constant dense<1.880160e+14> : tensor<3072xbf16>
// CHECK-NEXT:     %2 = bufferization.to_memref %cst_1 : memref<3072xbf16>
// CHECK-NEXT:     memref.copy %2, %subview : memref<3072xbf16> to memref<3072xbf16>
// CHECK-NEXT:     %subview_2 = memref.subview %alloc[0, 0] [1, 3072] [1, 1] : memref<1x3072xbf16> to memref<3072xbf16>
// CHECK-NEXT:     %3 = bufferization.to_tensor %subview_2 : memref<3072xbf16>
// CHECK-NEXT:     %subview_3 = memref.subview %0[0, 0] [1, 3072] [1, 1] : memref<1x3072xbf16> to memref<3072xbf16>
// CHECK-NEXT:     %4 = bufferization.to_tensor %subview_3 : memref<3072xbf16>
// CHECK-NEXT:     %5 = arith.addf %3, %4 : tensor<3072xbf16>
// CHECK-NEXT:     %subview_4 = memref.subview %alloc_0[0, 0] [1, 3072] [1, 1] : memref<1x3072xbf16> to memref<3072xbf16>
// CHECK-NEXT:     %6 = bufferization.to_memref %5 : memref<3072xbf16>
// CHECK-NEXT:     memref.copy %6, %subview_4 : memref<3072xbf16> to memref<3072xbf16>
// CHECK-NEXT:   }
// CHECK-NEXT:   %1 = bufferization.to_tensor %alloc_0 : memref<1x3072xbf16>
// CHECK-NEXT:   return %1 : tensor<1x3072xbf16>
// CHECK-NEXT: }

func.func @Fused_Add_fusion_14801536921559377402(%arg0: tensor<1x3072xbf16>) -> tensor<1x3072xbf16> attributes {OperatorType = "Broadcast", compute_capability = "", hacc.function_kind = #hacc.function_kind<HOST>, mindspore_kernel, process = "aicore"} {
    %cst = arith.constant 1.880160e+14 : bf16
    %0 = bufferization.to_memref %arg0 : memref<1x3072xbf16>
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<1x3072xbf16>
    %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<1x3072xbf16>
    affine.for %arg1 = 0 to 1 {
        affine.for %arg2 = 0 to 3072 {
        affine.store %cst, %alloc[0, %arg2] : memref<1x3072xbf16>
        %2 = affine.load %alloc[%arg1, %arg2] : memref<1x3072xbf16>
        %3 = affine.load %0[%arg1, %arg2] : memref<1x3072xbf16>
        %4 = arith.addf %2, %3 : bf16
        affine.store %4, %alloc_0[%arg1, %arg2] : memref<1x3072xbf16>
        }
    }
    %1 = bufferization.to_tensor %alloc_0 : memref<1x3072xbf16>
    return %1 : tensor<1x3072xbf16>
}


// ---------------------

// CHECK-LABEL: func.func @Fused_BiasAdd_10033593016906428850(%arg0: tensor<28x3072xbf16>, %arg1: tensor<3072xbf16>) -> tensor<28x3072xbf16> attributes {OperatorType = "Broadcast", compute_capability = "", hacc.function_kind = #hacc.function_kind<HOST>, mindspore_kernel, process = "aicore"} {
// CHECK-NEXT:   %0 = bufferization.to_memref %arg0 : memref<28x3072xbf16>
// CHECK-NEXT:   %1 = bufferization.to_memref %arg1 : memref<3072xbf16>
// CHECK-NEXT:   %alloc = memref.alloc() {alignment = 64 : i64} : memref<28x3072xbf16>
// CHECK-NEXT:   %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<28x3072xbf16>
// CHECK-NEXT:   affine.for %arg2 = 0 to 28 {
// CHECK-NEXT:     %subview = memref.subview %1[0] [3072] [1] : memref<3072xbf16> to memref<3072xbf16>
// CHECK-NEXT:     %3 = bufferization.to_tensor %subview : memref<3072xbf16>
// CHECK-NEXT:     %subview_1 = memref.subview %alloc[%arg2, 0] [1, 3072] [1, 1] : memref<28x3072xbf16> to memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     %4 = bufferization.to_memref %3 : memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     memref.copy %4, %subview_1 : memref<3072xbf16, strided<[1], offset: ?>> to memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     %subview_2 = memref.subview %0[%arg2, 0] [1, 3072] [1, 1] : memref<28x3072xbf16> to memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     %5 = bufferization.to_tensor %subview_2 : memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     %subview_3 = memref.subview %alloc[%arg2, 0] [1, 3072] [1, 1] : memref<28x3072xbf16> to memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     %6 = bufferization.to_tensor %subview_3 : memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     %7 = arith.addf %5, %6 : tensor<3072xbf16>
// CHECK-NEXT:     %subview_4 = memref.subview %alloc_0[%arg2, 0] [1, 3072] [1, 1] : memref<28x3072xbf16> to memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     %8 = bufferization.to_memref %7 : memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:     memref.copy %8, %subview_4 : memref<3072xbf16, strided<[1], offset: ?>> to memref<3072xbf16, strided<[1], offset: ?>>
// CHECK-NEXT:   }
// CHECK-NEXT:   %2 = bufferization.to_tensor %alloc_0 : memref<28x3072xbf16>
// CHECK-NEXT:   return %2 : tensor<28x3072xbf16>
// CHECK-NEXT: }

func.func @Fused_BiasAdd_10033593016906428850(%arg0: tensor<28x3072xbf16>, %arg1: tensor<3072xbf16>) -> tensor<28x3072xbf16> attributes {OperatorType = "Broadcast", compute_capability = "", hacc.function_kind = #hacc.function_kind<HOST>, mindspore_kernel, process = "aicore"} {
    %0 = bufferization.to_memref %arg0 : memref<28x3072xbf16>
    %1 = bufferization.to_memref %arg1 : memref<3072xbf16>
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<28x3072xbf16>
    %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<28x3072xbf16>
    affine.for %arg2 = 0 to 28 {
        affine.for %arg3 = 0 to 3072 {
        %3 = affine.load %1[%arg3] : memref<3072xbf16>
        affine.store %3, %alloc[%arg2, %arg3] : memref<28x3072xbf16>
        %4 = affine.load %0[%arg2, %arg3] : memref<28x3072xbf16>
        %5 = affine.load %alloc[%arg2, %arg3] : memref<28x3072xbf16>
        %6 = arith.addf %4, %5 : bf16
        affine.store %6, %alloc_0[%arg2, %arg3] : memref<28x3072xbf16>
        }
    }
    %2 = bufferization.to_tensor %alloc_0 : memref<28x3072xbf16>
    return %2 : tensor<28x3072xbf16>
}