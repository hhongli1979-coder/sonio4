// RUN: akg-opt %s --akg-affine-loop-tile="use-auto-tiling=true" -allow-unregistered-dialect | FileCheck %s --check-prefix=CHECK-ASCEND-AUTO

// 检查：自动切分会在外层生成 tile 循环，步长由 solver 决定。
// CHECK-ASCEND-AUTO-LABEL: func.func @tiling_only_innermost
// CHECK-ASCEND-AUTO: affine.for %[[I_TILE:.*]] = 0 to 256 step 32 {
// CHECK-ASCEND-AUTO:   affine.for %[[J_TILE:.*]] = 0 to 4000 step 32 {
// CHECK-ASCEND-AUTO:     affine.for %[[I_INNER:.*]] = #map(%[[I_TILE]]) to {{(min )?}}#map1(%[[I_TILE]]) {
// CHECK-ASCEND-AUTO:       affine.for %[[J_INNER:.*]] = #map(%[[J_TILE]]) to {{(min )?}}#map1(%[[J_TILE]]) {
// CHECK-ASCEND-AUTO:         affine.load %arg0[%[[I_INNER]], %[[J_INNER]]]
// CHECK-ASCEND-AUTO:       }
// CHECK-ASCEND-AUTO:     }
// CHECK-ASCEND-AUTO:   }
// CHECK-ASCEND-AUTO: }

func.func @tiling_only_innermost(%A: memref<256x256xf32>, %B: memref<256x256xf32>)
    attributes {process = "aicore", OperatorType = "Elementwise"} {
  affine.for %i = 0 to 256 {
    affine.for %j = 0 to 4000 {
      %val = affine.load %A[%i, %j] : memref<256x256xf32>
      affine.store %val, %B[%i, %j] : memref<256x256xf32>
    }
  }
  return
}

