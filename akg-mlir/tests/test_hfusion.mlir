#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0) -> (d0 + 512)>
#map2 = affine_map<(d0, d1) -> (0)>
#map3 = affine_map<(d0, d1) -> (d0)>
#map4 = affine_map<(d0, d1) -> (d1)>
module attributes {} {
  func.func @Fused_Sub_Add_0_get_tiling_struct_size_function() -> i64 attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
    %c0_i64 = arith.constant 0 : i64
    return %c0_i64 : i64
  }
  func.func @Fused_Sub_Add_get_tiling_struct_size_function() -> i64 attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<get_tiling_struct_size_function>} {
    %0 = call @Fused_Sub_Add_0_get_tiling_struct_size_function() : () -> i64
    return %0 : i64
  }
  func.func @Fused_Sub_Add_0_0(%arg0: tensor<1x1666x1024xf32> {hacc.arg_type = #hacc.arg_type<input>, hacc.input_idx = #hacc.input_idx<0>}, %arg1: tensor<1x1666x1024xf32> {hacc.arg_type = #hacc.arg_type<input>, hacc.input_idx = #hacc.input_idx<1>}, %arg2: tensor<1x1666x1024xf32> {hacc.arg_type = #hacc.arg_type<input>, hacc.input_idx = #hacc.input_idx<2>}, %out: tensor<1x1666x1024xf32> {hacc.arg_type = #hacc.arg_type<output>, hacc.output_idx = #hacc.output_idx<0>}) -> tensor<1x1666x1024xf32> attributes {enable_auto_mark_buffer_size, hacc.block_dim = 40 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.get_tiling_struct_size_function = #hacc.get_tiling_struct_size_function<@Fused_Sub_Add_get_tiling_struct_size_function>, hfusion.fusion_kind = #hfusion.fusion_kind<PURE_ELEMWISE>} {
    %0 = tensor.empty() : tensor<1x1666x1024xf32>
    %1 = tensor.empty() : tensor<1x1666x1024xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1_0 = arith.constant 1 : index
    %out1 = scf.for %arg3 = %c0 to %c1 step %c1_0 iter_args(%loop1 = %out) -> (tensor<1x1666x1024xf32>) {
      %c0_1 = arith.constant 0 : index
      %c1666 = arith.constant 1666 : index
      %c1_2 = arith.constant 1 : index
      %out2 = scf.for %arg4 = %c0_1 to %c1666 step %c1_2 iter_args(%loop2 = %loop1) -> (tensor<1x1666x1024xf32>) {
        %c0_3 = arith.constant 0 : index
        %c1024 = arith.constant 1024 : index
        %c512 = arith.constant 512 : index
        %out3 = scf.for %arg5 = %c0_3 to %c1024 step %c512 iter_args(%loop3 = %loop2) -> (tensor<1x1666x1024xf32>) {
          %c512_4 = arith.constant 512 : index
          %2 = arith.addi %arg5, %c512_4 : index
          %c512_5 = arith.constant 512 : index
          %out4 = scf.for %arg6 = %arg5 to %2 step %c512_5 iter_args(%loop4 = %loop3) -> (tensor<1x1666x1024xf32>) {
            %extracted_slice = tensor.extract_slice %arg0[0, %arg4, %arg6] [1, 1, 512] [1, 1, 1] : tensor<1x1666x1024xf32> to tensor<512xf32>
            %tmp = tensor.extract_slice %0[0, %arg4, %arg6] [1, 1, 512] [1, 1, 1] : tensor<1x1666x1024xf32> to tensor<512xf32>
            %i0 = hfusion.load {__intermediate_producer__} ins(%extracted_slice : tensor<512xf32>) outs(%tmp : tensor<512xf32>) -> tensor<512xf32>
            %extracted_slice_9 = tensor.extract_slice %arg1[0, %arg4, %arg6] [1, 1, 512] [1, 1, 1] : tensor<1x1666x1024xf32> to tensor<512xf32>
            %i1 = hfusion.load {__intermediate_producer__} ins(%extracted_slice_9 : tensor<512xf32>) outs(%tmp : tensor<512xf32>) -> tensor<512xf32>
            %extracted_slice_14 = tensor.extract_slice %arg2[0, %arg4, %arg6] [1, 1, 512] [1, 1, 1] : tensor<1x1666x1024xf32> to tensor<512xf32>
            %i2 = hfusion.load {__intermediate_producer__} ins(%extracted_slice_14 : tensor<512xf32>) outs(%tmp : tensor<512xf32>) -> tensor<512xf32>
            %extract_slice_out = tensor.extract_slice %loop4[0, %arg4, %arg6] [1, 1, 512] [1, 1, 1] : tensor<1x1666x1024xf32> to tensor<512xf32>
            annotation.mark %i0 {buffer_size_in_byte = 32736 : i64} : tensor<512xf32>
            annotation.mark %i1 {buffer_size_in_byte = 32736 : i64} : tensor<512xf32>
            %3 = linalg.elemwise_binary {__intermediate_producer__, fun = #linalg.binary_fn<sub>} ins(%i0, %i1 : tensor<512xf32>, tensor<512xf32>) outs(%tmp : tensor<512xf32>) -> tensor<512xf32>
            annotation.mark %i2 {buffer_size_in_byte = 32736 : i64} : tensor<512xf32>
            annotation.mark %3 {buffer_size_in_byte = 32736 : i64} : tensor<512xf32>
            %4 = linalg.elemwise_binary {__intermediate_producer__, fun = #linalg.binary_fn<sub>} ins(%3, %i2 : tensor<512xf32>, tensor<512xf32>) outs(%tmp : tensor<512xf32>) -> tensor<512xf32>
            annotation.mark %4 {buffer_size_in_byte = 32736 : i64} : tensor<512xf32>
            %store = hfusion.store {hfusion.return_operand_num = 0 : i64} ins(%4 : tensor<512xf32>) outs(%extract_slice_out : tensor<512xf32>) -> tensor<512xf32>
            %inserted_slice_15 = tensor.insert_slice %store into %loop4[0, %arg4, %arg6] [1, 1, 512] [1, 1, 1] : tensor<512xf32> into tensor<1x1666x1024xf32>
            scf.yield %inserted_slice_15 : tensor<1x1666x1024xf32>
          }
          scf.yield %out4 : tensor<1x1666x1024xf32>
        }
        scf.yield %out3 : tensor<1x1666x1024xf32>
      }
      scf.yield %out2 : tensor<1x1666x1024xf32>
    }
    return %out1 : tensor<1x1666x1024xf32>
  }
  func.func @Fused_Sub_Add(%arg0: tensor<1x1666x1024xf32>, %arg1: tensor<1x1666x1024xf32>, %arg2: tensor<1x1666x1024xf32>, %arg3: tensor<1x1666x1024xf32> {hacc.arg_type = #hacc.arg_type<output>, hacc.output_idx = #hacc.output_idx<0>}) -> tensor<1x1666x1024xf32> attributes {OperatorType = "Elementwise", compute_capability = "", hacc.function_kind = #hacc.function_kind<HOST>, hfusion.fusion_kind = #hfusion.fusion_kind<PURE_ELEMWISE>, mindspore_kernel, process = "aicore"} {
    %0 = call @Fused_Sub_Add_0_0(%arg2, %arg1, %arg0, %arg3) : (tensor<1x1666x1024xf32>, tensor<1x1666x1024xf32>, tensor<1x1666x1024xf32>, tensor<1x1666x1024xf32>) -> tensor<1x1666x1024xf32>
    return %0 : tensor<1x1666x1024xf32>
  }
}

