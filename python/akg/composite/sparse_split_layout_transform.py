def sparse_layout_transform_split(desc_d):
  all_input_shapes = []
  all_output_shapes = []
  for op in desc_d['op_desc']:
    if op['name'] not in ['BatchMatMul', 'MatMul']:
      continue
    input_shapes = []
    for tensor in op['input_desc']:
      input_shapes.append(tensor[0]['shape'])
    all_input_shapes.append(input_shapes)
    
    output_shapes = []
    for tensor in op['output_desc']:
      output_shapes.append(tensor['shape'])
    all_output_shapes.append(output_shapes)
  
  compile_cache = [-1] * len(all_input_shapes)
  for i in range(len(all_input_shapes)):
    j = 0
    while j < i:
      if compile_cache[j] != j:
        j += 1
        continue
      if(all_input_shapes[j] == all_input_shapes[i] and all_output_shapes[j] == all_output_shapes[i]):
        break
      j += 1
    compile_cache[i] = j
  return compile_cache