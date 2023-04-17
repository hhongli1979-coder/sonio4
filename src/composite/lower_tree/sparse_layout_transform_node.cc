/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include "composite/lower_tree/sparse_layout_transform_node.h"
namespace akg {
namespace lower {
void SparseLayoutTransformLowerNode::Lower(StageType to){
  // 1. Run child.
  std::vector<LowerData> datas;
  std::vector<Stmt> stmts;
  for (size_t i = 0; i < children_.size(); ++i){
    Stmt stmt;
    LowerData data;
    if(compiled_cache_[i] == i){
      auto &child = children_[i];
      child->Run(StageType::Poly);
      data = child->Data();
      stmt = Downcast<Stmt>(child->Node());
    }else{
      stmt = Stmt(stmts[compiled_cache_[i]]);
      data = LowerDataNode::make();
      data->args = datas[compiled_cache_[i]]->args;
    }

    datas.push_back(data);
    stmts.push_back(stmt);
  }
  // 2. Merge datas and block stmts.
  Merge(datas, stmts);

  // 3. Run to.
  Postprocess(to);
}


BaseLowerNodePtr CreateSparseLayoutTransformLowerNode(const std::string &target, bool,
                                                const Map<std::string, NodeRef> &construct_infos){
  CHECK(construct_infos.find("kernel_name") != construct_infos.end());
  CHECK(construct_infos.find("input_tensor_names") != construct_infos.end());
  CHECK(construct_infos.find("output_tensor_names") != construct_infos.end());
  CHECK(construct_infos.find("input_tensor_shapes") != construct_infos.end());
  CHECK(construct_infos.find("output_tensor_shapes") != construct_infos.end());
  CHECK(construct_infos.find("input_tensor_types") != construct_infos.end());
  CHECK(construct_infos.find("output_tensor_types") != construct_infos.end());
  CHECK(construct_infos.find("all_redirect_paths") != construct_infos.end());
  CHECK(construct_infos.find("tensors_rebinding_map") != construct_infos.end());
  CHECK(construct_infos.find("origin_tensor_names") != construct_infos.end());

  // std::cout << "start" << std::endl;
  
  std::vector<std::string> input_tensor_names;
  auto input_names_array = Downcast<Array<NodeRef>>(construct_infos["input_tensor_names"]);
  for(size_t i=0; i<input_names_array.size(); ++i){
      input_tensor_names.emplace_back(input_names_array[i].as<StringImm>()->value);
  }

  // std::cout << "input_tensor_names" << std::endl;

  std::vector<std::string> output_tensor_names;
  auto output_names_array = Downcast<Array<NodeRef>>(construct_infos["output_tensor_names"]);
  for(size_t i=0; i<output_names_array.size(); ++i){
      output_tensor_names.push_back(output_names_array[i].as<StringImm>()->value);
  }

  // std::cout << "output_tensor_names" << std::endl;

  auto kernel_name = construct_infos["kernel_name"].as<StringImm>()->value;
  // std::cout << "kernel_name" << std::endl;

  auto input_tensor_shapes_tmp = Downcast<Array<NodeRef>>(construct_infos["input_tensor_shapes"]);
  Array<Array<Expr>> input_tensor_shapes;
  for(auto &shape_tmp: input_tensor_shapes_tmp){
    // std::cout << ""
    auto shape = Downcast<Array<NodeRef>>(shape_tmp);
    Array<Expr> shape_target;
    for(auto &d: shape){
      shape_target.push_back(Downcast<Expr>(d));
    }
    input_tensor_shapes.push_back(shape_target);
  }

  // std::cout << "input_tensor_shapes" << std::endl;

  auto output_tensor_shapes_tmp = Downcast<Array<NodeRef>>(construct_infos["output_tensor_shapes"]);
  Array<Array<Expr>> output_tensor_shapes;
  for(auto &shape_tmp: output_tensor_shapes_tmp){
    auto shape = Downcast<Array<NodeRef>>(shape_tmp);
    Array<Expr> shape_target;
    for(auto &d: shape){
      shape_target.push_back(Downcast<Expr>(d));
    }
    output_tensor_shapes.push_back(shape_target);
  }

  // std::cout << "output_tensor_shapes" << std::endl;

  std::vector<std::string> input_tensor_types;
  auto input_types_array = Downcast<Array<NodeRef>>(construct_infos["input_tensor_types"]);
  for(size_t i=0; i<input_types_array.size(); ++i){
    input_tensor_types.emplace_back(input_types_array[i].as<StringImm>()->value);
  }

  // std::cout << "input_tensor_names" << std::endl;

  std::vector<std::string> output_tensor_types;
  auto output_types_array = Downcast<Array<NodeRef>>(construct_infos["output_tensor_types"]);
  for(size_t i=0; i<output_types_array.size(); ++i){
    output_tensor_types.push_back(output_types_array[i].as<StringImm>()->value);
  }
  
  std::vector<std::unordered_map<std::string, std::vector<std::string>>> all_redirect_paths;
  auto all_redirect_paths_tmp = Downcast<Array<NodeRef>>(construct_infos["all_redirect_paths"]);
  for(auto &redirect_paths_tmp: all_redirect_paths_tmp){
    std::unordered_map<std::string, std::vector<std::string>> redirect_paths_target;
    auto redirect_paths_map = Downcast<Map<std::string, NodeRef>>(redirect_paths_tmp);
    for(auto &[tensor_name, path]: redirect_paths_map){
      std::vector<std::string> path_target;
      auto path_tmp = Downcast<Array<NodeRef>>(path);
      for(auto n: path_tmp){
        path_target.emplace_back(n.as<StringImm>()->value);
      }
      redirect_paths_target[tensor_name] = path_target;
    }
    all_redirect_paths.emplace_back(redirect_paths_target);
  }

  // std::cout << "all_redirect_paths_heihei" << std::endl;

  std::unordered_map<std::string, std::string> tensors_rebinding_map;
  auto tensors_rebinding_map_tmp = Downcast<Map<std::string, NodeRef>>(construct_infos["tensors_rebinding_map"]);
  for(auto &[k, v]: tensors_rebinding_map_tmp){
    tensors_rebinding_map[k] = v.as<StringImm>()->value;
  }

  std::vector<std::vector<std::string>> all_origin_tensor_names;
  auto all_origin_tensor_names_tmp = Downcast<Array<NodeRef>>(construct_infos["origin_tensor_names"]);
  for(auto &origin_tensor_names_tmp: all_origin_tensor_names_tmp){
    std::vector<std::string> origin_tensor_names;
    for(auto &tensor_name: Downcast<Array<NodeRef>>(origin_tensor_names_tmp)){
      origin_tensor_names.emplace_back(tensor_name.as<StringImm>()->value);
    }
    all_origin_tensor_names.emplace_back(origin_tensor_names);
  }

  std::vector<size_t> compile_cache;
  auto compile_cache_tmp = Downcast<Array<NodeRef>>(construct_infos["compile_cache"]);
  for(auto &x: compile_cache_tmp){
    compile_cache.push_back(static_cast<size_t>(x.as<IntImm>()->value));
  }

  // std::cout << "tensors_rebinding_map" << std::endl;
  return std::make_shared<SparseLayoutTransformLowerNode>(target, kernel_name, input_tensor_names, output_tensor_names, input_tensor_shapes, output_tensor_shapes, input_tensor_types, output_tensor_types, tensors_rebinding_map, all_redirect_paths, all_origin_tensor_names, compile_cache);
}

std::unordered_map<std::string, std::string> SparseLayoutTransformLowerNode::MapTensorNames(const std::vector<LowerData> &datas){
  std::unordered_map<std::string, std::string> tensor_names_map;
  for(size_t i=0; i<datas.size(); ++i){
    assert(datas[i]->args.size() == origin_tensor_names_[i].size());
    for(size_t j=0; j<origin_tensor_names_[i].size(); ++j){
      size_t cache_index = compiled_cache_[i];
      auto new_tensor_name = (datas[cache_index]->args[j].as<TensorNode>())->op->name;
      tensor_names_map[origin_tensor_names_[i][j]] = new_tensor_name;
    }
  }
  // std::cout << "tensor_names_map: >>>>>>>>>>>>>" << std::endl;
  // for(auto &[key, value]: tensor_names_map){
  //   std::cout << "{" << key << "-> " << value << "}" << std::endl;
  // }
  return tensor_names_map;
}
REG_NODE_CREATOR(kCuda, "SparseLayoutTransform", CreateSparseLayoutTransformLowerNode);
REG_NODE_CREATOR(kCce, "SparseLayoutTransform", CreateSparseLayoutTransformLowerNode);
} // namespace lower
} // namespace akg
