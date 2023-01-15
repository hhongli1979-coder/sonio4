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
#ifndef AKG_SRC_COMPOSITE_LOWER_TREE_LAYOUT_TRANSFORM_NODE_H_
#define AKG_SRC_COMPOSITE_LOWER_TREE_LAYOUT_TRANSFORM_NODE_H_
#include <vector>
#include <unordered_map>
#include "composite/lower_tree/multichild_node.h"
#include "../third_party/incubator-tvm/include/tvm/expr.h"
#include  "../third_party/incubator-tvm/include/tvm/buffer.h"

namespace akg {
namespace lower {
class LayoutTransformLowerNode : public MultiChildLowerNode {
 public:
  explicit LayoutTransformLowerNode(const std::string &target, 
                          const std::string &kernel_name,
                          const std::vector<std::string> &input_tensor_names, 
                          const std::vector<std::string> &output_tensor_names,
                          const Array<Array<Expr>> &input_tensor_shapes, 
                          const Array<Array<Expr>> &output_tensor_shapes,
                          const std::vector<std::string> &input_tensor_types,
                          const std::vector<std::string> &output_tensor_types,
                          const std::unordered_map<std::string, std::string> &tensors_rebinding_map,
                          const std::vector<std::unordered_map<std::string, std::vector<std::string>>> &all_redirect_paths,
                          const std::vector<std::vector<std::string>> &origin_tensor_names)
    : MultiChildLowerNode(target, Array<NodeRef>(), Array<NodeRef>()), kernel_name_(kernel_name), 
      input_tensor_names_(input_tensor_names), output_tensor_names_(output_tensor_names), 
      input_tensor_shapes_(input_tensor_shapes), output_tensor_shapes_(output_tensor_shapes),
      tensors_rebinding_map_(tensors_rebinding_map), all_redirect_paths_(all_redirect_paths),
      origin_tensor_names_(origin_tensor_names){
        entrance_stage_ = StageType::BeforeLowerFunc;
        name_ = __FUNCTION__;
        for(const auto &type: input_tensor_types){
          input_tensor_types_.push_back(type_mapping[type]);
        }
        for(const auto &type: output_tensor_types){
          output_tensor_types_.push_back(type_mapping[type]);
        }
  }
  ~LayoutTransformLowerNode() override = default;
 protected:
  std::string kernel_name_;
  std::vector<std::string> input_tensor_names_;
  std::vector<std::string> output_tensor_names_;
  std::vector<air::DataType> input_tensor_types_;
  std::vector<air::DataType> output_tensor_types_;
  Array<Array<Expr>> input_tensor_shapes_;
  Array<Array<Expr>> output_tensor_shapes_;
  Array<Tensor> arg_tensors_;
  Array<Buffer> arg_buffers_;
  Map<std::string, Tensor> name_to_tensor_;
  Map<std::string, Buffer> name_to_buffer_;
  std::unordered_map<std::string, std::string> tensors_rebinding_map_;
  std::vector<std::unordered_map<std::string, std::vector<std::string>>> all_redirect_paths_;
  // std::vector<std::string> origin_tensor_names_;
  std::vector<std::vector<std::string>> origin_tensor_names_;
  std::unordered_map<std::string, std::string> tensor_names_map_;
  virtual std::unordered_map<std::string, std::string> MapTensorNames(const std::vector<LowerData> &datas);
  virtual Stmt MergeStmts(const LowerData &data, std::vector<Stmt> &block_irs) override;
  virtual void Lower(StageType to) override;
  virtual LowerData MergeDatas(const std::vector<LowerData> &datas, const std::set<size_t> &specified) override;
  Stmt ParallelFusion(const LowerData &data, std::vector<Stmt> &stmts);
  Stmt RedirectTensorAddress(Stmt stmt, std::unordered_map<std::string, std::vector<std::string>> &redirect_paths);
  std::vector<Stmt> ModifyChildrenStmts(const std::vector<Stmt> &stmts);
  // int GetStoreType(picojson::object &op_json);
};
} // namespace lower
} // namespace akg
#endif