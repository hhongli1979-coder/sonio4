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
#ifndef AKG_SRC_COMPOSITE_LOWER_TREE_LAYOUT_TRANSFORMER_H_
#define AKG_SRC_COMPOSITE_LOWER_TREE_LAYOUT_TRANSFORMER_H_
#include <vector>
#include <unordered_map>
#include "../third_party/incubator-tvm/include/tvm/expr.h"
#include  "../third_party/incubator-tvm/include/tvm/buffer.h"
#include "composite/lower_tree/multichild_node.h"
#include "composite/utils/util.h"
#include "../third_party/incubator-tvm/include/tvm/ir.h"

namespace akg{
namespace ir{
enum Direction : int{
  Forward = 0,
  Backward = 1
};
enum LayoutOpType : int{
  Slice = 0,
  InplaceAssign = 1,
  InverseSlice = 2,
  Reshape = 3,
  Im2Col = 4,
  Transpose = 5,
  BroadcastTo = 6,
  Reorder = 7,
  Pad = 8
};

class LayoutTransformer : public IRMutator {
 public:
  LayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    :target_tensor_name_(target_tensor_name), op_json_(layout_transform_op_json), redirect_input_(false), redirect_output_(false), change_provide_(false), change_call_(false) {
    Parse(op_json_);
  }
  ~LayoutTransformer() = default;
  virtual std::tuple<Stmt, LowerData> Run(const Stmt &s, const LowerData& data){
    data_ = data;
    auto stmt = this->Mutate(s);
    return std::make_tuple(stmt, data_);
  }
  virtual Stmt Mutate_(const Provide *op, const Stmt &s) override;
  virtual Expr Mutate_(const Call *op, const Expr &e) override;
  virtual Stmt Mutate_(const For *op, const Stmt &s) override;
 protected:
  void Parse(picojson::object &op_json);
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args);
  std::string target_tensor_name_;
  picojson::object op_json_;
  bool redirect_input_;
  bool redirect_output_;
  std::string op_name_;
  std::unordered_map<std::string, picojson::value> attrs_;
  Direction direction_;
  size_t target_index_;
  std::vector<size_t> input_shape_;
  std::vector<size_t> output_shape_;
  LowerData data_;
  bool change_provide_;
  bool change_call_;
};

class SliceBackwardLayoutTransformer : public LayoutTransformer{
 public:
  SliceBackwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
      redirect_input_ = true;
      redirect_output_ = false;
  }
  ~SliceBackwardLayoutTransformer() = default;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class SliceForwardLayoutTransformer : public LayoutTransformer{
 public:
  SliceForwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
      redirect_input_ = true;
      redirect_output_ = true;
  }
  ~SliceForwardLayoutTransformer() = default;
  Stmt Mutate_(const Provide *op, const Stmt &s) override;
  // Expr Mutate_(const Call *op, const Expr &e) override;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class InverseSliceForwardLayoutTransformer : public LayoutTransformer{
 public:
  enum StoreType : int{
    Overwrite = 0,
    NormalAdd = 1,
    AtomicAdd = 2
  };
  InverseSliceForwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = false;
    redirect_output_ = true;
    switch (attrs_["mode"].get<int64_t>())
    {
      case 0:
        store_type_ = StoreType::Overwrite;
        break;
      case 1:
        store_type_ = StoreType::NormalAdd;
        break;
      case 2:
        store_type_ = StoreType::AtomicAdd;
        break;
      default:
        std::cout << "Do not support store_type=" << attrs_["store_type"].get<int64_t>() << std::endl;
        exit(-1);
        break;
    }
  }
  Stmt Mutate_(const Provide *op, const Stmt &s) override;
  Stmt Mutate_(const For *op, const Stmt &s) override;
  Stmt Mutate_(const IfThenElse*op, const Stmt &s) override;
  // Stmt Mutate_(const Realize *op, const Stmt &s) override;
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) override;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
  StoreType store_type_;
  std::unordered_set<const Node*> add_and_store_blocks_;
  FunctionRef new_output_shared_mem_;
  FunctionRef origin_output_shared_mem_;
};

class ReshapeForwardLayoutTransformer : public LayoutTransformer{
 public:
  ReshapeForwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = true;
  }
  ~ReshapeForwardLayoutTransformer() = default;
  protected:
    virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class ReshapeBackwardLayoutTransformer : public LayoutTransformer{
 public:
  ReshapeBackwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = false;
  }
  ~ReshapeBackwardLayoutTransformer() = default;
  protected:
    virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class Im2ColBackwardLayoutTransformer : public LayoutTransformer{
 public:
  Im2ColBackwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
   : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = false;
  }
  ~Im2ColBackwardLayoutTransformer() = default;
  Expr Mutate_(const Call *op, const Expr &e) override;
  protected:
    virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class TransposeBackwardLayoutTransformer : public LayoutTransformer{
 public:
  TransposeBackwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
   : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = false;
  }
  ~TransposeBackwardLayoutTransformer() = default;
  protected:
    virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class TransposeForwardLayoutTransformer : public LayoutTransformer{
 public:
  TransposeForwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
   : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = true;
  }
  ~TransposeForwardLayoutTransformer() = default;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class BroadcastToBackwardLayoutTransformer : public LayoutTransformer{
 public:
  BroadcastToBackwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
   : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = false;
  }
  ~BroadcastToBackwardLayoutTransformer() = default;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

// Array<Expr> ReorderGenerateNewAddrIndex(const Array<Expr> &origin_args, LayoutTransformer* reorder_transformer);

class ReorderBackwardLayoutTransformer : public LayoutTransformer{
 public:
  // friend Array<Expr> ReorderGenerateNewAddrIndex(const Array<Expr> &origin_args, LayoutTransformer* reorder_transformer);
  ReorderBackwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = false;
  }
  ~ReorderBackwardLayoutTransformer() = default;
  Stmt Mutate_(const For *op, const Stmt &s) override;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class ReorderForwardLayoutTransformer : public LayoutTransformer{
 public:
  // friend Array<Expr> ReorderGenerateNewAddrIndex(const Array<Expr> &origin_args, LayoutTransformer* reorder_transformer);
  ReorderForwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = true;
  }
  ~ReorderForwardLayoutTransformer() = default;
  Stmt Mutate_(const For *op, const Stmt &s) override;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class PadBackwardLayoutTransformer : public LayoutTransformer{
 public :
  PadBackwardLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json)
    : LayoutTransformer(target_tensor_name, layout_transform_op_json){
    redirect_input_ = true;
    redirect_output_ = false;
  }
  ~PadBackwardLayoutTransformer() = default;
  Expr Mutate_(const Call *op, const Expr &e) override;
  Stmt Mutate_(const For *op, const Stmt &s) override;
 protected:
  virtual Array<Expr> GenerateNewAddrIndex(const Array<Expr> &origin_args) override;
};

class LayoutTransformerFactory{
 public:
  LayoutTransformerFactory(){
    layout_op_type_map_ = {
      {"Slice", LayoutOpType::Slice},
      {"InplaceAssign", LayoutOpType::InplaceAssign},
      {"InplaceAssignEx", LayoutOpType::InplaceAssign},
      // {"SparseBatchMatMulReduce", LayoutOpType::SparseBatchMatMulReduce},
      {"Reshape", LayoutOpType::Reshape},
      {"Im2Col", LayoutOpType::Im2Col},
      {"InverseSlice", LayoutOpType::InverseSlice},
      {"Transpose", LayoutOpType::Transpose},
      {"BroadcastTo", LayoutOpType::BroadcastTo},
      {"Reorder", LayoutOpType::Reorder},
      {"Pad", LayoutOpType::Pad}
    };
  }
  LayoutTransformer* GetLayoutTransformer(const std::string &target_tensor_name, picojson::object &layout_transform_op_json){
    Direction direction;
    if(layout_transform_op_json["direction"].get<std::string>() == "forward"){
      direction = Direction::Forward;
    }else if(layout_transform_op_json["direction"].get<std::string>() == "backward"){
      direction = Direction::Backward;
    }else{
      std::cout << "Fail to parse the direction of layout transform " << std::endl;
      exit(-1);
    }
    auto op_name = layout_transform_op_json["name"].get<std::string>();
    // std::cout << "GetLayoutTransformer(" << op_name << ") in " << (direction == Direction::Forward ? "forward" : "backward" ) << std::endl;
    switch (layout_op_type_map_[op_name])
    {
    case LayoutOpType::Slice:
      if(direction == Direction::Backward){
        return new SliceBackwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }else if(direction == Direction::Forward){
        return new SliceForwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    case LayoutOpType::InplaceAssign:
      return new LayoutTransformer(target_tensor_name, layout_transform_op_json);
    case LayoutOpType::InverseSlice:
      if(direction == Direction::Forward){
        return new InverseSliceForwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    case LayoutOpType::Reshape:
      if(direction == Direction::Forward){
        return new ReshapeForwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }else if(direction == Direction::Backward){
        return new ReshapeBackwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    case LayoutOpType::Transpose:
      if(direction == Direction::Backward){
        return new TransposeBackwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }else if(direction == Direction::Forward){
        return new TransposeForwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    case LayoutOpType::Im2Col:
      if(direction == Direction::Backward){
        return new Im2ColBackwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    case LayoutOpType::BroadcastTo:
      if(direction == Direction::Backward){
        return new BroadcastToBackwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    case LayoutOpType::Reorder:
      if(direction == Direction::Backward){
        return new ReorderBackwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }else if(direction == Direction::Forward){
        return new ReorderForwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    case LayoutOpType::Pad:
      if(direction == Direction::Backward){
        return new PadBackwardLayoutTransformer(target_tensor_name, layout_transform_op_json);
      }
    default:
      std::cout << "Not support " << op_name << " LayoutTransformer in " << (direction == Direction::Forward ? "forward" : "backward" )<< " direction" << std::endl;
      exit(-1);
      break;
    }
  }
 private:
  std::unordered_map<std::string, LayoutOpType> layout_op_type_map_;
};
} // namespace ir
} // namespace akg
#endif
