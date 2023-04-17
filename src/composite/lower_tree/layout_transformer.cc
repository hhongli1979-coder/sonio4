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
#include "composite/lower_tree/layout_transformer.h"
namespace akg{
namespace ir{
void LayoutTransformer::Parse(picojson::object &op_json){
  if(op_json["direction"].get<std::string>() == "forward"){
    direction_ = Direction::Forward;
  }else if(op_json["direction"].get<std::string>() == "backward"){
    direction_ = Direction::Backward;
  }else{
    // std::cout << "Fail to parse the direction of layout transform " << std::endl;
    exit(-1);
  }
  // std::cout << "get direction" << std::endl;

  if(op_json.find("index") == op_json.end()){
    target_index_ = 0;
  }else{
    target_index_ = static_cast<size_t>(op_json["index"].get<int64_t>());
  }

  // std::cout << "get index" << std::endl;

  op_name_ = op_json["name"].get<std::string>();
  // std::cout << ">>>>>>>>>>> get op_name " << op_name_ <<  std::endl;
  if(!op_json["attr"].is<picojson::null>()){
    auto attrs_list = op_json["attr"].get<picojson::array>();
    for(size_t i=0; i<attrs_list.size(); ++i){
      auto name = attrs_list[i].get<picojson::object>()["name"];
      auto value = attrs_list[i].get<picojson::object>()["value"];
      attrs_[name.get<std::string>()] = value;
    }
  }
  // std::cout << "get attrs" << std::endl;

  auto input_desc = op_json["input_desc"].get<picojson::array>();
  auto input_tensor_desc = input_desc[target_index_].get<picojson::array>()[0].get<picojson::object>();
  auto input_shape = input_tensor_desc["shape"].get<picojson::array>();
  for(size_t i=0; i<input_shape.size(); ++i){
    input_shape_.push_back(static_cast<size_t>(input_shape[i].get<int64_t>()));
  }

  // std::cout << "get input_desc" << std::endl;

  auto output_desc = op_json["output_desc"].get<picojson::array>();
  auto output_tensor_desc = output_desc[0].get<picojson::object>();
  auto output_shape = output_tensor_desc["shape"].get<picojson::array>();
  for(size_t i=0; i<output_shape.size(); ++i){
    output_shape_.push_back(static_cast<size_t>(output_shape[i].get<int64_t>()));
  }
}

Stmt LayoutTransformer::Mutate_(const Provide *op, const Stmt &s){
  auto provide = IRMutator::Mutate_(op, s);
  if(!redirect_output_) 
    return provide;
  auto operation = op->func.as<OperationNode>();
  // auto call = op->value.as<Call>();
  if (operation == nullptr)
    return provide;
  std::string to_tensor_name = operation->name;
  // std::string from_tensor_name = call->name;
  // std::cout << "ProvideNode to_tensor_name=" << to_tensor_name << ", target=" << target_tensor_name_ << std::endl;
  if(to_tensor_name == target_tensor_name_){
    // std::cout << "matched: " << target_tensor_name_ << std::endl;
    Array<Expr> new_args = GenerateNewAddrIndex(op->args);
    auto new_provide = Provide::make(op->func, op->value_index, provide.as<Provide>()->value, new_args);
    change_provide_ = true;
    return new_provide;
  }
  return provide;
}

Expr LayoutTransformer::Mutate_(const Call *op, const Expr &e){
  auto call = IRMutator::Mutate_(op, e);
  if(!redirect_input_)
    return call;
  // std::cout << "call=" << op << std::endl;
  std::string from_tensor_name = op->name;
  // std::cout << "CallNode from_tensor_name=" << from_tensor_name << ", target=" << target_tensor_name_ << std::endl;
  if(from_tensor_name == target_tensor_name_){
    // std::cout << "matched: " << target_tensor_name_ << std::endl;
    Array<Expr> new_args = this->GenerateNewAddrIndex(op->args);
    // std::cout << "Get new_args" << std::endl;
    auto new_call = Call::make(op->type, op->name, new_args, op->call_type, op->func, op->value_index);
    change_call_ = true;
    // std::cout << "get new_call" << std::endl;
    return new_call; 
  }
  return call;
}

Stmt LayoutTransformer::Mutate_(const For *op, const Stmt &s){
  change_call_ = false;
  change_provide_ = false;
  auto new_body = this->Mutate(op->body);
  if(change_call_ || change_provide_){
    change_call_ = false;
    change_provide_ = false;
    return For::make(op->loop_var, op->min, op->extent, ForType::Serial, op->device_api, new_body);
  }
  return For::make(op->loop_var, op->min, op->extent, op->for_type, op->device_api, new_body);
}

Array<Expr> LayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    new_args.push_back(origin_args[i]);
  }
  // std::cout << "LayoutTransformer::GenerateNewAddrIndex" << std::endl;
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Array<Expr> SliceBackwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  auto begin = attrs_["begin"].get<picojson::array>();
  assert(begin.size() == origin_args.size());
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    new_args.push_back(Add::make(origin_args[i], IntImm::make(Int(32), static_cast<int32_t>(begin[i].get<int64_t>()))));
  }
  // std::cout << "SliceBackwardLayoutTransformer::GenerateNewAddrIndex" << std::endl;
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Stmt SliceForwardLayoutTransformer::Mutate_(const Provide *op, const Stmt &s){
  auto provide = IRMutator::Mutate_(op, s);
  if(!redirect_output_) 
    return provide;
  auto operation = op->func.as<OperationNode>();
  // auto call = op->value.as<Call>();
  if (operation == nullptr)
    return provide;
  std::string to_tensor_name = operation->name;
  // std::string from_tensor_name = call->name;
  // std::cout << "ProvideNode to_tensor_name=" << to_tensor_name << ", target=" << target_tensor_name_ << std::endl;
  if(to_tensor_name == target_tensor_name_){
    auto begin_tmp = attrs_["begin"].get<picojson::array>();
    std::vector<int32_t> begin(begin_tmp.size());
    std::transform(begin_tmp.begin(), begin_tmp.end(), begin.begin(),
      [](const picojson::value &x){return static_cast<int32_t>(x.get<int64_t>());});

    Array<Expr> new_args = GenerateNewAddrIndex(op->args);
    auto new_provide = Provide::make(op->func, op->value_index, provide.as<Provide>()->value, new_args);
    auto condition = UIntImm::make(Bool(1), 1);
    for(size_t i=0; i<begin.size(); ++i){
      // begin[i] <= arg[i] < output_shape_[i]
      condition = And::make(condition, 
                    And::make(GE::make(new_args[i], Expr(begin[i])),
                              LT::make(new_args[i], Expr(int32_t(output_shape_[i])))
                              )
                  );
    };
    auto if_then_else = IfThenElse::make(condition, new_provide);
    change_provide_ = true;
    return if_then_else;
  }
  return provide;
}

// Expr SliceForwardLayoutTransformer::Mutate_(const Call *op, const Expr &e){
//   auto call = IRMutator::Mutate_(op, e);
//   if(!redirect_input_)
//     return call;
//   // std::cout << "call=" << op << std::endl;
//   std::string from_tensor_name = op->name;
//   // std::cout << "CallNode from_tensor_name=" << from_tensor_name << ", target=" << target_tensor_name_ << std::endl;
//   if(from_tensor_name == target_tensor_name_){
//     auto begin_tmp = attrs_["begin"].get<picojson::array>();
//     std::vector<int32_t> begin(begin_tmp.size());
//     std::transform(begin_tmp.begin(), begin_tmp.end(), begin.begin(),
//       [](const picojson::value &x){return static_cast<int32_t>(x.get<int64_t>());});

//     Array<Expr> new_args = this->GenerateNewAddrIndex(op->args);
//     auto new_call = Call::make(op->type, op->name, new_args, op->call_type, op->func, op->value_index);
//     change_call_ = true;
//     auto condition = UIntImm::make(Bool(1), 1);
//     for(size_t i=0; i<begin.size(); ++i){
//       // begin[i] <= arg[i] < output_shape_[i]
//       condition = And::make(condition, 
//                     And::make(GE::make(new_args[i], Expr(begin[i])),
//                               LT::make(new_args[i], Expr(output_shape_[i]))
//                               )
//                   );
//     };
//     // auto if_then_else = IfThenElse::make(condition, new_call);
//     return if_then_else; 
//   }
//   return call;
// }

Array<Expr> SliceForwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  auto begin = attrs_["begin"].get<picojson::array>();
  assert(begin.size() == origin_args.size());
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    new_args.push_back(Sub::make(origin_args[i], IntImm::make(Int(32), static_cast<int32_t>(begin[i].get<int64_t>()))));
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Array<Expr> InverseSliceForwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  auto begin = attrs_["offset"].get<picojson::array>();
  assert(begin.size() == origin_args.size());
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    new_args.push_back(Add::make(origin_args[i], IntImm::make(Int(32), static_cast<int32_t>(begin[i].get<int64_t>()))));
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Stmt InverseSliceForwardLayoutTransformer::Mutate_(const Provide *op, const Stmt &s){
  auto provide_stmt = IRMutator::Mutate_(op, s);

  auto operation = op->func.as<OperationNode>();
  // auto call = op->value.as<Call>();
  if (operation == nullptr)
    return provide_stmt;
  std::string to_tensor_name = operation->name;
  // std::string from_tensor_name = call->name;
  // std::cout << "ProvideNode to_tensor_name=" << to_tensor_name << ", target=" << target_tensor_name_ << std::endl;
  if(to_tensor_name == target_tensor_name_){
    Array<Expr> new_args = GenerateNewAddrIndex(op->args);
    if(store_type_ == StoreType::Overwrite){
      auto new_provide = Provide::make(op->func, op->value_index, provide_stmt.as<Provide>()->value, new_args);
      return new_provide;
    }else if(store_type_ == StoreType::NormalAdd){
      // std::cout << dtype_ << std::endl;
      auto call_shared_memory = provide_stmt.as<Provide>()->value.as<Call>();
      origin_output_shared_mem_ = call_shared_memory->func;
      // std::cout<< call_shared_memory.type()<< std::endl;
      auto call_global_memory = Call::make(operation->output_dtype(0), to_tensor_name, new_args, Call::CallType::Halide, op->func, 0);

      new_output_shared_mem_ =
       PlaceholderOpNode::make(origin_output_shared_mem_.as<OperationNode>()->name + "_tmp", 
                              origin_output_shared_mem_.as<OperationNode>()->output_shape(0), 
                              origin_output_shared_mem_.as<OperationNode>()->output_dtype(0));
      auto global_to_shared = Provide::make(new_output_shared_mem_, call_shared_memory->value_index, call_global_memory, call_shared_memory->args);
      // std::cout << "global_to_shared: " << global_to_shared << std::endl;
      auto call_partial_shared_1 = provide_stmt.as<Provide>()->value;
      // std::cout << "call_partial_shared_1: " << call_partial_shared_1 << std::endl;
      auto call_partial_shared_2 = Call::make(call_shared_memory->type, "output_buffer_tmp", call_shared_memory->args, call_shared_memory->call_type, new_output_shared_mem_, 0);
      // std::cout << "call_partial_shared_2: " << call_partial_shared_2 << std::endl;
      auto add = Provide::make(new_output_shared_mem_, call_shared_memory->value_index, Add::make(call_partial_shared_1, call_partial_shared_2), call_shared_memory->args);
      // std::cout << "add: " << add << std::endl;
      auto shared_to_global = Provide::make(op->func, op->value_index, call_partial_shared_2, new_args);
      // std::cout << "shared_to_global: " << shared_to_global << std::endl;

      auto new_block = Block::make(global_to_shared, Block::make(add, shared_to_global));
      // std::cout << "new_block:>>>>>>>>>>>>>" << std::endl;
      // std::cout << new_block << std::endl;
      add_and_store_blocks_.insert(new_block.get());
      return new_block;
    }else if(store_type_ == StoreType::AtomicAdd){
      auto provide = Provide::make(op->func, op->value_index, provide_stmt.as<Provide>()->value, new_args);

      AtomicReturnData atomic_data;
      atomic_data.gm_write_stmt = provide;
      atomic_data.atomic_rhs = provide_stmt.as<Provide>()->value;
      atomic_data.output_tensor_data_type_info = operation->output_dtype(0);
      atomic_data.reduce_op = AKG_REDUCE_LIB_SPACE;
      atomic_data.reduce_op += "::SumOp";
      ConstructAtomicReturnFuncName(REDUCE_LIB_TYPE_ORIGIN, atomic_data.reduce_op, atomic_data.akg_atomic_api,
                              atomic_data.akg_atomic_template_arg);

      auto atomic_add = MakeAtomicStmt(atomic_data);
      auto attr = AttrStmt::make(Expr("INFO"), "reduceLibType", Expr(REDUCE_LIB_TYPE_ORIGIN), atomic_add);
      return attr;
    }
  }
  return provide_stmt;
}

Stmt InverseSliceForwardLayoutTransformer::Mutate_(const AttrStmt *op, const Stmt &s){
  auto attr_stmt = IRMutator::Mutate_(op, s);
  if(origin_output_shared_mem_.defined() &&
    op->node.same_as(origin_output_shared_mem_)){
      auto attr = attr_stmt.as<AttrStmt>();
      auto realize_stmt = attr->body;
      auto realize = realize_stmt.as<Realize>();
      if(realize == nullptr) return attr_stmt;

      auto new_realize = Realize::make(new_output_shared_mem_, realize->value_index, realize->type, realize->bounds, realize->condition, attr_stmt);
      auto new_attr_stmt = AttrStmt::make(new_output_shared_mem_, attr->attr_key, attr->value, new_realize);
      return new_attr_stmt;
  }
  return attr_stmt;
}

Stmt InverseSliceForwardLayoutTransformer::Mutate_(const For *op, const Stmt &s){
  auto new_body = this->Mutate(op->body);
  if(add_and_store_blocks_.count(new_body.get()) != 0){
    add_and_store_blocks_.erase(new_body.get());
    auto block = new_body.as<Block>();
    auto global_to_shared = block->first;
    auto add = block->rest.as<Block>()->first;
    auto shared_to_global = block->rest.as<Block>()->rest;

    auto global_to_shared_for = For::make(op->loop_var, op->min, op->extent, op->for_type, op->device_api, global_to_shared);
    auto add_for = For::make(op->loop_var, op->min, op->extent, ForType::Serial, op->device_api, add);
    auto shared_to_global_for = For::make(op->loop_var, op->min, op->extent, op->for_type, op->device_api, shared_to_global);

    auto new_block = Block::make(global_to_shared_for, Block::make(add_for, shared_to_global_for));
    add_and_store_blocks_.insert(new_block.get());
    return new_block;
  }
  return For::make(op->loop_var, op->min, op->extent, op->for_type, op->device_api, new_body);
}

Stmt InverseSliceForwardLayoutTransformer::Mutate_(const IfThenElse *op, const Stmt& s){
  Stmt then_case, else_case;
  then_case = this->Mutate(op->then_case);
  if(op->else_case.defined()){
    else_case = this->Mutate(op->else_case);
  }
  if(add_and_store_blocks_.count(then_case.get()) != 0){
    add_and_store_blocks_.erase(then_case.get());

    auto block = then_case.as<Block>();
    auto global_to_shared = block->first;
    auto add = block->rest.as<Block>()->first;
    auto shared_to_global = block->rest.as<Block>()->rest;

    auto global_to_shared_branch = IfThenElse::make(op->condition, global_to_shared, else_case);
    auto add_branch = IfThenElse::make(op->condition, add, else_case);
    auto shared_to_global_branch = IfThenElse::make(op->condition, shared_to_global, else_case);

    auto new_block = Block::make(global_to_shared_branch, Block::make(add_branch, shared_to_global_branch));
    add_and_store_blocks_.insert(new_block.get());

    return new_block;
  }else if(op->else_case.defined() && add_and_store_blocks_.count(else_case.get()) != 0){
    add_and_store_blocks_.erase(else_case.get());

    auto block = else_case.as<Block>();
    auto global_to_shared = block->first;
    auto add = block->rest.as<Block>()->first;
    auto shared_to_global = block->rest.as<Block>()->rest;

    auto global_to_shared_branch = IfThenElse::make(op->condition, then_case, global_to_shared);
    auto add_branch = IfThenElse::make(op->condition, then_case, add);
    auto shared_to_global_branch = IfThenElse::make(op->condition, then_case, shared_to_global);

    auto new_block = Block::make(global_to_shared_branch, Block::make(add_branch, shared_to_global_branch));
    add_and_store_blocks_.insert(new_block.get());

    return new_block;
  }
  return IfThenElse::make(op->condition, then_case, else_case);
}

Array<Expr> ReshapeGenerateNewAddrIndex(const Array<Expr> &origin_args, const std::vector<size_t> &from_tensor_shape, const std::vector<size_t> &to_tensor_shape){
  std::vector<size_t> from_tensor_strides(from_tensor_shape.size(), 1), to_tensor_strides(to_tensor_shape.size(), 1);
  for(int i=from_tensor_shape.size()-2; i>=0; --i){
    from_tensor_strides[i] = from_tensor_strides[i+1] * from_tensor_shape[i+1];
    // std::cout << "from_tensor_strides[" << i << "] = " << from_tensor_strides[i] << std::endl;
  }
  for(int i=to_tensor_shape.size()-2; i>=0; --i){
    to_tensor_strides[i] = to_tensor_strides[i+1] * to_tensor_shape[i+1];
    // std::cout << "to_tensor_strides[" << i << "] = " << to_tensor_strides[i] << std::endl;
  }
  assert(from_tensor_strides[0] * from_tensor_shape[0] == to_tensor_strides[0] * to_tensor_shape[0]);
  assert(origin_args.size() == from_tensor_shape.size());
  // std::cout << "get strides" << std::endl;
  Expr flattern_index = Mul::make(origin_args[0], IntImm::make(Int(32), static_cast<int32_t>(from_tensor_strides[0])));
  for(size_t i=1; i<origin_args.size(); ++i){
    // std::cout << "origin_args type() = " << origin_args[i].type() << std::endl;
    flattern_index = Add::make(
                      flattern_index, 
                      Mul::make(
                        origin_args[i], 
                        IntImm::make(Int(32), static_cast<int32_t>(from_tensor_strides[i]))
                      )
                    );
  }
  Array<Expr> new_args;
  for(size_t i=0; i<to_tensor_shape.size(); ++i){
    if(i == 0){
      new_args.push_back(
        Div::make(flattern_index, 
                  IntImm::make(Int(32), static_cast<int32_t>(to_tensor_strides[0]))
        )
      );
    }else{
      new_args.push_back(
        Div::make(
          Mod::make(flattern_index, 
                    IntImm::make(Int(32), static_cast<int32_t>(to_tensor_strides[i-1]))), 
          IntImm::make(Int(32), static_cast<int32_t>(to_tensor_strides[i]))
        )
      );
    }
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  // std::cout << "ReshapeForwardLayoutTransformer::GenerateNewAddrIndex" << std::endl;
  return new_args;
}

Array<Expr> ReshapeForwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  // std::cout << "ReshapeForwardLayoutTransformer::GenerateNewAddrIndex" << std::endl;
  return ReshapeGenerateNewAddrIndex(origin_args, input_shape_, output_shape_);
}

Array<Expr> ReshapeBackwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  // std::cout << "ReshapeBackwardLayoutTransformer::GenerateNewAddrIndex" << std::endl;
  return ReshapeGenerateNewAddrIndex(origin_args, output_shape_, input_shape_);
}

Expr Im2ColBackwardLayoutTransformer::Mutate_(const Call *op, const Expr &e){
  auto call_expr = IRMutator::Mutate_(op, e);
  if(!redirect_input_)
    return call_expr;
  std::string from_tensor_name = op->name;
  if(from_tensor_name == target_tensor_name_){
    // std::cout << "matched: " << target_tensor_name_ << std::endl;
    Array<Expr> new_args = this->GenerateNewAddrIndex(op->args);
    auto call = call_expr.as<Call>();
    auto new_call = Call::make(call->type, call->name, new_args, call->call_type, call->func, call->value_index);
    
    auto pads = attrs_["pads"].get<picojson::array>();
    int32_t pad_top =  static_cast<int32_t>(pads[0].get<int64_t>());
    int32_t pad_bottom = static_cast<int32_t>(pads[1].get<int64_t>());
    int32_t pad_left =  static_cast<int32_t>(pads[2].get<int64_t>());
    int32_t pad_right = static_cast<int32_t>(pads[3].get<int64_t>());
    int32_t IH = input_shape_[1], IW= input_shape_[2];
    
    Expr ih = new_args[1], iw = new_args[2];
    Expr padding_condition = UIntImm::make(Bool(1), 1);
    // Expr padding_condition = make_const(Bool(1), false);
    bool need_pad = false;
    if(pad_top > 0){
      padding_condition = And::make(padding_condition, GE::make(ih, Expr(0)));
      need_pad = true;
    }
    if(pad_bottom > 0){
      padding_condition = And::make(padding_condition, LT::make(ih, Expr(IH)));
      need_pad = true;
    }
    if(pad_left > 0){
      padding_condition = And::make(padding_condition, GE::make(iw, Expr(0)));
      need_pad = true;
    }
    if(pad_right > 0){
      padding_condition = And::make(padding_condition, LT::make(iw, Expr(IW)));
      need_pad = true;
    }

    if(!need_pad) return new_call;

    auto select = Select::make(padding_condition, new_call, make_const(new_call.type(), 0));
    // std::cout << ">>>>>>>>>>>>>>>>> select: " << std::endl;
    // std::cout << select.type() << std::endl;
    return select;
  }
  return call_expr;
}

Array<Expr> Im2ColBackwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  auto strides_tmp = attrs_["strides"].get<picojson::array>(); // (stride_h, stride_w)
  auto pads_tmp = attrs_["pads"].get<picojson::array>(); // (pad_top, pad_bottom, pad_left, pad_right)
  
  assert(origin_args.size() == 6);
  // assert(ksizes_tmp.size() == 3);
  assert(strides_tmp.size() == 2);
  assert(pads_tmp.size() == 4); 
  
  std::vector<int32_t> ksizes(3), strides(2), pads(2);
  auto to_int32 = [](const picojson::value &x){return static_cast<int32_t>(x.get<int64_t>());};
  std::transform(strides_tmp.begin(), strides_tmp.end(), strides.begin(), to_int32);
  std::transform(pads_tmp.begin(), pads_tmp.end(), pads.begin(), to_int32);
  int32_t pad_top = pads[0], pad_left = pads[2];
  
  Expr b = origin_args[0], oh = origin_args[1], ow = origin_args[2], kh = origin_args[3], kw = origin_args[4], ic = origin_args[5];
  // ih = oh * stride_h + kh - pad_top
  Expr ih = Sub::make(Add::make(Mul::make(oh, Expr(strides[0])), Expr(kh)), pad_top);
  // iw = ow * stride_w + kw - pad_left
  Expr iw = Sub::make(Add::make(Mul::make(ow, Expr(strides[1])), Expr(kw)), pad_left);

  Array<Expr> new_args = {b, ih, iw, ic};
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Array<Expr> TransposeBackwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  auto perms_tmp = attrs_["perm"].get<picojson::array>();
  assert(perms_tmp.size() == origin_args.size());
  std::vector<int32_t> perms(perms_tmp.size());
  std::transform(perms_tmp.begin(), perms_tmp.end(), perms.begin(), 
    [](const picojson::value &x){return static_cast<int32_t>(x.get<int64_t>());});
  
  std::vector<int> reverse_perms(perms.size(), -1);
  for(size_t i=0; i<perms.size(); ++i){
    reverse_perms[perms[i]] = i;
  }

  Array<Expr> new_args;
  for(size_t i=0; i<reverse_perms.size(); ++i){
    new_args.push_back(origin_args[reverse_perms[i]]);
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Array<Expr> TransposeForwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  auto perms_tmp = attrs_["perm"].get<picojson::array>();
  assert(perms_tmp.size() == origin_args.size());
  std::vector<int32_t> perms(perms_tmp.size());
  std::transform(perms_tmp.begin(), perms_tmp.end(), perms.begin(), 
    [](const picojson::value &x){return static_cast<int32_t>(x.get<int64_t>());});

  Array<Expr> new_args;
  for(size_t i=0; i<perms.size(); ++i){
    new_args.push_back(origin_args[perms[i]]);
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Array<Expr> BroadcastToBackwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  assert(input_shape_.size() == output_shape_.size());
  assert(input_shape_.size() == origin_args.size());
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    if(input_shape_[i] == output_shape_[i]){
      new_args.push_back(origin_args[i]);
    }else{
      assert(input_shape_[i] == 1);
      new_args.push_back(Expr(0));
    }
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Stmt ReorderBackwardLayoutTransformer::Mutate_(const For *op, const Stmt &s){
  change_call_ = false;
  auto new_body = this->Mutate(op->body);
  if(change_call_){
    change_call_ = false;
    return For::make(op->loop_var, op->min, op->extent, ForType::Serial, op->device_api, new_body);
  }
  return For::make(op->loop_var, op->min, op->extent, op->for_type, op->device_api, new_body);
}

Array<Expr> ReorderBackwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  size_t axis = static_cast<size_t>(attrs_["axis"].get<int64_t>());
  int granularity = static_cast<int>(attrs_["granularity"].get<int64_t>());
  auto index_tensor_names_tmp = attrs_["index_tensor_names"].get<picojson::array>();
  std::vector<std::string> index_tensor_names(index_tensor_names_tmp.size());
  std::transform(index_tensor_names_tmp.begin(), index_tensor_names_tmp.end(), index_tensor_names.begin(),
    [](const picojson::value &x){return x.get<std::string>();});
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    if(i != axis){
      new_args.push_back(origin_args[i]);
      continue;
    }

    NodeRef index_tensor;
    for(const auto &tensor: data_->args){
      if(tensor.as<TensorNode>()->op->name == index_tensor_names[0]){
        index_tensor = tensor;
        break;
      }
    }
    assert(index_tensor.defined());
    Array<Expr> index_args = {Div::make(origin_args[i], Expr(granularity))};
    auto new_call = Call::make(index_tensor.as<TensorNode>()->dtype, index_tensor_names[0], index_args, Call::CallType::Halide,  index_tensor.as<TensorNode>()->op, 0);
    auto cast = Cast::make(Int(32), new_call);
    new_args.push_back(Add::make(cast, Mod::make(origin_args[i], Expr(granularity))));
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Stmt ReorderForwardLayoutTransformer::Mutate_(const For *op, const Stmt &s){
  change_call_ = false;
  change_provide_ = false;
  auto new_body = this->Mutate(op->body);
  if(change_call_ || change_provide_){
    change_call_ = false;
    change_provide_ = false;
    return For::make(op->loop_var, op->min, op->extent, ForType::Serial, op->device_api, new_body);
  }
  return For::make(op->loop_var, op->min, op->extent, op->for_type, op->device_api, new_body);
}

Array<Expr> ReorderForwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  size_t axis = static_cast<size_t>(attrs_["axis"].get<int64_t>());
  int granularity = static_cast<int>(attrs_["granularity"].get<int64_t>());
  auto index_tensor_names_tmp = attrs_["index_tensor_names"].get<picojson::array>();
  std::vector<std::string> index_tensor_names(index_tensor_names_tmp.size());
  std::transform(index_tensor_names_tmp.begin(), index_tensor_names_tmp.end(), index_tensor_names.begin(),
    [](const picojson::value &x){return x.get<std::string>();});
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    if(i != axis){
      new_args.push_back(origin_args[i]);
      continue;
    }

    NodeRef index_tensor;
    for(const auto &tensor: data_->args){
      if(tensor.as<TensorNode>()->op->name == index_tensor_names[0]){
        index_tensor = tensor;
        break;
      }
    }
    assert(index_tensor.defined());
    Array<Expr> index_args = {Div::make(origin_args[i], Expr(granularity))};
    // std::cout << index_tensor_names[0] <<  " type: " << std::endl;
    // std::cout << index_tensor.as<TensorNode>()->dtype << std::endl;
    auto new_call = Call::make(index_tensor.as<TensorNode>()->dtype, index_tensor_names[0], index_args, Call::CallType::Halide,  index_tensor.as<TensorNode>()->op, 0);
    auto cast = Cast::make(Int(32), new_call);
    new_args.push_back(Add::make(cast, Mod::make(origin_args[i], Expr(granularity))));
  }
  //std::cout << "new_args.size() =" << new_args.size() << std::endl;
  return new_args;
}

Stmt PadBackwardLayoutTransformer::Mutate_(const For *op, const Stmt &s){
  change_call_ = false;
  auto new_body = this->Mutate(op->body);
  if(change_call_){
    change_call_ = false;
    return For::make(op->loop_var, op->min, op->extent, ForType::Serial, op->device_api, new_body);
  }
  return For::make(op->loop_var, op->min, op->extent, op->for_type, op->device_api, new_body);
}

Expr PadBackwardLayoutTransformer::Mutate_(const Call *op, const Expr &e){
  auto call_expr = IRMutator::Mutate_(op, e);
  if(!redirect_input_)
    return call_expr;
  std::string from_tensor_name = op->name;
  if(from_tensor_name == target_tensor_name_){
    Array<Expr> new_args = this->GenerateNewAddrIndex(op->args);
    auto call = call_expr.as<Call>();
    auto new_call = Call::make(call->type, call->name, new_args, call->call_type, call->func, call->value_index);
    
    auto padding_sizes_tmp = attrs_["padding_sizes"].get<picojson::array>();
    std::vector<int32_t> padding_sizes(padding_sizes_tmp.size());
    std::transform(padding_sizes_tmp.begin(), padding_sizes_tmp.end(), padding_sizes.begin(), 
                [](const picojson::value &x){return static_cast<int32_t>(x.get<int64_t>());});
    
    Expr padding_condition = UIntImm::make(Bool(1), 1);
    for(size_t i=0; i<input_shape_.size(); ++i){
      padding_condition = And::make(padding_condition, GE::make(new_args[i], Expr(0)));
      padding_condition = And::make(padding_condition, LT::make(new_args[i], Expr(int32_t(input_shape_[i]))));
    }

    auto select = Select::make(padding_condition, new_call, make_const(new_call.type(), 0));
    // std::cout << ">>>>>>>>>>>>>>>>> select: " << std::endl;
    // std::cout << select.type() << std::endl;
    return select;
  }
  return call_expr;
}

Array<Expr> PadBackwardLayoutTransformer::GenerateNewAddrIndex(const Array<Expr> &origin_args){
  auto padding_sizes_tmp = attrs_["padding_sizes"].get<picojson::array>();
  assert(padding_sizes_tmp.size() == 2 * origin_args.size());
  std::vector<int32_t> padding_sizes(padding_sizes_tmp.size());
  std::transform(padding_sizes_tmp.begin(), padding_sizes_tmp.end(), padding_sizes.begin(), 
                [](const picojson::value &x){return static_cast<int32_t>(x.get<int64_t>());});
  Array<Expr> new_args;
  for(size_t i=0; i<origin_args.size(); ++i){
    new_args.push_back(Sub::make(origin_args[i], Expr(padding_sizes[2*i])));
  }
  return new_args;
}
} // namespace ir
} // namespace akg
