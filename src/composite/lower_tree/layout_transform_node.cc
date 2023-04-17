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
#include "composite/lower_tree/layout_transform_node.h"
#include "composite/lower_tree/block_fusion.h"
#include "composite/lower_tree/sync_process.h"
#include "composite/lower_tree/promote_datatype.h"
#include "composite/lower_tree/layout_transformer.h"
#include "pass/zero_elimination.h"

namespace akg {
namespace ir {
class TensorReplacer : public IRMutator {
 public:
  TensorReplacer(const std::string &origin_tensor_name, const Operation& rebinding_tensor)
    : origin_tensor_name_(origin_tensor_name), rebinding_tensor_(rebinding_tensor) {}
  ~TensorReplacer() = default;
  Stmt Mutate_(const Provide *op, const Stmt &s){
    auto provide = IRMutator::Mutate_(op, s);
    auto operation = op->func.as<OperationNode>();
    // auto call = op->value.as<Call>();
    if (operation == nullptr)
      return provide;
    std::string tensor_name = operation->name;
    if(tensor_name == origin_tensor_name_){
      auto new_provide = Provide::make(rebinding_tensor_, op->value_index, provide.as<Provide>()->value, op->args);
      return new_provide;
    }
    return provide;
  }
  Expr Mutate_(const Call *op, const Expr &e){
    std::string tensor_name = op->name;
    // std::cout << "CallNode from_tensor_name=" << from_tensor_name << ", target=" << target_tensor_name_ << std::endl;
    if(tensor_name == origin_tensor_name_){
      // std::cout << "matched: " << target_tensor_name_ << std::endl;
      // Array<Expr> new_args = GenerateNewAddrIndex(op->args);
      // std::cout << "Get new_args" << std::endl;
      auto new_call = Call::make(op->type, rebinding_tensor_->name, op->args, op->call_type, rebinding_tensor_, op->value_index);
      // std::cout << "get new_call" << std::endl;
      return new_call;
    }
    return IRMutator::Mutate_(op, e);
  }
 private:
  std::string origin_tensor_name_;
  Operation rebinding_tensor_;
};
// merge nest select exprs for padding into one select expr
class NestedSelectMerger : public IRMutator {
 public:
  NestedSelectMerger(){}
  ~NestedSelectMerger() = default;
  Expr Mutate_(const Select *op, const Expr &e){
    // std::cout << ">>>>>>>>>> before Mutate:" << e << std::endl;
    if(op->true_value.as<Select>()){
      auto next_select = this->Mutate(op->true_value).as<Select>();
      // std::cout << "------false value = " << op->false_value << " and " << next_select->false_value << " " << op->false_value.same_as(next_select->false_value) << std::endl;
      if(is_const_value(op->false_value, 0) && is_const_value(next_select->false_value, 0)){
        auto new_condition = And::make(op->condition, next_select->condition);
        auto merge_select = Select::make(new_condition, next_select->true_value, op->false_value);
        return merge_select;
      }
    }
    return IRMutator::Mutate_(op, e);
  }
};

class LoadCounter : public IRVisitor {
 public:
  LoadCounter() : in_store_(false), in_select_(false) {}
  ~LoadCounter() {}
  void Visit_(const Store *op){
    in_store_ = true;
    // std::cout << ">>> in store:" << std::endl;
    // std::cout << op->buffer_var << "[" << op->index << "]=" <<  op->value << std::endl;
    IRVisitor::Visit(op->value);
    IRVisitor::Visit(op->index);
    // std::cout << "exit store" << std::endl;

    // std::cout << "load_counters: " << std::endl;
    auto iter = load_counters_.begin();
    while(iter != load_counters_.end()){
      // std::cout << iter->first->buffer_var << " -> " << iter->first->index << " -> " << iter->second << std::endl;
      if(iter->second <= 1){
        load_counters_.erase(iter++);
      }else{
        iter++;
      }
    }

    if(load_counters_.size() == 1){
      store_map_[op] = load_counters_.begin()->first;
    }
    load_counters_.clear();
    in_store_ = false;
  }

  void Visit_(const Select *op){
    in_select_ = true;
    // std::cout << "in selcet = true: in_store_=" << in_store_ << std::endl;
    IRVisitor::Visit(op->condition);
    in_select_ = false;
  }

  void Visit_(const Call *op){
    if(op->name == air::ir::intrinsic::tvm_if_then_else){
      in_select_ = true;
      // std::cout << "in Call: in_store_=" << in_store_ << " , in_select_=" << in_select_ << std::endl;
      // std::cout << "op->args[0]=" << op->args[0] << std::endl;
      this->Visit(op->args[0]);
      // std::cout << "op->args[1]=" << op->args[1] << std::endl;
      this->Visit(op->args[1]);
      // std::cout << "op->args[2]=" << op->args[2] << std::endl;
      this->Visit(op->args[2]);
      in_select_ = false;
    }
  }

  void Visit_(const Load *op){
    // std::cout << "Load:" << op->buffer_var <<  " in_store = " << in_store_ << " , in_select_=" << in_select_ << std::endl;
    // if(!in_store_ || !in_select_) return;
    if(!in_store_) return;
    // std::cout << "In store and In select" << std::endl;
    bool has_find = false;
    for(auto &iter: load_counters_){
      if(Equal(op->buffer_var, iter.first->buffer_var) && Equal(op->index, iter.first->index)){
        iter.second++;
        has_find = true;
        break;
      }
    }
    if(!has_find){
      load_counters_[op] = 1;
    }
    this->Visit(op->index);
  }
  std::unordered_map<const Store*, const Load*> get_store_map(){
    return store_map_;
  }
  // std::unordered_map<const Load*, Var> get_var_map(){
  //   std::unordered_map<const Load*, Var> var_map;
  //   for(auto &iter: load_counters_){
  //     std::cout << iter.first->buffer_var << " -> " << iter.first->index << " -> " << iter.second << std::endl;
  //     if(iter.second > 1){
  //       auto new_var = Variable::make(iter.first->type, iter.first->buffer_var->name_hint + "_reg");
  //       // auto new_val = iter.first->buffer_var.copy_with_suffix("_reg");
  //       var_map[iter.first] = new_var;
  //     }
  //   }
  //   return var_map;
  // }
  // std::unordered_map<const Load*, int> load_counters_;
  std::unordered_map<const Store*, const Load*> store_map_;
  std::unordered_map<const Load*, int> load_counters_;
  bool in_store_;
  bool in_select_;
};

class RedundantLoadEliminater : public IRMutator {
 public:
  RedundantLoadEliminater(const std::unordered_map<const Store*, const Load*> &store_map) : store_map_(store_map), match_store_(false) {}
  ~RedundantLoadEliminater() = default;
  Stmt Run(const Stmt &s){
    if(store_map_.size() == 0) return s;
    return this->Mutate(s);
    
    // std::string reg_name = "index_reg_tmp";
    // buffer_reg_ = BufferNode::make(Var(reg_name, Handle()), UInt(16), {1}, {1}, Expr(), reg_name, );
    // buffer_reg_ = Variable::make(UInt(16), reg_name);
    // std::cout << "Init buffer_reg.type=" << buffer_reg_.type() << std::endl;
    // auto stmt = this->Mutate(s);
    // auto alloc = Allocate::make(buffer_reg_, UInt(16), {make_const(Int(32), 1)}, const_true(), stmt);
    // auto attr = AttrStmt::make(buffer_reg_, "storage_scope", Expr("local"), alloc);
    // return attr;
    
    // for(auto &iter: var_map_){
    //   auto new_load = Load::make(iter.first->type, iter.first->buffer_var, iter.first->index, iter.first->predicate);
    //   auto new_var = iter.second;
    //   stmt = LetStmt::make(new_var, new_load, stmt);
    // }
    // return stmt;
  }
  // Expr Mutate_(const Load *op, const Expr &e){
  //   // std::cout << "e=" << e << std::endl;
  //   for(auto &iter: var_map_){
  //     if(Equal(op->buffer_var, iter.first->buffer_var) && Equal(op->index, iter.first->index)){
  //       std::cout << "match!" << std::endl;
  //       std::cout << "iter.second = " << iter.second << " type=" << iter.second.type() << std::endl;
  //       return iter.second;
  //     }
  //   }
  //   // std::cout << "------- " << std::endl;
  //   return e;
  // }
  Expr Mutate_(const Load *op, const Expr &e){
    // std::cout << "-----------------" << std::endl;
    // std::cout << ">>> e = " << e << std::endl;
    // std::cout << ">>> Load = " << op->buffer_var << " -> " << op->index << std::endl;
    // std::cout << ">>> Target_load = " << target_load_.as<Load>()->buffer_var << " -> " << target_load_.as<Load>()->index << std::endl;
    if(match_store_ && (Equal(op->buffer_var, target_load_.as<Load>()->buffer_var) && Equal(op->index, target_load_.as<Load>()->index))){
      return current_reg_var_;
    }
    auto new_index = this->Mutate(op->index);
    auto new_load = Load::make(op->type, op->buffer_var, new_index, op->predicate);
    return new_load;
  }

  Stmt Mutate_(const Store *op, const Stmt &s){
    // std::cout << "Store :" << op->buffer_var << " -> " << op->index << std::endl;
    if(store_map_.find(op) == store_map_.end()) return s;
    // std::cout << "match!" << std::endl;
    match_store_ = true;
    auto load = store_map_[op];
    current_reg_var_ = Variable::make(load->type, load->buffer_var->name_hint + "_reg");
    // std::cout << "current_reg_var_ = " << current_reg_var_ << std::endl;
    target_load_ =  Load::make(load->type, load->buffer_var, load->index, load->predicate);
    // std::cout << "target_load_ = " << target_load_ << std::endl;

    auto new_value = this->Mutate(op->value);
    // std::cout << "new_value = " << new_value << std::endl;
    auto new_store_stmt = Store::make(op->buffer_var, new_value, op->index, op->predicate);
    // std::cout << "new_store = " << new_store_stmt << std::endl;
    // auto new_load_expr = Load::make(load->type, load->buffer_var, load->index, load->predicate);
    // std::cout << "new_load_expr = " << new_load_expr << std::endl;
    // std::cout << buffer_reg_.type() << " == " << new_load_expr.type() << std::endl;
    auto let_stmt = LetStmt::make(current_reg_var_, target_load_, new_store_stmt);
    // std::cout << "let_stmt = " << let_stmt << std::endl;
    match_store_ = false;
    return let_stmt;
  }
 private:
  std::unordered_map<const Store*, const Load*> store_map_;
  bool match_store_;
  Expr target_load_;
  Var current_reg_var_;
};

Stmt EliminateRedundantLoad(const Stmt& s){
  auto load_counter = LoadCounter();
  load_counter.Visit(s);
  auto store_map = load_counter.get_store_map();
  // std::cout << "store_map:" << std::endl;
  // for(auto &iter: store_map){
  //   std::cout << iter.first->buffer_var << "-> " << iter.second->buffer_var << std::endl;
  // }
  auto load_eliminater = RedundantLoadEliminater(store_map);
  // auto stmt = load_eliminater.Mutate(s);
  auto stmt = load_eliminater.Run(s);
  // std::cout << "EliminateRedundantLoad" << std::endl;
  // std::cout << stmt << std::endl;
  return stmt;
}
} // namespace: ir

namespace lower {
Stmt LayoutTransformLowerNode::ParallelFusion(const LowerData &data, std::vector<Stmt> &stmts){
  auto dump_mng = DumpManager(data->name + "_ParrallelFusion", data->config->dump_pass_ir);

  for(size_t i=0; i < stmts.size(); ++i){
    StageLower stage_lower(data, stmts[i], StageManager::Instance().NextStageType(data->target, StageType::Poly));

    stage_lower.RunTo(StageType::BeforeFlattern);
    dump_mng.DumpStmt("Before_flattern", Downcast<Stmt>(stage_lower.Node()));

    stage_lower.RunTo(StageType::Flattern);
    dump_mng.DumpStmt("Flatten", Downcast<Stmt>(stage_lower.Node()));
    // stmts[i] = Downcast<Stmt>(stage_lower.Node());
    // stmts[i] = akg::ir::EliminateRedundantLoad(stmts[i]);
    // dump_mng.DumpStmt("EliminateRedundantLoad", stmts[i]);

    stage_lower.RunTo(StageType::BeforeRewrite);
    dump_mng.DumpStmt("Before_rewrite", Downcast<Stmt>(stage_lower.Node()));

    stage_lower.RunTo(StageType::Rewrite);
    dump_mng.DumpStmt("Rewrite", Downcast<Stmt>(stage_lower.Node()));

    stage_lower.RunTo(StageType::BeforeLowerFunc);
    stmts[i] = Downcast<Stmt>(stage_lower.Node());
  }
  
  DUMP_ORIGIN_IR(dump_mng, stmts);

  Stmt merged_ir;
  TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ir::BlockFusion, stmts, target_);

  TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ir::ProcessSyncInnerThread, merged_ir);
  auto ElimDupInputs = [](Stmt stmt, const Array<NodeRef> &inputs) { return ElimDuplicateInputs(inputs).Run(stmt); };
  TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ElimDupInputs, merged_ir, inputs_);
  TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ir::PromoteIndexDataType, merged_ir);
  TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ir::EliminateRedundantLoad, merged_ir);
  TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, air::ir::ConvertSSA, merged_ir);
  return merged_ir;
}

Stmt LayoutTransformLowerNode::RedirectTensorAddress(Stmt stmt, std::unordered_map<std::string, std::vector<std::string>> &redirect_paths){
  Stmt new_stmt = stmt;
  // int store_type;
  auto layout_transform_op_factory = akg::ir::LayoutTransformerFactory();
  for(const auto &kv: redirect_paths){
    // store_type = 0;
    std::string target_tensor_name = kv.first;
    // std::cout << "target_tensor_name=" << target_tensor_name << std::endl;
    std::string rebinding_tensor_name = tensors_rebinding_map_[target_tensor_name];
    // std::cout << "rebinding_tensor_name=" << rebinding_tensor_name << std::endl;
    // if(new_tensor_names_map_.find(target_tensor_name) != new_tensor_names_map_.end()){
    //   target_tensor_name = new_tensor_names_map_[target_tensor_name];
    // }
    
    auto tensor_name_to_match = tensor_names_map_[target_tensor_name];
    // std::cout << "name_to_tensor_=" << name_to_tensor_[rebinding_tensor_name] << std::endl;
    // std::cout << "target_tensor_name=" << target_tensor_name << std::endl;
    
    new_stmt = akg::ir::TensorReplacer(tensor_name_to_match, name_to_tensor_[rebinding_tensor_name]->op).Mutate(new_stmt);
    // std::cout << "after akg::ir::TensorReplacer()" << std::endl;
    for(size_t i=0; i<kv.second.size(); ++i){
      // std::cout << "i=" << i << std::endl;
      auto op_json = String2Json(kv.second[i]).get<picojson::object>();
      // std::cout << "get op_json" << std::endl;
      // store_type = std::max<int>(store_type, GetStoreType(op_json));
      std::tie(new_stmt, data_) = layout_transform_op_factory.GetLayoutTransformer(rebinding_tensor_name, op_json)->Run(new_stmt, data_);
      // new_stmt = akg::ir::TensorAddrRedirector(rebinding_tensor_name, op_json).Mutate(new_stmt);
    }
    new_stmt = akg::ir::NestedSelectMerger().Mutate(new_stmt);
    
  }
  return new_stmt;
}

std::vector<Stmt> LayoutTransformLowerNode::ModifyChildrenStmts(const std::vector<Stmt> &stmts){
  std::vector<Stmt> modified_stmts(stmts.size());
  for(size_t i=0; i<stmts.size(); ++i){
    modified_stmts[i] = RedirectTensorAddress(stmts[i], all_redirect_paths_[i]);
  }
  return modified_stmts;
}

Stmt LayoutTransformLowerNode::MergeStmts(const LowerData &data, std::vector<Stmt> &stmts) {
  // std::cout << "start MergeStmts" << std::endl;
  auto dump_mng = DumpManager(data->name + "_ModifyAddrs", data->config->dump_pass_ir);
  // std::cout << "start MergeStmts" << std::endl;
  DUMP_ORIGIN_IR(dump_mng, stmts);
  // std::cout << "start MergeStmts" << std::endl;

  // clock_t start, ends;
  // start = clock();
  std::vector<Stmt> modified_stmts;
  TRANSFORM_AND_TRY_DUMP(dump_mng, modified_stmts, ModifyChildrenStmts, stmts);
  // ends = clock();
  // std::cout  << "ModifyAddrs: " << ends - start << "\n";
  // start = clock();
  auto merge_stmt = ParallelFusion(data, modified_stmts);
  // ends = clock();
  // std::cout  << "ParallelFusion: " << ends - start << "\n";
  // start = clock();
  // merge_stmt = air::ir::ConvertSSA(merge_stmt);
  // ends = clock();
  // std::cout  << "ConvertSSA: " << ends - start << "\n";
  return merge_stmt;
}

void LayoutTransformLowerNode::Lower(StageType to){
  // 1. Run child.
  std::vector<LowerData> datas;
  std::vector<Stmt> stmts;
  for (size_t i = 0; i < children_.size(); ++i){
    auto &child = children_[i];
    child->Run(StageType::Poly);
    auto data = child->Data();
    auto stmt = Downcast<Stmt>(child->Node());

    datas.push_back(data);
    stmts.push_back(stmt);
  }
  // 2. Merge datas and block stmts.
  Merge(datas, stmts);

  // 3. Run to.
  Postprocess(to);
}

std::unordered_map<std::string, std::string> LayoutTransformLowerNode::MapTensorNames(const std::vector<LowerData> &datas){
  std::unordered_map<std::string, std::string> tensor_names_map;
  for(size_t i=0; i<datas.size(); ++i){
    assert(datas[i]->args.size() == origin_tensor_names_[i].size());
    for(size_t j=0; j<origin_tensor_names_[i].size(); ++j){
      auto new_tensor_name = (datas[i]->args[j].as<TensorNode>())->op->name;
      tensor_names_map[origin_tensor_names_[i][j]] = new_tensor_name;
    }
  }
  return tensor_names_map;
}

LowerData LayoutTransformLowerNode::MergeDatas(const std::vector<LowerData> &datas, const std::set<size_t> &specified) {
  CHECK(!datas.empty());
  auto merge_data = LowerDataNode::make();
  // dtype_ = datas[0]->args[0].as<TensorNode>()->dtype;

  tensor_names_map_ = MapTensorNames(datas);

  // std::cout << "-------new_tensor_names_map_ ------------------\n";
  // for(auto &[new_tensor_name, old_tensor_name]: new_tensor_names_map_){
  //   std::cout << new_tensor_name << ": " << old_tensor_name << std::endl;
  // }
  
  for(size_t i=0; i<input_tensor_names_.size(); ++i){
    auto new_tensor = PlaceholderOpNode::make(input_tensor_names_[i], input_tensor_shapes_[i], input_tensor_types_[i]).output(0);
    name_to_tensor_.Set(input_tensor_names_[i], new_tensor);
    arg_tensors_.push_back(new_tensor);
    if(tensors_rebinding_map_.find(input_tensor_names_[i]) == tensors_rebinding_map_.end()){
      auto new_buffer = decl_buffer(input_tensor_shapes_[i], input_tensor_types_[i], input_tensor_names_[i]);
      name_to_buffer_.Set(input_tensor_names_[i], new_buffer);
      arg_buffers_.push_back(new_buffer);
    }
  }

  for(size_t i=0; i<output_tensor_names_.size(); ++i){
    auto new_tensor = PlaceholderOpNode::make(output_tensor_names_[i], output_tensor_shapes_[i], output_tensor_types_[i]).output(0);
    name_to_tensor_.Set(output_tensor_names_[i], new_tensor);
    arg_tensors_.push_back(new_tensor);
    if(tensors_rebinding_map_.find(output_tensor_names_[i]) == tensors_rebinding_map_.end()){
      auto new_buffer = decl_buffer(output_tensor_shapes_[i], output_tensor_types_[i], output_tensor_names_[i]);
      name_to_buffer_.Set(output_tensor_names_[i], new_buffer);
      arg_buffers_.push_back(new_buffer);
    }
  }

  for(const auto &tensor: arg_tensors_){
    merge_data->args.push_back(tensor);
    auto tensor_name = tensor->op->name;
    if(tensors_rebinding_map_.find(tensor_name) == tensors_rebinding_map_.end()){
      merge_data->arg_list_0.push_back(name_to_buffer_[tensor_name]);
      merge_data->binds.Set(tensor, name_to_buffer_[tensor_name]);
      merge_data->binds_0.Set(tensor, name_to_buffer_[tensor_name]);
    }else{
      auto target_tensor_name = tensors_rebinding_map_[tensor_name];
      merge_data->binds.Set(tensor, name_to_buffer_[target_tensor_name]);
      merge_data->binds_0.Set(tensor, name_to_buffer_[target_tensor_name]);
    }
  }

  // std::cout << "merge_data: \n";
  // for(const auto &[tensor, buffer]: merge_data->binds){
  //   std::cout << "bind: " <<  tensor->op->name << ", " << buffer->name << std::endl;
  // }

  merge_data->config = datas[0]->config;
  merge_data->polyhedral = datas[0]->polyhedral;
  merge_data->target = datas[0]->target;
  merge_data->name = kernel_name_;
  
  return merge_data;
}

BaseLowerNodePtr CreateLayoutTransformLowerNode(const std::string &target, bool,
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

  // std::cout << "tensors_rebinding_map" << std::endl;
  return std::make_shared<LayoutTransformLowerNode>(target, kernel_name, input_tensor_names, output_tensor_names, input_tensor_shapes, output_tensor_shapes, input_tensor_types, output_tensor_types, tensors_rebinding_map, all_redirect_paths, all_origin_tensor_names);
}

REG_NODE_CREATOR(kCce, "LayoutTransform", CreateLayoutTransformLowerNode);
REG_NODE_CREATOR(kCuda, "LayoutTransform", CreateLayoutTransformLowerNode);
} // namespace lower
} // namespace akg
