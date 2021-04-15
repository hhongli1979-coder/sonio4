/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

/*!
 * \file gpu_emit_tensor_core.cc
 */

#include "emit_pass.h"

namespace akg {
namespace ir {
namespace poly {

std::string SimplifyName(std::string input) {
  auto pos_local = input.find(LOCAL_SUFFIX);
  auto pos_shared = input.find(SHARE_SUFFIX);
  std::string res = input;
  if (pos_local != std::string::npos) {
    res = input.substr(0, pos_local);
  }
  if (pos_shared != std::string::npos) {
    res = res.substr(0, pos_shared);
  }
  return res;
}

class CheckTensorCoreValid : public IRVisitor {
 public:
  explicit CheckTensorCoreValid() {}
  using IRVisitor::Visit_;

  void Visit_(const AttrStmt *op) {
    auto key = op->attr_key;
    if (key == FRAGMENT_A) {
      fragment_a_ = true;
    } else if (key == FRAGMENT_B) {
      fragment_b_ = true;
    } else if (key == FRAGMENT_C) {
      fragment_c_ = true;
    } else if (key == MATRIX_A) {
      matrix_a_ = true;
    } else if (key == MATRIX_B) {
      matrix_b_ = true;
    } else if (key == MATRIX_C) {
      matrix_c_ = true;
    }
    return IRVisitor::Visit_(op);
  }

  bool IsValid() { return fragment_a_ && fragment_b_ && fragment_c_ && matrix_a_ && matrix_b_ && matrix_c_; }

 private:
  bool fragment_a_{false};
  bool fragment_b_{false};
  bool fragment_c_{false};
  bool matrix_a_{false};
  bool matrix_b_{false};
  bool matrix_c_{false};
};

class DeleteUselessFor : public air::ir::IRMutator {
 public:
  explicit DeleteUselessFor() {}
  ~DeleteUselessFor() override = default;

  Stmt Mutate_(const For *op, const Stmt &s) {
    for_iters_.push_back(op->loop_var.get());
    Stmt stmt = IRMutator::Mutate_(op, s);
    for_iters_.pop_back();
    return stmt.as<For>()->body;
  }

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) override {
    if (op->attr_key == air::ir::attr::buffer_bind_scope) {
      Array<NodeRef> arr = Downcast<Array<NodeRef>>(op->node);
      CHECK_EQ(arr.size(), 2U);
      const BufferNode *buffer = arr[0].as<BufferNode>();
      const TensorNode *tensor = arr[1].as<TensorNode>();
      CHECK(buffer && tensor);
      auto e = buffer->elem_offset;
      Expr ret = this->Mutate(e);
      NodePtr<BufferNode> buffer_node = make_node<BufferNode>();
      buffer_node->data = buffer->data;
      buffer_node->name = buffer->name;
      buffer_node->scope = buffer->scope;
      buffer_node->dtype = buffer->dtype;
      buffer_node->strides = buffer->strides;
      buffer_node->shape = buffer->shape;
      buffer_node->data_alignment = buffer->data_alignment;
      buffer_node->elem_offset = ret;
      buffer_node->offset_factor = buffer->offset_factor;

      Buffer buffer_new(buffer_node);
      Array<NodeRef> node = {buffer_new, arr[1]};

      auto value = this->Mutate(op->value);
      auto body = this->Mutate(op->body);

      return AttrStmt::make(node, op->attr_key, value, body);
    }
    return IRMutator::Mutate_(op, s);
  }

  Expr Mutate_(const Variable *op, const Expr &e) {
    bool be_zero = false;
    for (auto &i : for_iters_) {
      if (i == op) {
        be_zero = true;
        break;
      }
    }

    if (be_zero) {
      return make_const(Int(32), 0);
    }

    return e;
  }

  Expr Mutate_(const Call *op, const Expr &e) final {
    if (op->is_intrinsic(air::ir::intrinsic::tvm_fill_fragment)) {
      CHECK_EQ(op->args.size(), 6U);
      return DeleteUselessForIndex(op, e);
    } else if (op->is_intrinsic(air::ir::intrinsic::tvm_load_matrix_sync)) {
      CHECK_EQ(op->args.size(), 8U);
      return DeleteUselessForIndex(op, e);

    } else if (op->is_intrinsic(air::ir::intrinsic::tvm_store_matrix_sync)) {
      CHECK_EQ(op->args.size(), 8U);
      return DeleteUselessForIndex(op, e);

    } else if (op->is_intrinsic(air::ir::intrinsic::tvm_mma_sync)) {
      CHECK_EQ(op->args.size(), 8U);
      return DeleteUselessForIndex(op, e);
    } else {
      return IRMutator::Mutate_(op, e);
    }
  }

  Expr DeleteUselessForIndex(const Call *op, const Expr &e) {
    Array<Expr> args = op->args;
    for (unsigned int i = 0; i < args.size(); ++i) {
      args.Set(i, Simplify(this->Mutate(args[i])));
    }
    if (args.same_as(op->args)) {
      return e;
    }
    return Call::make(op->type, op->name, args, op->call_type, op->func, op->value_index);
  }

 private:
  std::vector<const Variable *> for_iters_;
};

struct DataForLoad {
  Expr src;
  Expr stride;
  Expr major;
  const Call *call;
  const Provide *op;
  NodePtr<BufferNode> node;
};

struct DataForStore {
  Expr dst;
  Expr stride;
  const Call *call;
  NodePtr<BufferNode> node;
};

struct DataForFill {
  const Call *call;
  const Provide *op;
  NodePtr<BufferNode> node;
};

struct DataForSync {
  Expr a;
  Expr b;
  Expr c;
  NodePtr<BufferNode> node_a;
  NodePtr<BufferNode> node_b;
  NodePtr<BufferNode> node_c;
};

class DeleteThreadIdx : public air::ir::IRMutator {
 public:
  explicit DeleteThreadIdx() {}
  ~DeleteThreadIdx() override = default;
  Expr Mutate_(const Variable *op, const Expr &e) {
    if (op->name_hint == THREAD_IDX_X) {
      return make_const(Int(32), 0);
    }

    return e;
  }
};

class EmitTensorCoreHelper {
 public:
  EmitTensorCoreHelper(TensorCoreInfo &info) : tensor_core_info_(info) {}
  ~EmitTensorCoreHelper(){};

  void SetDataForLoad(Expr src, Expr stride, Expr major, const Call *call, const Provide *op,
                      NodePtr<BufferNode> &node);
  void SetDataForStore(Expr dst, Expr stride, const Call *call, NodePtr<BufferNode> &node);
  void SetDataForFill(const Provide *op, const Call *call, NodePtr<BufferNode> &node);
  void SetDataForSync(Expr a, Expr b, Expr c, NodePtr<BufferNode> &node_a, NodePtr<BufferNode> &node_b,
                      NodePtr<BufferNode> &node_c);

  void PrepareDataCore();

  Stmt MakeLoadTransform();
  Stmt MakeStoreTransform();
  Stmt MakeFillTransform();
  Stmt MakeSyncTransform();

  Array<Expr> GetTileSize(const std::string &name);

 private:
  Array<NodeRef> node_;
  Expr tuple_;
  TensorCoreInfo &tensor_core_info_;

  DataForLoad data_for_load_;
  DataForStore data_for_store_;
  DataForFill data_for_fill_;
  DataForSync data_for_sync_;

  air::ir::TensorKey key_;
  const Call *call_;
  NodePtr<BufferNode> buffer_node_;
  Type data_type_;
};

Array<Expr> EmitTensorCoreHelper::GetTileSize(const std::string &name) {
  auto it = tensor_core_info_.matrix_abc_.find(name);
  auto it2 = tensor_core_info_.matrix_major_.find(name);
  CHECK(it != tensor_core_info_.matrix_abc_.end() && it2 != tensor_core_info_.matrix_major_.end())
    << "Cannot find matrix info for " << name;
  Expr size0 = make_const(Int(32), 16);
  Expr size1 = make_const(Int(32), 16);
  if (it->second == MMA_A && it2->second == COL_MAJOR) {
    size0 = make_const(Int(32), tensor_core_info_.warp_tile_.k);
    size1 = make_const(Int(32), tensor_core_info_.warp_tile_.m);
  }
  if (it->second == MMA_A && it2->second == ROW_MAJOR) {
    size0 = make_const(Int(32), tensor_core_info_.warp_tile_.m);
    size1 = make_const(Int(32), tensor_core_info_.warp_tile_.k);
  }
  if (it->second == MMA_B && it2->second == ROW_MAJOR) {
    size0 = make_const(Int(32), tensor_core_info_.warp_tile_.k);
    size1 = make_const(Int(32), tensor_core_info_.warp_tile_.n);
  }
  if (it->second == MMA_B && it2->second == COL_MAJOR) {
    size0 = make_const(Int(32), tensor_core_info_.warp_tile_.n);
    size1 = make_const(Int(32), tensor_core_info_.warp_tile_.k);
  }

  if (it->second == MATRIX_C) {
    size0 = make_const(Int(32), tensor_core_info_.warp_tile_.m);
    size1 = make_const(Int(32), tensor_core_info_.warp_tile_.n);
  }
  Array<Expr> tile_size = {size0, size1};
  return tile_size;
}

void EmitTensorCoreHelper::SetDataForLoad(Expr src, Expr stride, Expr major, const Call *call, const Provide *op,
                                          NodePtr<BufferNode> &node) {
  data_for_load_.src = src;
  data_for_load_.stride = stride;
  data_for_load_.major = major;
  data_for_load_.call = call;
  data_for_load_.op = op;
  data_for_load_.node = node;
}
void EmitTensorCoreHelper::SetDataForStore(Expr dst, Expr stride, const Call *call, NodePtr<BufferNode> &node) {
  data_for_store_.dst = dst;
  data_for_store_.stride = stride;
  data_for_store_.call = call;
  data_for_store_.node = node;
}
void EmitTensorCoreHelper::SetDataForFill(const Provide *op, const Call *call, NodePtr<BufferNode> &node) {
  data_for_fill_.call = call;
  data_for_fill_.op = op;
  data_for_fill_.node = node;
}
void EmitTensorCoreHelper::SetDataForSync(Expr a, Expr b, Expr c, NodePtr<BufferNode> &node_a,
                                          NodePtr<BufferNode> &node_b, NodePtr<BufferNode> &node_c) {
  data_for_sync_.a = a;
  data_for_sync_.b = b;
  data_for_sync_.c = c;
  data_for_sync_.node_a = node_a;
  data_for_sync_.node_b = node_b;
  data_for_sync_.node_c = node_c;
}

void EmitTensorCoreHelper::PrepareDataCore() {
  auto it = tensor_core_info_.bounds_.find(key_);
  CHECK(it != tensor_core_info_.bounds_.end());
  Array<Expr> min_bound;
  for (auto i : it->second) {
    min_bound.push_back(i->min);
  }

  CHECK_GE(it->second.size(), 2);
  Array<Expr> shape;
  for (size_t i = 0; i < it->second.size() - 2; ++i) {
    shape.push_back(it->second[i]->extent);
  }
  auto tile_size = GetTileSize(SimplifyName(call_->name));
  shape.push_back(tile_size[0]);
  shape.push_back(tile_size[1]);

  tensor_core_info_.min_bounds_[call_->name] = min_bound;

  Array<Expr> strides;
  for (size_t i = 1; i < shape.size(); ++i) {
    Expr stride = IntImm::make(Int(32), 1);
    for (size_t j = shape.size() - 1; j >= i; --j) {
      stride = Mul::make(stride, shape[j]);
    }
    strides.push_back(stride);
  }
  strides.push_back(make_const(Int(32), 1));

  Expr elem_offset = IntImm::make(Int(32), 0);
  CHECK_EQ(call_->args.size(), min_bound.size());
  for (size_t i = 0; i < min_bound.size(); i++) {
    auto arg = call_->args[i];
    arg = DeleteThreadIdx().Mutate(arg);
    arg = Simplify(arg);
    elem_offset = Add::make(elem_offset, Mul::make(strides[i], Sub::make(arg, min_bound[i])));
  }

  auto it2 = tensor_core_info_.matrix_abc_.find(SimplifyName(call_->name));
  CHECK(it2 != tensor_core_info_.matrix_abc_.end()) << "Cannot find matrix info for " << call_->name;
  buffer_node_->data = Variable::make(Handle(), call_->name);
  buffer_node_->name = call_->name;
  std::string name = it2->second;
  if (name == MATRIX_C) {
    name = MMA_C;
  }
  buffer_node_->scope = "wmma." + name;
  buffer_node_->dtype = data_type_;
  buffer_node_->strides = strides;
  buffer_node_->shape = shape;
  buffer_node_->data_alignment = 1;
  buffer_node_->elem_offset = Simplify(elem_offset);
  buffer_node_->offset_factor = 1;
  Buffer buffer(buffer_node_);

  NodePtr<TensorNode> tensor_node = make_node<TensorNode>();
  tensor_node->value_index = key_.value_index;
  tensor_node->op = Downcast<Operation>(key_.f);
  tensor_node->shape = shape;
  tensor_node->dtype = data_type_;
  Tensor tensor(tensor_node);

  Array<Expr> args;
  for (size_t i = 0; i < call_->args.size(); ++i) {
    auto arg = call_->args[i];
    arg = DeleteThreadIdx().Mutate(arg);
    arg = Simplify(arg);

    args.push_back(arg);
    args.push_back(shape[i]);
  }
  tuple_ = Call::make(Handle(), air::ir::intrinsic::tvm_tuple, args, Call::Intrinsic);
  node_ = {buffer, tensor};
}

Stmt EmitTensorCoreHelper::MakeLoadTransform() {
  key_ = air::ir::TensorKey{data_for_load_.op->func, data_for_load_.op->value_index};
  call_ = data_for_load_.call;
  buffer_node_ = data_for_load_.node;
  data_type_ = call_->type;

  PrepareDataCore();
  Buffer buffer = Downcast<Buffer>(node_[0]);
  Stmt stmt = Evaluate::make(Call::make(
    Handle(), air::ir::intrinsic::tvm_load_matrix_sync,
    {buffer->data, tensor_core_info_.warp_tile_.m, tensor_core_info_.warp_tile_.n, tensor_core_info_.warp_tile_.k,
     Simplify(buffer->elem_offset), data_for_load_.src, data_for_load_.stride, data_for_load_.major},
    Call::Intrinsic));
  return AttrStmt::make(node_, "buffer_bind_scope", tuple_, stmt);
}

Stmt EmitTensorCoreHelper::MakeStoreTransform() {
  key_ = air::ir::TensorKey{data_for_store_.call->func, data_for_store_.call->value_index};
  call_ = data_for_store_.call;
  buffer_node_ = data_for_store_.node;
  data_type_ = call_->type;

  PrepareDataCore();
  Buffer buffer = Downcast<Buffer>(node_[0]);
  Stmt stmt = Evaluate::make(Call::make(
    Handle(), air::ir::intrinsic::tvm_store_matrix_sync,
    {buffer->data, tensor_core_info_.warp_tile_.m, tensor_core_info_.warp_tile_.n, tensor_core_info_.warp_tile_.k,
     buffer->elem_offset, data_for_store_.dst, data_for_store_.stride, StringImm::make(ROW_MAJOR)},
    Call::Intrinsic));
  return AttrStmt::make(node_, "buffer_bind_scope", tuple_, stmt);
}

Stmt EmitTensorCoreHelper::MakeFillTransform() {
  key_ = air::ir::TensorKey{data_for_fill_.call->func, data_for_fill_.call->value_index};
  call_ = data_for_fill_.call;
  buffer_node_ = data_for_fill_.node;
  data_type_ = call_->type;

  PrepareDataCore();
  Buffer buffer = Downcast<Buffer>(node_[0]);
  Stmt stmt = Evaluate::make(Call::make(Handle(), air::ir::intrinsic::tvm_fill_fragment,
                                        {buffer->data, tensor_core_info_.warp_tile_.m, tensor_core_info_.warp_tile_.n,
                                         tensor_core_info_.warp_tile_.k, buffer->elem_offset, data_for_fill_.op->value},
                                        Call::Intrinsic));
  return AttrStmt::make(node_, "buffer_bind_scope", tuple_, stmt);
}

Stmt EmitTensorCoreHelper::MakeSyncTransform() {
  bool is_cast = false;
  if (data_for_sync_.a.as<Call>()) {
    auto call_a = data_for_sync_.a.as<Call>();
    key_ = air::ir::TensorKey{call_a->func, call_a->value_index};
    call_ = call_a;
    buffer_node_ = data_for_sync_.node_a;
    data_type_ = call_->type;
    is_cast = true;
  } else if (data_for_sync_.a.as<Cast>()) {
    auto cast_a = data_for_sync_.a.as<Cast>();
    auto call_a = cast_a->value.as<Call>();
    CHECK(call_a);
    key_ = air::ir::TensorKey{call_a->func, call_a->value_index};
    call_ = call_a;
    buffer_node_ = data_for_sync_.node_a;
    data_type_ = call_->type;
    is_cast = true;
  }

  PrepareDataCore();

  auto tuple_a = tuple_;
  auto node_a = node_;

  if (data_for_sync_.b.as<Call>()) {
    auto call_b = data_for_sync_.b.as<Call>();
    key_ = air::ir::TensorKey{call_b->func, call_b->value_index};
    call_ = call_b;
    buffer_node_ = data_for_sync_.node_b;
    data_type_ = call_->type;
    is_cast = false;
  } else if (data_for_sync_.b.as<Cast>()) {
    auto cast_b = data_for_sync_.b.as<Cast>();
    auto call_b = cast_b->value.as<Call>();
    CHECK(call_b);
    key_ = air::ir::TensorKey{call_b->func, call_b->value_index};
    call_ = call_b;
    buffer_node_ = data_for_sync_.node_b;
    data_type_ = call_->type;
    is_cast = true;
  }

  PrepareDataCore();

  auto tuple_b = tuple_;
  auto node_b = node_;

  auto call_c = data_for_sync_.c.as<Call>();
  CHECK(call_c);
  key_ = air::ir::TensorKey{call_c->func, call_c->value_index};
  call_ = call_c;
  buffer_node_ = data_for_sync_.node_c;
  data_type_ = call_->type;

  PrepareDataCore();

  auto tuple_c = tuple_;
  auto node_c = node_;

  Buffer buffer_a(data_for_sync_.node_a);
  Buffer buffer_b(data_for_sync_.node_b);
  Buffer buffer = Downcast<Buffer>(node_c[0]);

  Stmt stmt = Evaluate::make(Call::make(Handle(), air::ir::intrinsic::tvm_mma_sync,
                                        {buffer->data, buffer->elem_offset, buffer_a->data, buffer_a->elem_offset,
                                         buffer_b->data, buffer_b->elem_offset, buffer->data, buffer->elem_offset},
                                        Call::Intrinsic));

  stmt = AttrStmt::make(node_c, "buffer_bind_scope", tuple_c, stmt);
  stmt = AttrStmt::make(node_b, "buffer_bind_scope", tuple_b, stmt);
  stmt = AttrStmt::make(node_a, "buffer_bind_scope", tuple_a, stmt);

  std::string cast_mode = CAST_MODE_1;
  if (is_cast) {
    stmt = AttrStmt::make(Expr("INFO"), CAST_FLAG, StringImm::make(cast_mode), stmt);
  }

  return stmt;
}

class AddMmaAttrFlag : public air::ir::IRMutator {
 public:
  explicit AddMmaAttrFlag(TensorCoreInfo t) : tt(t) {}
  ~AddMmaAttrFlag() override = default;

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) override {
    Stmt stmt = IRMutator::Mutate_(op, s);
    if (op->attr_key == air::ir::attr::realize_scope) {
      auto node = op->node.as<OperationNode>();
      if (node != nullptr) {
        if (!tt.frag_reg_.count(node->name)) {
          return stmt;
        }

        auto it = tt.matrix_abc_.find(SimplifyName(node->name));
        CHECK(it != tt.matrix_abc_.end()) << "Cannot find matrix info for " << node->name;
        std::string name = it->second;
        if (name == MATRIX_C) {
          name = MMA_C;
        }

        auto matrix_abc = "wmma." + name;
        Stmt body = Mutate(op->body);
        return AttrStmt::make(op->node, op->attr_key, matrix_abc, body);
      }
    }
    return stmt;
  }

 private:
  TensorCoreInfo tt;
};

class TensorCoreInterfaceEmit : public IRMutator {
 public:
  explicit TensorCoreInterfaceEmit(TensorCoreInfo &info, ScopInfo &scop_info)
      : tensor_core_info_(info), scop_info_(scop_info) {}

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) {
    auto key = op->attr_key;
    if (key == FRAGMENT_A) {
      tensor_core_info_.fragment_axis_begin_ = true;
      tensor_core_info_.is_fragment_m_ = true;
    } else if (key == FRAGMENT_B) {
      tensor_core_info_.fragment_axis_begin_ = true;
      tensor_core_info_.is_fragment_n_ = true;
    } else if ((key == MATRIX_A) || (key == MATRIX_B) || (key == MATRIX_C) || (key == WARP_MARKER)) {
      tensor_core_info_.fragment_axis_begin_ = false;
      tensor_core_info_.core_area_ = true;
      Stmt stmt;
      if ((key == MATRIX_A) || (key == MATRIX_B)) {
        load_stmt_ = true;
        stmt = IRMutator::Mutate_(op, s);
        load_stmt_ = false;
      } else if (key == MATRIX_C) {
        store_stmt_ = true;
        stmt = IRMutator::Mutate_(op, s);
        store_stmt_ = false;
      } else if (key == WARP_MARKER) {
        sync_stmt_ = true;
        stmt = IRMutator::Mutate_(op, s);
        sync_stmt_ = false;
      }

      stmt = DeleteUselessFor().Mutate(stmt);
      tensor_core_info_.core_area_ = false;
      return stmt;
    }

    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Provide *op, const Stmt &s) {
    Stmt stmt = IRMutator::Mutate_(op, s);
    if (tensor_core_info_.core_area_) {
      if (load_stmt_) {
        return EmitLoadStmt(stmt);
      } else if (store_stmt_) {
        return EmitStoreStmt(stmt);
      } else if (sync_stmt_) {
        return EmitComputeStmt(stmt);
      } else {
        CHECK(false) << "tensor core stmt fail";
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const For *op, const Stmt &s) {
    if (tensor_core_info_.fragment_axis_begin_) {
      tensor_core_info_.fragment_axis_begin_ = false;
      Stmt stmt = IRMutator::Mutate_(op, s);
      auto op = stmt.as<For>();
      CHECK(op);

      if (tensor_core_info_.is_fragment_m_) {
        tensor_core_info_.is_fragment_m_ = false;
        tensor_core_info_.fragment_m_ = op->extent;
      } else if (tensor_core_info_.is_fragment_n_) {
        tensor_core_info_.is_fragment_n_ = false;
        tensor_core_info_.fragment_n_ = op->extent;
      }
      return stmt;
    }

    return IRMutator::Mutate_(op, s);
  }

  Stmt EmitLoadStmt(Stmt stmt) {
    auto op_new = stmt.as<Provide>();
    CHECK(op_new);
    const Call *call_value = op_new->value.as<Call>();
    CHECK(call_value != nullptr) << "Can only load fragment from a buffer";

    auto left_expr = MakeLeftCallFromProvide(op_new);
    auto left_call = left_expr.as<Call>();
    CHECK(left_call != nullptr) << "make right part call failed!";

    auto it = tensor_core_info_.strides_.find(call_value->name);
    CHECK(it != tensor_core_info_.strides_.end()) << "Cannot find stride for " << call_value->name;
    auto strides = it->second;
    CHECK_GE(strides.size(), 2);
    Expr stride = strides[strides.size() - 2];

    std::string call_name = op_new->func->func_name();
    Expr src = Call::make(call_value->type, "&", {op_new->value}, Call::Extern);

    Expr matrix_major;
    auto iter2 = tensor_core_info_.matrix_major_.find(SimplifyName(call_name));
    CHECK(iter2 != tensor_core_info_.matrix_major_.end()) << "Can not determine matrix major for " << call_name;
    if (iter2->second == COL_MAJOR) {
      matrix_major = StringImm::make(COL_MAJOR);
    } else if (iter2->second == ROW_MAJOR) {
      matrix_major = StringImm::make(ROW_MAJOR);
    } else {
      LOG(FATAL) << "invalid matrix major for " << call_name;
    }

    NodePtr<BufferNode> buffer_node = make_node<BufferNode>();
    EmitTensorCoreHelper helper(tensor_core_info_);
    helper.SetDataForLoad(src, stride, matrix_major, left_call, op_new, buffer_node);
    return helper.MakeLoadTransform();
  }

  Stmt EmitComputeStmt(Stmt stmt) {
    static int serial_number = MMA_FILL_STMT_SERIAL;

    if (serial_number == MMA_SYNC_STMT_SERIAL) {
      serial_number = MMA_FILL_STMT_SERIAL;
      auto op = stmt.as<Provide>();
      auto left_expr = MakeLeftCallFromProvide(op);
      Type type = scop_info_.user_config_.GetDataType(op->func->func_name());
      auto *add = op->value.as<Add>();
      CHECK(add) << "format error of bmm";
      auto mul = akg::common::SplitCast(add->b, type).as<Mul>();
      CHECK(mul) << "format error of bmm";

      auto load_a_expr = akg::common::SplitCast(mul->a, type);
      auto load_b_expr = akg::common::SplitCast(mul->b, type);

      Expr a = load_a_expr;
      Expr b = load_b_expr;
      Expr c = left_expr;

      NodePtr<BufferNode> buffer_node_a = make_node<BufferNode>();
      NodePtr<BufferNode> buffer_node_b = make_node<BufferNode>();
      NodePtr<BufferNode> buffer_node_c = make_node<BufferNode>();

      EmitTensorCoreHelper helper(tensor_core_info_);
      helper.SetDataForSync(a, b, c, buffer_node_a, buffer_node_b, buffer_node_c);
      return helper.MakeSyncTransform();
    } else if (serial_number == MMA_FILL_STMT_SERIAL) {
      serial_number = MMA_SYNC_STMT_SERIAL;
      auto op = stmt.as<Provide>();
      auto left_expr = MakeLeftCallFromProvide(op);
      auto left_call = left_expr.as<Call>();
      CHECK(left_call != nullptr) << "make right part call failed";

      if (op->value.as<FloatImm>() != nullptr || op->value.as<IntImm>() != nullptr) {
        NodePtr<BufferNode> buffer_node = make_node<BufferNode>();
        EmitTensorCoreHelper helper(tensor_core_info_);
        helper.SetDataForFill(op, left_call, buffer_node);
        return helper.MakeFillTransform();
      } else {
        CHECK(false) << "mma init stmt format error";
      }
    }

    return Stmt();
  }

  Stmt EmitStoreStmt(Stmt stmt) {
    auto op = stmt.as<Provide>();
    CHECK(op);

    auto lh_expr = MakeLeftCallFromProvide(op);
    auto lh_call = lh_expr.as<Call>();
    CHECK(lh_call != nullptr) << "make right part call failed!";

    auto it = tensor_core_info_.strides_.find(lh_call->name);
    CHECK(it != tensor_core_info_.strides_.end()) << "Cannot find stride for " << lh_call->name;
    auto strides = it->second;
    CHECK_GE(strides.size(), 2);
    Expr stride = strides[strides.size() - 2];

    Expr dst = lh_expr;
    dst = Call::make(Handle(), "&", {dst}, Call::Extern);

    auto call = op->value.as<Call>();
    NodePtr<BufferNode> buffer_node = make_node<BufferNode>();
    EmitTensorCoreHelper helper(tensor_core_info_);
    helper.SetDataForStore(dst, stride, call, buffer_node);
    return helper.MakeStoreTransform();
  }

  Expr MakeLeftCallFromProvide(const Provide *op) {
    std::string name = op->func->func_name();
    Type type = scop_info_.user_config_.GetDataType(name);
    Expr dst = Call::make(type, name, op->args, Call::Halide, op->func, 0);
    return dst;
  }

 private:
  TensorCoreInfo &tensor_core_info_;
  ScopInfo &scop_info_;
  bool load_stmt_{false};
  bool store_stmt_{false};
  bool sync_stmt_{false};
};

class CheckCast : public IRVisitor {
 public:
  explicit CheckCast() {}
  using IRVisitor::Visit_;

  void Visit_(const AttrStmt *op) final {
    if (op->attr_key == CAST_FLAG) {
      std::string mode = op->value.as<StringImm>()->value;
      if (mode == CAST_MODE_1) {
        origin_type_ = Float(32);
        cast_type_ = Float(16);
      }
      is_cast_ = true;
      IRVisitor::Visit_(op);
      return;
    }
    IRVisitor::Visit_(op);
  }

  void Visit_(const Call *op) final {
    if (op->is_intrinsic(air::ir::intrinsic::tvm_mma_sync)) {
      CHECK_EQ(op->args.size(), 8U);
      Expr arg2 = op->args[2];
      Expr arg4 = op->args[4];
      const Variable *a2 = arg2.as<Variable>();
      CHECK(a2);
      const Variable *a4 = arg4.as<Variable>();
      CHECK(a4);
      cast_tensors_.insert(SimplifyName(a2->name_hint));
      cast_tensors_.insert(SimplifyName(a4->name_hint));
    }
    IRVisitor::Visit_(op);
  }

  bool IsCastAdapt() { return is_cast_; }
  friend class CollectInfoToAdaptCast;

 private:
  Type origin_type_;
  Type cast_type_;
  bool is_cast_{false};
  std::set<std::string> cast_tensors_;
};

class CollectInfoToAdaptCast : public IRVisitor {
 public:
  explicit CollectInfoToAdaptCast(CheckCast &check_cast)
      : origin_type_(check_cast.origin_type_),
        cast_type_(check_cast.cast_type_),
        cast_tensors_(check_cast.cast_tensors_) {}
  using IRVisitor::Visit_;

  void Visit_(const AttrStmt *op) final {
    if (op->attr_key == GMREAD_FLAG) {
      is_global_to_shared_ = true;
      IRVisitor::Visit_(op);
      is_global_to_shared_ = false;
      return;
    }
    IRVisitor::Visit_(op);
  }

  void Visit_(const Provide *op) final {
    if (is_global_to_shared_) {
      global_to_shared_.insert(op);
    }
    IRVisitor::Visit_(op);
  }

  void Visit_(const Realize *op) final {
    std::string name = op->func->func_name();
    if (IsEndsWith(name, SHARE_SUFFIX) && cast_tensors_.count(SimplifyName(name))) {
      realize_need_cast_shared_.insert(name);
    } else if (IsEndsWith(name, LOCAL_SUFFIX) && cast_tensors_.count(SimplifyName(name))) {
      realize_need_cast_local_.insert(name);
    }
    IRVisitor::Visit_(op);
  }

  friend class AdaptCast;

 private:
  Type origin_type_;
  Type cast_type_;
  bool is_global_to_shared_{false};
  std::set<std::string> cast_tensors_;

  std::set<const Provide *> global_to_shared_;
  std::set<std::string> realize_need_cast_shared_;
  std::set<std::string> realize_need_cast_local_;
};

class AdaptCast : public IRMutator {
 public:
  explicit AdaptCast(CollectInfoToAdaptCast &info)
      : realize_need_cast_shared_(info.realize_need_cast_shared_),
        realize_need_cast_local_(info.realize_need_cast_local_),
        global_to_shared_(info.global_to_shared_),
        origin_type_(info.origin_type_),
        cast_type_(info.cast_type_) {}

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key == air::ir::attr::buffer_bind_scope) {
      Array<NodeRef> arr = Downcast<Array<NodeRef>>(op->node);
      CHECK_EQ(arr.size(), 2U);
      const BufferNode *buffer = arr[0].as<BufferNode>();
      const TensorNode *tensor = arr[1].as<TensorNode>();
      const Call *tuple = op->value.as<Call>();
      CHECK(buffer && tensor);
      CHECK(tuple);
      if (realize_need_cast_local_.count(buffer->name)) {
        NodePtr<BufferNode> buffer_node = make_node<BufferNode>();
        buffer_node->data = buffer->data;
        buffer_node->name = buffer->name;
        buffer_node->scope = buffer->scope;
        buffer_node->dtype = cast_type_;
        buffer_node->shape = buffer->shape;
        buffer_node->strides = buffer->strides;
        buffer_node->data_alignment = buffer->data_alignment;
        buffer_node->elem_offset = buffer->elem_offset;
        buffer_node->offset_factor = buffer->offset_factor;

        Buffer buffer_new(buffer_node);
        NodePtr<TensorNode> tensor_node = make_node<TensorNode>();
        tensor_node->value_index = tensor->value_index;
        tensor_node->op = tensor->op;
        tensor_node->shape = tensor->shape;
        tensor_node->dtype = cast_type_;
        Tensor tensor_new(tensor_node);

        Array<NodeRef> node = {buffer_new, tensor_new};
        Stmt body = this->Mutate(op->body);
        return AttrStmt::make(node, op->attr_key, op->value, body);
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    std::string tensor_name = op->func->func_name();
    Stmt stmt = IRMutator::Mutate_(op, s);
    op = stmt.as<Realize>();
    if (op != nullptr) {
      if (!realize_need_cast_shared_.count(tensor_name) && !realize_need_cast_local_.count(tensor_name)) {
        return stmt;
      }

      return Realize::make(op->func, op->value_index, cast_type_, op->bounds, op->condition, op->body);
    }
    return stmt;
  }

  Stmt Mutate_(const Provide *op, const Stmt &s) final {
    if (global_to_shared_.count(op)) {
      auto value = op->value;
      auto call = value.as<Call>();
      CHECK(call);
      CHECK(call->type == origin_type_);
      value = Cast::make(cast_type_, value);
      return Provide::make(op->func, op->value_index, value, op->args);
    }
    return IRMutator::Mutate_(op, s);
  }

 private:
  std::set<std::string> realize_need_cast_shared_;
  std::set<std::string> realize_need_cast_local_;
  std::set<const Provide *> global_to_shared_;
  Type origin_type_;
  Type cast_type_;
};

class AdaptCastDesignOne : public IRMutator {
 public:
  explicit AdaptCastDesignOne(TensorCoreInfo &info) : cast_tensors_(info.cast_tensors_) {}

  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    std::string tensor_name = op->func->func_name();
    Stmt stmt = IRMutator::Mutate_(op, s);
    op = stmt.as<Realize>();
    if (op != nullptr) {
      if (!cast_tensors_.count(tensor_name)) {
        return stmt;
      }

      return Realize::make(op->func, op->value_index, Float(16), op->bounds, op->condition, op->body);
    }
    return stmt;
  }

 private:
  std::unordered_set<std::string> cast_tensors_;
};

class ModifySizeOfLocal : public IRMutator {
 public:
  explicit ModifySizeOfLocal(TensorCoreInfo &info) : info_(info) {
    m_size_ = Expr(info_.warp_tile_.m);
    m_size_ = Mul::make(m_size_, info_.fragment_m_.defined() ? info_.fragment_m_ : make_const(Int(32), 1));
    n_size_ = Expr(info_.warp_tile_.n);
    n_size_ = Mul::make(n_size_, info_.fragment_n_.defined() ? info_.fragment_n_ : make_const(Int(32), 1));
  }
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key == air::ir::attr::buffer_bind_scope) {
      Array<NodeRef> arr = Downcast<Array<NodeRef>>(op->node);
      CHECK_EQ(arr.size(), 2U);
      const BufferNode *buffer = arr[0].as<BufferNode>();
      const TensorNode *tensor = arr[1].as<TensorNode>();
      const Call *tuple = op->value.as<Call>();
      CHECK(buffer && tensor);
      CHECK(tuple);
      NodePtr<BufferNode> buffer_node = make_node<BufferNode>();
      buffer_node->data = buffer->data;
      buffer_node->name = buffer->name;
      buffer_node->scope = buffer->scope;
      buffer_node->dtype = buffer->dtype;

      auto old_shape = buffer->shape;
      size_t len = old_shape.size();
      CHECK_GE(len, 2);

      std::string base_name = SimplifyName(buffer->name);
      auto matrix = info_.matrix_abc_[base_name];
      auto major = info_.matrix_major_[base_name];

      int mod_index = -1;
      Expr shape_mod;
      bool is_c_matrix = false;

      if (matrix == MATRIX_A) {
        if (major == ROW_MAJOR) {
          mod_index = len - 2;
        } else if (major == COL_MAJOR) {
          mod_index = len - 1;
        }
        shape_mod = m_size_;
      } else if (matrix == MATRIX_B) {
        if (major == ROW_MAJOR) {
          mod_index = len - 1;
        } else if (major == COL_MAJOR) {
          mod_index = len - 2;
        }
        shape_mod = n_size_;
      } else if (matrix == MATRIX_C) {
        is_c_matrix = true;
      }

      Array<Expr> new_shape;
      if (!is_c_matrix) {
        for (size_t i = 0; i < len; ++i) {
          if (i == static_cast<size_t>(mod_index)) {
            CHECK(shape_mod.defined());
            new_shape.push_back(shape_mod);
            continue;
          }
          new_shape.push_back(old_shape[i]);
        }
        buffer_node->shape = new_shape;

      } else {
        int len = buffer->shape.size();
        new_shape = ModifyCShape(buffer, len);
        buffer_node->shape = new_shape;
      }

      Array<Expr> strides;
      for (size_t i = 1; i < new_shape.size(); ++i) {
        Expr stride = IntImm::make(Int(32), 1);
        for (size_t j = new_shape.size() - 1; j >= i; --j) {
          stride = Mul::make(stride, new_shape[j]);
        }
        strides.push_back(stride);
      }
      strides.push_back(make_const(Int(32), 1));

      buffer_node->strides = strides;
      buffer_node->data_alignment = buffer->data_alignment;

      // elem_offset need modify now
      auto old_args = tuple->args;
      Array<Expr> new_args;
      if (!is_c_matrix) {
        size_t mod_index_arg = 2 * mod_index + 1;
        for (size_t i = 0; i < old_args.size(); ++i) {
          if (i == mod_index_arg) {
            new_args.push_back(shape_mod);
            continue;
          }
          new_args.push_back(old_args[i]);
        }
      } else {
        // C Matrix modify
        size_t mod_index_n = 2 * (len - 1) + 1;
        size_t mod_index_m = 2 * (len - 2) + 1;
        for (size_t i = 0; i < old_args.size(); ++i) {
          if (i == mod_index_n) {
            new_args.push_back(n_size_);
          } else if (i == mod_index_m) {
            new_args.push_back(m_size_);
          } else {
            new_args.push_back(old_args[i]);
          }
        }
      }

      Array<Expr> call_args;
      for (size_t i = 0; i < new_args.size();) {
        call_args.push_back(new_args[i]);
        i += 2;
      }

      Expr elem_offset_new = IntImm::make(Int(32), 0);
      auto min_bound = info_.min_bounds_[buffer->name];
      CHECK(min_bound.defined()) << "min_bound should be defined";
      CHECK_EQ(call_args.size(), min_bound.size());
      for (size_t i = 0; i < min_bound.size(); i++) {
        elem_offset_new = Add::make(elem_offset_new, Mul::make(strides[i], Sub::make(call_args[i], min_bound[i])));
      }

      buffer_node->elem_offset = elem_offset_new;
      buffer_node->offset_factor = buffer->offset_factor;

      Buffer buffer_new(buffer_node);
      NodePtr<TensorNode> tensor_node = make_node<TensorNode>();
      tensor_node->value_index = tensor->value_index;
      tensor_node->op = tensor->op;
      tensor_node->shape = new_shape;
      tensor_node->dtype = tensor->dtype;
      Tensor tensor_new(tensor_node);

      Array<NodeRef> node = {buffer_new, tensor_new};

      auto tuple_new =
        Call::make(tuple->type, tuple->name, new_args, tuple->call_type, tuple->func, tuple->value_index);

      Stmt body = this->Mutate(op->body);
      return AttrStmt::make(node, op->attr_key, tuple_new, body);
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    std::string tensor_name = op->func->func_name();
    Stmt stmt = IRMutator::Mutate_(op, s);
    op = stmt.as<Realize>();
    if (op != nullptr) {
      if (!info_.frag_reg_.count(tensor_name)) {
        return stmt;
      }

      std::string base_name = SimplifyName(tensor_name);
      auto matrix = info_.matrix_abc_[base_name];
      auto major = info_.matrix_major_[base_name];

      Region new_bounds;
      size_t len = op->bounds.size();
      CHECK_GE(len, 2) << "bounds size should be greater than 2";

      int mod_index = -1;

      if (matrix == MATRIX_A) {
        if (major == ROW_MAJOR) {
          mod_index = len - 2;
        } else if (major == COL_MAJOR) {
          mod_index = len - 1;
        }
        new_bounds = ModifyAbRegion(op, mod_index, m_size_);
      } else if (matrix == MATRIX_B) {
        if (major == ROW_MAJOR) {
          mod_index = len - 1;
        } else if (major == COL_MAJOR) {
          mod_index = len - 2;
        }
        new_bounds = ModifyAbRegion(op, mod_index, n_size_);
      } else if (matrix == MATRIX_C) {
        new_bounds = ModifyCRegion(op, len);
      }
      return Realize::make(op->func, op->value_index, op->type, new_bounds, op->condition, op->body);
    }
    return stmt;
  }

  Region ModifyAbRegion(const Realize *op, int mod_index, Expr mod_size) {
    Region new_bounds;
    for (size_t i = 0; i < op->bounds.size(); ++i) {
      if (i == static_cast<size_t>(mod_index)) {
        new_bounds.push_back(Range::make_by_min_extent(op->bounds[i]->min, mod_size));
        continue;
      } else {
        new_bounds.push_back(op->bounds[i]);
      }
    }
    return new_bounds;
  }

  Region ModifyCRegion(const Realize *op, int len) {
    Region new_bounds;
    for (size_t i = 0; i < op->bounds.size(); ++i) {
      if (i == static_cast<size_t>(len - 1)) {
        new_bounds.push_back(Range::make_by_min_extent(op->bounds[i]->min, n_size_));
        continue;
      } else if (i == static_cast<size_t>(len - 2)) {
        new_bounds.push_back(Range::make_by_min_extent(op->bounds[i]->min, m_size_));
        continue;
      } else {
        new_bounds.push_back(op->bounds[i]);
      }
    }
    return new_bounds;
  }
  Array<Expr> ModifyCShape(const BufferNode *op, int len) {
    Array<Expr> new_shape;
    for (size_t i = 0; i < op->shape.size(); ++i) {
      if (i == static_cast<size_t>(len - 1)) {
        CHECK(n_size_.defined());
        new_shape.push_back(n_size_);
        continue;
      } else if (i == static_cast<size_t>(len - 2)) {
        CHECK(m_size_.defined());
        new_shape.push_back(m_size_);
        continue;
      } else {
        new_shape.push_back(op->shape[i]);
      }
    }
    return new_shape;
  }

 private:
  TensorCoreInfo info_;
  Expr m_size_;
  Expr n_size_;
};

class ModifyTheLocalOffset : public IRMutator {
 public:
  explicit ModifyTheLocalOffset(TensorCoreInfo &info) : info_(info) {}

  Expr Mutate_(const Call *op, const Expr &e) final {
    if (op->is_intrinsic(air::ir::intrinsic::tvm_fill_fragment)) {
      CHECK_EQ(op->args.size(), 6U);
      Array<Expr> args = op->args;
      auto a0 = args[0].as<Variable>();
      CHECK(a0);
      std::string cur_tensor_name = a0->name_hint;
      std::string cur_base_name = SimplifyName(cur_tensor_name);

      auto a4 = args[4];
      a4 = ChangeTensorIndex(a4, cur_base_name);

      Array<Expr> new_args;
      for (unsigned int i = 0; i < args.size(); ++i) {
        if (i == 4) {
          new_args.push_back(a4);
          continue;
        }
        new_args.push_back(args[i]);
      }
      return Call::make(op->type, op->name, new_args, op->call_type, op->func, op->value_index);

    } else if (op->is_intrinsic(air::ir::intrinsic::tvm_load_matrix_sync)) {
      CHECK_EQ(op->args.size(), 8U);
      Array<Expr> args = op->args;
      auto a0 = args[0].as<Variable>();
      CHECK(a0);
      std::string cur_tensor_name = a0->name_hint;
      std::string cur_base_name = SimplifyName(cur_tensor_name);
      auto a4 = args[4];
      a4 = ChangeTensorIndex(a4, cur_base_name);

      Array<Expr> new_args;
      for (unsigned int i = 0; i < args.size(); ++i) {
        if (i == 4) {
          new_args.push_back(a4);
          continue;
        }
        new_args.push_back(args[i]);
      }
      return Call::make(op->type, op->name, new_args, op->call_type, op->func, op->value_index);

    } else if (op->is_intrinsic(air::ir::intrinsic::tvm_store_matrix_sync)) {
      CHECK_EQ(op->args.size(), 8U);
      Array<Expr> args = op->args;
      auto a0 = args[0].as<Variable>();
      CHECK(a0);
      std::string cur_tensor_name = a0->name_hint;
      std::string cur_base_name = SimplifyName(cur_tensor_name);
      auto a4 = args[4];
      a4 = ChangeTensorIndex(a4, cur_base_name);

      Array<Expr> new_args;
      for (unsigned int i = 0; i < args.size(); ++i) {
        if (i == 4) {
          new_args.push_back(a4);
          continue;
        }
        new_args.push_back(args[i]);
      }
      return Call::make(op->type, op->name, new_args, op->call_type, op->func, op->value_index);

    } else if (op->is_intrinsic(air::ir::intrinsic::tvm_mma_sync)) {
      CHECK_EQ(op->args.size(), 8U);
      Array<Expr> args = op->args;
      auto a0 = args[0].as<Variable>();
      CHECK(a0);
      std::string a0_name = a0->name_hint;
      std::string a0_base_name = SimplifyName(a0_name);
      auto a1 = args[1];
      a1 = ChangeTensorIndex(a1, a0_base_name);

      auto a2 = args[2].as<Variable>();
      CHECK(a2);
      std::string a2_name = a2->name_hint;
      std::string a2_base_name = SimplifyName(a2_name);
      auto a3 = args[3];
      a3 = ChangeTensorIndex(a3, a2_base_name);

      auto a4 = args[4].as<Variable>();
      CHECK(a4);
      std::string a4_name = a4->name_hint;
      std::string a4_base_name = SimplifyName(a4_name);
      auto a5 = args[5];
      a5 = ChangeTensorIndex(a5, a4_base_name);

      auto a6 = args[6].as<Variable>();
      CHECK(a6);
      std::string a6_name = a6->name_hint;
      std::string a6_base_name = SimplifyName(a6_name);
      auto a7 = args[7];
      a7 = ChangeTensorIndex(a7, a6_base_name);

      Array<Expr> new_args;
      new_args.push_back(args[0]);
      new_args.push_back(a1);
      new_args.push_back(args[2]);
      new_args.push_back(a3);
      new_args.push_back(args[4]);
      new_args.push_back(a5);
      new_args.push_back(args[6]);
      new_args.push_back(a7);

      return Call::make(op->type, op->name, new_args, op->call_type, op->func, op->value_index);
    } else {
      return IRMutator::Mutate_(op, e);
    }
  }

 private:
  Expr ChangeTensorIndex(Expr e, std::string name) {
    auto matrix_map_info = info_.matrix_abc_;
    if ((matrix_map_info[name] == MATRIX_A) || (matrix_map_info[name] == MATRIX_B)) {
      if (e.as<Variable>()) {
        return e;
      }

      if (e.as<IntImm>()) {
        CHECK_EQ(e.as<IntImm>()->value, 0) << "A B matrix index should be 0";
        return e;
      }

      if (e.as<Mul>()) {
        auto mul = e.as<Mul>();
        auto a = mul->a;
        auto b = mul->b;
        CHECK(b.as<IntImm>()) << "A B matrix index format error";
        return a;
      }
      CHECK(false) << "A B matrix index error";

    } else if (matrix_map_info[name] == MATRIX_C) {
      if (e.as<Variable>()) {
        return e;
      }

      if (e.as<IntImm>()) {
        CHECK_EQ(e.as<IntImm>()->value, 0) << "C matrix index should be 0";
        return e;
      }

      if (e.as<Add>()) {
        auto add = e.as<Add>();
        auto a = add->a;
        auto b = add->b;
        CHECK(a.as<Mul>()) << "A B matrix index format error";
        auto mul = a.as<Mul>();
        auto mul_a = mul->a;
        auto mul_b = mul->b;
        CHECK(mul_b.as<IntImm>()) << "C matrix index mul format error";
        CHECK(info_.fragment_n_.defined());
        a = Mul::make(mul_a, info_.fragment_n_);
        if (b.as<Mul>()) {
          auto b_mul = b.as<Mul>();
          auto b_a = b_mul->a;
          auto b_b = b_mul->b;
          CHECK(b_b.as<IntImm>()) << "C matrix index b_b mul format error";
          b = b_a;
        }
        e = Add::make(a, b);
        return e;
      }

      if (e.as<Mul>()) {
        auto mul = e.as<Mul>();
        auto a = mul->a;
        auto b = mul->b;
        CHECK(b.as<IntImm>()) << "C matrix index format error";
        return a;
      }
      CHECK(false) << "C matrix index error";
    }

    return e;
  }
  TensorCoreInfo info_;
};

class DeleteUselessAttr : public IRMutator {
 public:
  explicit DeleteUselessAttr() {}
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if ((op->attr_key == GMREAD_FLAG) || (op->attr_key == MATRIX_A) || (op->attr_key == MATRIX_B) ||
        (op->attr_key == MMA_C) || (op->attr_key == MMA_SYNC) || (op->attr_key == FRAGMENT_A) ||
        (op->attr_key == FRAGMENT_B)) {
      return IRMutator::Mutate(op->body);
    }
    return IRMutator::Mutate_(op, s);
  }
};

Stmt EmitForTensorCoreDesignOne(Stmt stmt, TensorCoreInfo &info) {
  AdaptCastDesignOne adapt(info);
  stmt = adapt.Mutate(stmt);
  return stmt;
}

bool CheckTileValid(Tile tile, TensorCoreInfo &info) {
  if (tile.m == 16 && tile.n == 16 && tile.k == 4) {
    info.wmma_scope_ = "akg";
    return true;
  }
  if (tile.m == 16 && tile.n == 16 && tile.k == 8) {
    info.wmma_scope_ = "akg";
    return true;
  }
  if (tile.m == 32 && tile.n == 32 && tile.k == 4) {
    info.wmma_scope_ = "akg";
    return true;
  }
  if (tile.m == 16 && tile.n == 16 && tile.k == 16) {
    info.wmma_scope_ = "nvcuda";
    return true;
  }
  if (tile.m == 8 && tile.n == 32 && tile.k == 16) {
    info.wmma_scope_ = "nvcuda";
    return true;
  }
  if (tile.m == 32 && tile.n == 8 && tile.k == 16) {
    info.wmma_scope_ = "nvcuda";
    return true;
  }
  return false;
}

void PrepareDataForTensorCore(TensorCoreInfo &info, ScopInfo &scop_info) {
  auto binds = scop_info.user_config_.GetBind();

  auto thread_cfg = scop_info.user_config_.GetThreadConfig();
  CHECK(thread_cfg) << "thread config is null";
  int tx = thread_cfg->GetX().second;
  int ty = thread_cfg->GetY().second;
  int tz = thread_cfg->GetZ().second;

  if (scop_info.user_config_.GetEnableOneDimThread()) {
    tx = tx * ty * tz;
    ty = 1;
    tz = 1;
  }

  for (auto i : binds) {
    if (!i.first.defined()) continue;
    if (!i.second.defined()) continue;
    auto t = i.first;
    auto b = i.second;

    std::string name = t->op->name;

    air::ir::TensorKey key{t->op, t->value_index};
    Region bounds;
    if (bounds.empty()) {
      for (auto j : t->shape) {
        bounds.push_back(Range::make_by_min_extent(Expr(0), j));
      }
    }

    info.bounds_[key] = bounds;

    Array<Expr> strides;
    for (size_t i = 1; i < b->shape.size(); ++i) {
      Expr stride = IntImm::make(Int(32), 1);
      for (size_t j = b->shape.size() - 1; j >= i; --j) {
        stride = Mul::make(stride, b->shape[j]);
      }
      strides.push_back(stride);
    }
    strides.push_back(make_const(Int(32), 1));
    info.strides_[name] = strides;
  }

  auto tile_size = scop_info.analysis_result_.GetTileSizes();
  CHECK_GE(tile_size.size(), 3) << "tile size should be greater to 3";
  int len = tile_size.size();
  info.warp_tile_.m = tile_size[len - 3].c0_tiling_size;
  info.warp_tile_.n = tile_size[len - 2].c0_tiling_size;
  info.warp_tile_.k = tile_size[len - 1].c0_tiling_size;

  bool result = CheckTileValid(info.warp_tile_, info);
  CHECK(result) << "tile set is not valid!";

  info.thread_tile_.m = info.warp_tile_.m / tx;
  info.thread_tile_.n = tx / 2;
  info.thread_tile_.k = tile_size[2].c0_tiling_size / tz;

  info.matrix_abc_ = scop_info.analysis_result_.GetMatrixMatmulMap();
  info.matrix_major_ = scop_info.analysis_result_.GetMatrixMatmulMajor();

  for (auto &i : info.matrix_abc_) {
    info.frag_reg_.insert(i.first + LOCAL_SUFFIX);
  }

  info.warp_threads_y_ = 32 / tx;
  info.warp_threads_x_ = tx;
}

Stmt EmitForTensorCore(Stmt stmt, TensorCoreInfo &info, ScopInfo &scop_info) {
  CheckTensorCoreValid check;
  check.Visit(stmt);
  if (!check.IsValid()) {
    return stmt;
  }
  PrepareDataForTensorCore(info, scop_info);
  stmt = AddMmaAttrFlag(info).Mutate(stmt);
  stmt = TensorCoreInterfaceEmit(info, scop_info).Mutate(stmt);

  stmt = ModifySizeOfLocal(info).Mutate(stmt);
  stmt = ModifyTheLocalOffset(info).Mutate(stmt);
  // stmt = DeleteUselessAttr().Mutate(stmt);

  if (scop_info.analysis_result_.GetBatchAxisNumForMatmul()) {
    auto batch_axis_num = scop_info.analysis_result_.GetBatchAxisNumForMatmul();
    stmt = AttrStmt::make(Expr(""), "batch_axis_num", make_const(Int(32), batch_axis_num), stmt);
  }

  // add tensor core plan two attr
  if (scop_info.user_config_.GetEnableTensorCore()) {
    if (scop_info.user_config_.GetEnableTensorCoreUsePoly()) {
      stmt = AttrStmt::make(Expr(""), "pragma_tensor_core", StringImm::make(TENSOR_CORE_MODE_TWO), stmt);
      stmt = AttrStmt::make(Expr("INFO"), "wmma_scope", StringImm::make(info.wmma_scope_), stmt);
    } else {
      stmt = AttrStmt::make(Expr(""), "pragma_tensor_core", StringImm::make(TENSOR_CORE_MODE_ONE), stmt);
    }
  }

  return stmt;
}
}  // namespace poly
}  // namespace ir
}  // namespace akg
