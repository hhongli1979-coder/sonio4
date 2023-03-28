/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file tir_mutator.cc
 * \brief Visit all nodes in IR and add tvm 0.8 attributes to the nodes.
 */

/*
 * 2023.03.25 - Add TVM 0.8 attributes to the node and conversion pass for exporting TVM 0.8 IR.
 */
#include "tir_mutator.h"

#include "ir_util.h"

namespace air {
namespace ir {
template <typename T>
inline void VisitArray(IRConverter* m, const Array<T>& arr) {
  for (size_t i = 0; i < arr.size(); ++i) {
    m->Visit_(arr[i]);
  }
}
template <typename T>
inline void VisitMap(IRConverter* m, const Map<std::string, T>& source_map,
                     Map<String, T>& dist_map) {
  for (auto& item : source_map) {
    auto key = item.first;
    auto node = item.second;
    m->Visit_(node);
    String str = key;
    dist_map.Set(str, node);
  }
}

template <typename T>
inline void VisitOperationCommon(IRConverter* m, const T* op) {
  auto copy_on_write = const_cast<T*>(op);
  copy_on_write->name_str = op->name;
  copy_on_write->tag_str = op->tag;
  VisitMap(m, copy_on_write->attrs, copy_on_write->attrs_);
}

inline void VisitBufferVar(const Var& var, DataType dtype) {
  auto copy_on_write_buffer = const_cast<Variable*>(var.get());
  copy_on_write_buffer->name_hint_str = var->name_hint;
  DataType storage_dtype = (dtype == Bool() ? Int(8) : dtype);
  TypeAnnotationType type_annotation = PointerType(PrimType(storage_dtype));
  copy_on_write_buffer->type_annotation = type_annotation;
}

void IRConverter::Visit_(const Allocate* op) {
  VisitBufferVar(op->buffer_var, op->type);
  IRVisitor::Visit_(op);
}
void IRConverter::Visit_(const AttrStmt* op) {
  auto copy_on_write_op = const_cast<AttrStmt*>(op);
  copy_on_write_op->attr_key_str = op->attr_key;
  this->Visit_(op->node);
  IRVisitor::Visit_(op);
}
void IRConverter::Visit_(const Block* op) {
  auto copy_on_write_block = const_cast<Block*>(op);
  auto array = op->seq;
  std::vector<Stmt> seq;
  FlattenBlock(op->first, &seq);
  FlattenBlock(op->rest, &seq);
  Array<Stmt> new_seq = seq;
  copy_on_write_block->seq = std::move(new_seq);
}

void IRConverter::Visit_(const Call* op) { IRVisitor::Visit_(op); }

void IRConverter::Visit_(const Load* op) {
  VisitBufferVar(op->buffer_var, op->type);
  IRVisitor::Visit_(op);
}
void IRConverter::Visit_(const Store* op) {
  VisitBufferVar(op->buffer_var, op->value.type());
  IRVisitor::Visit_(op);
}

void IRConverter::Visit_(const Provide* op) { IRVisitor::Visit_(op); }
void IRConverter::Visit_(const Prefetch* op) { IRVisitor::Visit_(op); }
void IRConverter::Visit_(const Realize* op) { IRVisitor::Visit_(op); }

void IRConverter::Visit_(const StringImm* op) {
  auto copy_on_write_op = const_cast<StringImm*>(op);
  copy_on_write_op->value_str = op->value;
}

void IRConverter::Visit_(const Variable* op) {
  auto copy_on_write_op = const_cast<Variable*>(op);
  copy_on_write_op->name_hint_str = op->name_hint;
}

void IRConverter::Visit_(const FunctionRef& op) {
  if (op->IsInstance<PlaceholderOpNode>()) {
    this->Visit_(op.as<PlaceholderOpNode>());
  } else if (op->IsInstance<TensorComputeOpNode>()) {
    this->Visit_(op.as<TensorComputeOpNode>());
  } else if (op->IsInstance<ComputeOpNode>()) {
    this->Visit_(op.as<ComputeOpNode>());
  } else if (op->IsInstance<ScanOpNode>()) {
    this->Visit_(op.as<ScanOpNode>());
  } else if (op->IsInstance<ExternOpNode>()) {
    this->Visit_(op.as<ExternOpNode>());
  }
}

void IRConverter::Visit_(const ComputeOpNode* op) {
  VisitOperationCommon(this, op);
  VisitArray(this, op->body);
}

void IRConverter::Visit_(const ExternOpNode* op) {
  VisitOperationCommon(this, op);
  VisitArray(this, op->inputs);
  VisitArray(this, op->input_placeholders);
  VisitArray(this, op->output_placeholders);
  this->Visit_(op->body);
}

void IRConverter::Visit_(const HybridOpNode* op) {
  VisitOperationCommon(this, op);
  auto copy_on_write_hybrid_op = const_cast<HybridOpNode*>(op);
  for (auto& item : copy_on_write_hybrid_op->input_buffers_) {
    this->Visit_(item.second.as<BufferNode>());
  }
  for (auto& item : copy_on_write_hybrid_op->output_buffers_) {
    this->Visit_(item.second.as<BufferNode>());
  }
  this->Visit_(op->body);
}

void IRConverter::Visit_(const PlaceholderOpNode* op) {
  VisitOperationCommon(this, op);
  return;
}

void IRConverter::Visit_(const ScanOpNode* op) {
  VisitOperationCommon(this, op);
  VisitArray(this, op->init);
  VisitArray(this, op->update);
  VisitArray(this, op->state_placeholder);
  VisitArray(this, op->inputs);
}

void IRConverter::IRConverter::Visit_(const TensorComputeOpNode* op) {
  VisitOperationCommon(this, op);
  this->Visit_(op->intrin);
  VisitArray(this, op->inputs);
}

void IRConverter::Visit_(const BufferNode* op) { VisitBufferVar(op->data, op->dtype); }

void IRConverter::Visit_(const IterVarNode* op) {
  auto copy_on_write_op = const_cast<IterVarNode*>(op);
  copy_on_write_op->thread_tag_str = op->thread_tag;
  this->Visit_(op->dom);
  this->Visit_(op->var);
}

void IRConverter::Visit_(const RangeNode* op) {
  this->Visit_(op->min);
  this->Visit_(op->extent);
}

void IRConverter::Visit_(const TensorNode* op) { this->Visit_(op->op); }

void IRConverter::Visit_(const TensorIntrinNode* op) {
  auto copy_on_write_tensor_intrin = const_cast<TensorIntrinNode*>(op);
  auto copy_on_write_buffer = copy_on_write_tensor_intrin->buffers;
  for (auto& item : copy_on_write_buffer) {
    this->Visit_(item.as<BufferNode>());
  }
  this->Visit_(op->op);
  VisitArray(this, op->inputs);
  VisitArray(this, op->scalar_params);
  this->Visit_(op->body);
  this->Visit_(op->reduce_init);
  this->Visit_(op->reduce_update);
}

void IRConverter::Visit_(const ObjectRef& f) {
  if (f.get()->IsInstance<ExprNode>()) {
    this->Visit(GetRef<Expr>(f.as<ExprNode>()));
  } else if (f.get()->IsInstance<StmtNode>()) {
    this->Visit(GetRef<Stmt>(f.as<StmtNode>()));
  } else if (f.get()->IsInstance<IterVarNode>()) {
    this->Visit_(f.as<IterVarNode>());
  } else if (f.get()->IsInstance<TensorNode>()) {
    this->Visit_(f.as<TensorNode>());
  } else if (f.get()->IsInstance<FunctionBaseNode>()) {
    this->Visit_(GetRef<FunctionRef>(f.as<FunctionBaseNode>()));
  } else if (f.get()->IsInstance<BufferNode>()) {
    this->Visit_(f.as<BufferNode>());
  }
}

void IRConverter::FlattenBlock(const Stmt& s, std::vector<Stmt>* res) {
  if (const Block* op = s.as<Block>()) {
    FlattenBlock(op->first, res);
    FlattenBlock(op->rest, res);
  } else {
    this->Visit(s);
    res->emplace_back(s);
  }
}
void IR_Conversion(const ObjectRef& f) { IRConverter().Visit_(f); }
}  // namespace ir

}  // namespace air