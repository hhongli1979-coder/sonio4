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

inline void VisitBufferVar(const Var& var, DataType dtype) {
  auto buffer = const_cast<Variable*>(var.get());
  DataType storage_dtype = (dtype == Bool() ? Int(8) : dtype);
  TypeAnnotationType type_annotation = PointerType(PrimType(storage_dtype));
  buffer->type_annotation = type_annotation;
}

void IRConverter::Visit_(const Allocate* op) {
  VisitBufferVar(op->buffer_var, op->type);
  IRVisitor::Visit_(op);
}
void IRConverter::Visit_(const AttrStmt* op) {
  this->Visit_(op->node);
  IRVisitor::Visit_(op);
}
void IRConverter::Visit_(const Block* op) {
  auto block = const_cast<Block*>(op);
  auto array = op->seq;
  std::vector<Stmt> seq;
  FlattenBlock(op->first, &seq);
  FlattenBlock(op->rest, &seq);
  Array<Stmt> new_seq = seq;
  block->seq = std::move(new_seq);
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
  VisitArray(this, op->body);
}

void IRConverter::Visit_(const ExternOpNode* op) {
  VisitArray(this, op->inputs);
  VisitArray(this, op->input_placeholders);
  VisitArray(this, op->output_placeholders);
  this->Visit_(op->body);
}

void IRConverter::Visit_(const HybridOpNode* op) {
  for (auto& item : op->input_buffers_) {
    this->Visit_(item.second.as<BufferNode>());
  }
  for (auto& item : op->output_buffers_) {
    this->Visit_(item.second.as<BufferNode>());
  }
  this->Visit_(op->body);
}

void IRConverter::Visit_(const PlaceholderOpNode* op) {
  return;
}

void IRConverter::Visit_(const ScanOpNode* op) {
  VisitArray(this, op->init);
  VisitArray(this, op->update);
  VisitArray(this, op->state_placeholder);
  VisitArray(this, op->inputs);
}

void IRConverter::IRConverter::Visit_(const TensorComputeOpNode* op) {
  this->Visit_(op->intrin);
  VisitArray(this, op->inputs);
}

void IRConverter::Visit_(const BufferNode* op) { VisitBufferVar(op->data, op->dtype); }

void IRConverter::Visit_(const IterVarNode* op) {
  this->Visit_(op->dom);
  this->Visit_(op->var);
}

void IRConverter::Visit_(const RangeNode* op) {
  this->Visit_(op->min);
  this->Visit_(op->extent);
}

void IRConverter::Visit_(const TensorNode* op) { this->Visit_(op->op); }

void IRConverter::Visit_(const TensorIntrinNode* op) {
  for (auto& item : op->buffers) {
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