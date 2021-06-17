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
#include "dump.h"

namespace akg {
void DumpHeader(std::ofstream &of, const std::string &str) {
  of << std::endl << ">>>>>>>>>> " << str << " <<<<<<<<<<" << std::endl;
}

void DumpIRAttr(const std::string &kernel_name, const IrAttrInfo &attr, size_t index) {
  if (getenv(GetDumpIRFlag().c_str()) == nullptr) return;
  std::ofstream of;
  of.open("stitch_info/" + kernel_name + "_stitch.log", std::ios::app);
  if (!of.is_open()) return;
  DumpHeader(of, "IrAttrInfo" + std::to_string(index));
  of << "dims:" << attr.dims << std::endl;
  of << "grid_dims:" << attr.grid_dims << std::endl;
  of << "block_dims:" << attr.block_dims << std::endl;
  of << "attrs:" << attr.attrs << std::endl;
  of << "broadcast_size:" << attr.broadcast_size << std::endl;
  of << "elemwise_size:" << attr.elemwise_size << std::endl;
  of.close();
}

void DumpStitchInfo(const std::string &kernel_name, StitchAttrInfo &store_attr,
                    std::unordered_map<std::string, StitchBufferInfo> &stitch_buffer_map,
                    std::unordered_map<std::string, StitchBufferInfo> &buf_within_op_map,
                    std::vector<std::string> &allocate_revoke) {
  if (getenv(GetDumpIRFlag().c_str()) == nullptr) return;
  std::ofstream of;
  of.open("stitch_info/" + kernel_name + "_stitch.log", std::ios::app);
  if (!of.is_open()) return;
  DumpHeader(of, "StitchAttrInfo");
  of << "broadcast_size: " << store_attr.broadcast_size << std::endl;
  of << "type_array: ";
  for (const auto &a : store_attr.type_array) {
    std::string type;
    switch (a) {
      case StitchOpType::Elem:
        type = "Elem";
        break;
      case StitchOpType::Broadcast:
        type = "Broadcast";
        break;
      case StitchOpType::Reduce2D_X:
        type = "Reduce2D_X";
        break;
      case StitchOpType::All_Reduce:
        type = "All_Reduce";
        break;
      case StitchOpType::Reduce2D_Y:
        type = "Reduce2D_Y ";
        break;
      default:
        CHECK(0) << "Unknow stitch op type";
    }
    of << type << " ";
  }
  of << std::endl;

  DumpHeader(of, "stitch_buffer_map");
  for (const auto &kv : stitch_buffer_map) {
    of << kv.first << std::endl;
    of << kv.second << std::endl;
  }
  DumpHeader(of, "buf_within_op_map");
  for (const auto &kv : buf_within_op_map) {
    of << kv.first << std::endl;
    of << kv.second << std::endl;
  }
  DumpHeader(of, "allocate_revoke");
  for (const auto &a : allocate_revoke) {
    of << a << std::endl;
  }
  of.close();
}

void DumpStmt2File(const std::string &file_name, const Stmt &stmt) {
  if (getenv(GetDumpIRFlag().c_str()) == nullptr) return;
  std::ofstream of(file_name);
  if (of) {
    of << stmt << std::endl;
    of.close();
  }
}

void DumpBuildInfo(const BuildInfo &info) {
  if (getenv(GetDumpIRFlag().c_str()) == nullptr) return;
  auto dir_name = !info.opt.stitch
                    ? info.kernel_name + "_composite"
                    : "stitch_info/" + info.kernel_name + "_stitch_" + std::to_string(info.opt.stitch_ir_idx_);
  std::ofstream of(dir_name + "/composite.log", std::ios::app);
  DumpHeader(of, "BuildInfo");
  of << info;
}

class DumpToJsonVisitor : public IRVisitor {
 public:
  explicit DumpToJsonVisitor(const Map<std::string, NodeRef> &info) : build_info_(info) {}
  ~DumpToJsonVisitor() override = default;

  Map<std::string, NodeRef> Dump(const Stmt &stmt) {
    Map<std::string, NodeRef> json_map;
    json_map.Set("composite", Expr(1));
    json_map.Set("op", GetValueFromBuildInfo("op"));
    json_map.Set("process", GetValueFromBuildInfo("process"));
    // Initialize json inputs and outputs
    InitInputsOutputs();
    // Fill json op desc
    IRVisitor::Visit(stmt);
    json_map.Set("op_desc", op_descs_);
    // Fill json inputs and outputs
    FillInputsOutputs();
    json_map.Set("input_desc", input_desc_);
    json_map.Set("output_desc", output_desc_);
    return json_map;
  }

  void Visit_(const AttrStmt *op) final {
    op_desc_ = {};
    op_attr_ = {};
    if (op->node.as<StrMapNode>() != nullptr) {
      op_attr_ = Downcast<Map<std::string, NodeRef>>(op->node);
    }
    op_desc_.Set("attr", ReArrangeOpAttr());
    Visit(op->body);
    op_descs_.push_back(op_desc_);
  }

  void Visit_(const Provide *op) final {
    auto call = op->value.as<Call>();
    CHECK(call != nullptr);
    auto args = call->args;
    op_desc_.Set("name", Expr(call->name));

    // Gather json op-desc
    Array<Array<Map<std::string, NodeRef>>> input_desc;
    for (size_t i = 0; i < args.size(); ++i) {
      Map<std::string, NodeRef> input;
      if (auto c = args[i].as<Call>()) {
        auto input_name = c->name;
        input.Set("tensor_name", Expr(input_name));
        input.Set("format", GetFormatFromAttr(input_name));
        input.Set("data_type", Expr(type2string(c->type)));
        input.Set("shape", c->args);
        // Gather json inputs
        if (io_.find(input_name) != io_.end()) {
          io_[input_name] = input;
        }
      } else {
        input.Set("tensor_name", Expr("value_input_" + std::to_string(i)));
        input.Set("format", Expr("DefaultFormat"));
        input.Set("data_type", Expr(type2string(args[i].type())));
        Array<Expr> shape{Expr(1)};
        input.Set("shape", shape);
        input.Set("value", args[i]);
      }
      input_desc.push_back({input});
    }
    op_desc_.Set("input_desc", input_desc);

    CHECK(op->func.defined());
    Array<Map<std::string, NodeRef>> output_desc;
    Map<std::string, NodeRef> output;
    auto output_name = op->func->func_name();
    output.Set("tensor_name", Expr(output_name));
    output.Set("format", GetFormatFromAttr(output_name));
    output.Set("data_type", Expr(type2string(call->type)));
    output.Set("shape", op->args);
    // Gather json outputs
    if (io_.find(output_name) != io_.end()) {
      io_[output_name] = output;
    }
    output_desc.push_back(output);
    op_desc_.Set("output_desc", output_desc);
  }

 private:
  void InitInputsOutputs() {
    auto input_names = Downcast<Array<Expr>>(GetValueFromBuildInfo("input_names"));
    for (const auto &name : input_names) {
      auto it = name.as<StringImm>();
      CHECK(it != nullptr);
      input_names_.push_back(it->value);
      io_[it->value] = {};
    }

    auto output_names = Downcast<Array<Expr>>(GetValueFromBuildInfo("output_names"));
    for (const auto &name : output_names) {
      auto it = name.as<StringImm>();
      CHECK(it != nullptr);
      output_names_.push_back(it->value);
      io_[it->value] = {};
    }
  }

  void FillInputsOutputs() {
    for (const auto &name : input_names_) {
      if (io_.find(name) == io_.end()) {
        LOG(WARNING) << "Input name " << name << " is not found in stmt.";
      } else {
        input_desc_.push_back({io_[name]});
      }
    }

    for (const auto &name : output_names_) {
      if (io_.find(name) == io_.end()) {
        LOG(WARNING) << "Output name " << name << " is not found in stmt.";
      } else {
        output_desc_.push_back(io_[name]);
      }
    }
  }

  Array<Map<std::string, NodeRef>> ReArrangeOpAttr() {
    Array<Map<std::string, NodeRef>> op_attr;
    for (const auto &it : op_attr_) {
      Map<std::string, NodeRef> attr;
      attr.Set("name", Expr(it.first));
      attr.Set("value", it.second);
      op_attr.push_back(attr);
    }
    return op_attr;
  }

  NodeRef GetFormatFromAttr(const std::string &name) {
    auto format_key = CreateDataFormatKey(name);
    if (op_attr_.find(format_key) != op_attr_.end()) {
      return op_attr_[format_key];
    }
    return Expr("DefaultFormat");
  }

  NodeRef GetValueFromBuildInfo(const std::string &key) {
    CHECK(build_info_.find(key) != build_info_.end()) << "Key " << key << " not found in build info " << build_info_;
    return build_info_[key];
  }

  const Map<std::string, NodeRef> &build_info_;                    // passed in from outside
  std::vector<std::string> input_names_;                           // json inputs name
  std::vector<std::string> output_names_;                          // json outputs name
  Map<std::string, NodeRef> op_attr_;                              // attr of current op
  Map<std::string, NodeRef> op_desc_;                              // current op in json["op_desc"]
  Array<Map<std::string, NodeRef>> op_descs_;                      // json["op_desc"]
  std::unordered_map<std::string, Map<std::string, NodeRef>> io_;  // inputs, outputs map
  Array<Array<Map<std::string, NodeRef>>> input_desc_;             // json["input_desc"]
  Array<Map<std::string, NodeRef>> output_desc_;                   // json["output_desc"]
};

Map<std::string, NodeRef> DumpToJson(const Stmt &stmt, const Map<std::string, NodeRef> &info) {
  CHECK(stmt.defined());
  DumpToJsonVisitor visitor(info);
  return visitor.Dump(stmt);
}
}  // namespace akg
