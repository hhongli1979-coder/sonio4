/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include <sstream>
#include <pass/utils.h>
#include "build_module.h"
#include "composite/util.h"
#include "composite/parser.h"
#include "composite/optimize/optimize.h"
#include "composite/block_fusion.h"
#include "composite/stitch_fusion.h"
#include "composite/dump.h"
#include "composite/sync_process.h"
#include "dimension_peeling.h"
#include "codegen/pass_mgr.h"

namespace akg {
namespace {
constexpr auto kBlockIdxX = "blockIdx.x";
constexpr auto kThreadExtent = "thread_extent";
}  // namespace

void DumpLowerData(const LowerData &data) {
  std::stringstream ss;

  ss << "args: " << std::endl;
  for (auto arg : data.args_) {
    ss << arg << std::endl;
  }

  ss << "arg_list_0: " << std::endl;
  for (auto arg_list : data.arg_list_0_) {
    ss << arg_list << std::endl;
  }

  ss << "binds: " << std::endl;
  for (auto iter : data.binds_) {
    ss << iter.first << ": " << iter.second << std::endl;
  }

  ss << "binds_0: " << std::endl;
  for (auto iter : data.binds_0_) {
    ss << iter.first << ": " << iter.second << std::endl;
  }

  std::cout << ss.str();
}

class Emitter : public IRVisitor {
 public:
  Emitter(BuildOpt &opt) : opt_(opt) {}

 private:
  void Visit_(const AttrStmt *op) override {
    if (op->attr_key == "attrs") {
      op_attrs_ = Downcast<Map<std::string, NodeRef>>(op->node);
      Visit(op->body);
      op_attrs_ = {};
    } else {
      IRVisitor::Visit_(op);
    }
  }
  void Visit_(const Provide *op) override {
    CHECK(op->value.as<Call>());
    auto call = op->value.as<Call>();
    auto op_name = call->name;
    auto inputs = call->args;
    Array<NodeRef> real_input;
    for (const auto &input : inputs) {
      if (auto c = input.as<Call>()) {
        if (opt_.tensor_map.count(c->func) == 0) {
          Tensor t = placeholder(c->args, c->type, c->name);
          opt_.tensor_map[c->func] = t;
        }
        real_input.push_back(opt_.tensor_map[c->func]);
      } else {
        real_input.push_back(input);
      }
    }
    if (op_name == "MatMul") {
      op_name = "BatchMatMul";
    }
    const auto *topi_f = air::runtime::Registry::Get(op_name);
    if (topi_f == nullptr && opt_.target != "") {
      std::string target = opt_.target;
      target[0] = std::toupper(target[0]);
      topi_f = air::runtime::Registry::Get(target + op_name);
    }
    CHECK(topi_f) << "Akg topi has no op: " << op_name;
    if (op_name == "Reshape") {  // reshape's attr may have shape [-1], it will cause error.
      op_attrs_.Set("shape", op->args);
    }
    Tensor t = (*topi_f)(real_input, op_attrs_);
    if (op_name == "Assign") {
      EmitAssign(t, inputs[0]);
    }

    opt_.tensor_map[op->func] = t;
  }

  void EmitAssign(Tensor &t, const Expr &input) {
    // copy out to bind_input, bind_input is used to bind input[0]
    // d = Assign(a, b), bind_input = d, input0 = bind_input
    auto bind_input = compute(
      t->shape, [&](const Array<Var> &indices) { return t(indices); },
      "assign_tensor_" + std::to_string(assign_count_));
    opt_.tensor_map[bind_input->op] = bind_input;
    opt_.sch_only.emplace_back(bind_input);
    opt_.inplaces[bind_input->op] = input;
    assign_count_++;
  }

 private:
  BuildOpt &opt_;
  Map<std::string, NodeRef> op_attrs_;
  int assign_count_{0};
};

void CollectBinds(BuildInfo &info) {
  for (const auto &kv : info.opt.inplaces) {
    CHECK(info.opt.tensor_map.count(kv.first)) << kv.first->func_name() << " not in tensor map";
    CHECK(info.opt.tensor_map.count(kv.second.as<Call>()->func))
      << kv.second.as<Call>()->func->func_name() << " not in tensor map";
    auto first = info.opt.tensor_map[kv.first];
    auto second = info.opt.tensor_map[kv.second.as<Call>()->func];
    auto buf = decl_buffer(second->shape, second->dtype, second->op->name);
    info.in_binds.Set(first, buf);
    info.in_binds.Set(second, buf);
  }
}

void ProcessSames(BuildOpt &opt) {
  // b = func(a)
  // c = InplaceAssign(x, y, b)     c = b
  // d = InplaceAssign(i, j, c)     d = c
  bool changed = true;
  while (!opt.sames.empty() && changed) {
    changed = false;
    for (auto it = opt.sames.begin(); it != opt.sames.end();) {
      if (opt.tensor_map.count(it->second)) {
        opt.tensor_map[it->first] = opt.tensor_map[it->second];
        it = opt.sames.erase(it);
        changed = true;
      } else {
        ++it;
      }
    }
  }
}

void CollectInputs(BuildInfo &info) {
  for (const auto &input : info.input_names) {
    auto iter =
      std::find_if(info.opt.tensor_map.begin(), info.opt.tensor_map.end(),
                   [&input](const std::pair<const FunctionRef, Tensor> &kv) { return kv.first->func_name() == input; });
    CHECK(iter != info.opt.tensor_map.end()) << "input Tensor " << input << " not built.";
    LOG(INFO) << "input: " << input << " " << iter->second;
    info.args.push_back(iter->second);
  }
}

void CollectOutputsAndComputes(BuildInfo &info) {
  int count = 0;
  for (const auto &output : info.output_names) {
    auto iter = std::find_if(
      info.opt.tensor_map.begin(), info.opt.tensor_map.end(),
      [&output](const std::pair<const FunctionRef, Tensor> &kv) { return kv.first->func_name() == output; });
    CHECK(iter != info.opt.tensor_map.end()) << "output Tensor " << output << " not built.";
    LOG(INFO) << "output: " << output << " " << iter->second;
    info.tensors.push_back(iter->second);
    if (!info.opt.fakeout.count(iter->first)) {
      info.args.push_back(iter->second);
    } else {
      auto name = "fake_" + std::to_string(count);
      count++;
      Tensor t = placeholder(iter->second->shape, iter->second->dtype, name);
      info.args.push_back(t);
    }
  }
  for (const auto &inplace_itr : info.opt.inplaces) {
    auto iter = std::find_if(info.opt.tensor_map.begin(), info.opt.tensor_map.end(),
                             [&inplace_itr](std::pair<const FunctionRef, Tensor> &kv) {
                               return kv.first->func_name() == inplace_itr.first->func_name();
                             });
    if (std::find_if(info.tensors.begin(), info.tensors.end(),
                     [&iter](const Tensor &t) { return t == iter->second; }) == info.tensors.end()) {
      info.tensors.push_back(iter->second);
    }
  }
}

void CollectSchOnlyComputes(BuildInfo &info) {
  for (const auto &tensor : info.opt.sch_only) {
    info.tensors.push_back(tensor);
  }
}

void CollectIsolatedInplaceTensor(BuildOpt &opt) {
  // tensors which have never be used before is isolated and not be created,
  // so we should create them after emit.
  for (const auto &kv : opt.inplaces) {
    auto c = kv.second.as<Call>();
    if (opt.tensor_map.find(c->func) == opt.tensor_map.end()) {
      opt.tensor_map[c->func] = placeholder(c->args, c->type, c->name);
    }
  }
}

void CollectBuildInfo(BuildInfo &info) {
  DumpBuildInfo(info);
  CollectIsolatedInplaceTensor(info.opt);
  CollectBinds(info);
  ProcessSames(info.opt);
  CollectInputs(info);
  CollectOutputsAndComputes(info);
  CollectSchOnlyComputes(info);
  DumpBuildInfo(info);
}

void ExtractBuildInfo(const picojson::value &input_json, BuildInfo &info) {
  CHECK(input_json.is<picojson::object>());
  // 1. make stmt by input_json
  auto stmt = Parse(input_json, info);
  // 2. optimize stmt
  stmt = Optimize(stmt, info);
  if (info.opt.tuning) {
    return;
  }
  // 3. emit stmt by topi
  Emitter(info.opt).Visit(stmt);
  // 4. collect build info: args, compute, binds
  CollectBuildInfo(info);
}

akg::BuildConfig GetConfig() {
  akg::BuildConfig config = akg::BuildConfig::Current();
  CHECK(config.defined());
  config->dump_pass_ir = getenv(GetDumpIRFlag().c_str()) != nullptr;
  return config;
}

Stmt String2LowerStmtSimple(const StringImm *json_str, const Map<std::string, NodeRef> &attrs, bool poly,
                            bool buffer_stitch, bool fold_dim, std::vector<size_t> &split_index) {
  CHECK(json_str);
  picojson::value v = String2Json(json_str->value);
  BuildInfo info;
  info.opt.stitch = buffer_stitch;
  info.opt.fold_dim = fold_dim;
  info.opt.enable_dump = false;
  ExtractBuildInfo(v, info);
  std::string sch_name = GetSchedule(info.tensors);
  const auto *sch_create = air::runtime::Registry::Get("select_cuda_scheduler");
  CHECK(sch_create != nullptr);
  Schedule sch = (*sch_create)(info.tensors, sch_name, poly);
  auto config = GetConfig();
  Array<NodeRef> args, shape_vars, arg_list_0;
  Map<Tensor, Buffer> binds, binds_0;
  auto stmt = LowerStmt(sch, info.args, shape_vars, info.kernel_name + "_check", info.in_binds, attrs, false, poly,
                        false, "cuda", config, &args, &arg_list_0, &binds, &binds_0, &split_index, true);
  return Downcast<Stmt>(stmt);
}

NodeRef CompositeWithJsonToFunc(const std::string &json_str, Map<std::string, NodeRef> attrs) {
  picojson::value v = String2Json(json_str);
  BuildInfo info;
  ExtractBuildInfo(v, info);
  Array<Operation> ops;
  std::for_each(info.tensors.begin(), info.tensors.end(), [&ops](const Tensor &t) { ops.push_back(t->op); });
  Schedule sch = create_schedule(ops);
  auto config = GetConfig();
  if (attrs.find("kernel_name") != attrs.end()) {
    CHECK(attrs["kernel_name"]->IsInstance<StringImm>());
    info.kernel_name = attrs["kernel_name"].as<StringImm>()->value;
  }
  Array<NodeRef> shape_vars;
  auto build_rst =
    akg::BuildToFunc(sch, info.args, shape_vars, info.kernel_name, info.in_binds, attrs, true, "cce", config);
  CHECK(build_rst.defined());
  return std::move(build_rst);
}

Module CompositeWithJsonGpu(const std::string &json_str, const Map<std::string, NodeRef> &attrs, bool poly) {
  picojson::value v = String2Json(json_str);
  BuildInfo info;
  ExtractBuildInfo(v, info);
  const auto *build_func = air::runtime::Registry::Get("akg_build_gpu_module");
  CHECK(build_func != nullptr);
  std::string sch = GetSchedule(info.tensors);
  return (*build_func)(info.tensors, info.args, sch, info.kernel_name, attrs, poly, info.in_binds);
}

Module CompositeWithJson(const std::string &json_str, const Map<std::string, NodeRef> &attrs, bool poly) {
  if (GetProcess(json_str) == "cuda") {
    return CompositeWithJsonGpu(json_str, attrs, poly);
  }
  auto build_rst = CompositeWithJsonToFunc(json_str, attrs);
  return BuildToModule(build_rst);
}

NodeRef CompositeLower(const std::string &json_str, const Map<std::string, NodeRef> &attrs) {
  picojson::value v = String2Json(json_str);
  BuildInfo info;
  ExtractBuildInfo(v, info);
  Array<Operation> ops;
  std::for_each(info.tensors.begin(), info.tensors.end(), [&ops](const Tensor &t) { ops.push_back(t->op); });
  Schedule sch = create_schedule(ops);
  auto config = GetConfig();
  bool tuning = attrs.find("tuning") != attrs.end();
  std::string target = "cce";
  if (GetProcess(json_str) == "cuda") {
    target = "cuda";
  }
  Array<NodeRef> shape_vars;

  if (attrs.find("ret_mode") != attrs.end()) {
    // This is used during auto tuning.
    if (attrs["ret_mode"]->IsInstance<IntImm>() && attrs["ret_mode"].as<IntImm>()->value == 1) {
      auto feature = std::vector<float>();
      // Set last arg to true to get pure stmt.
      auto stmt = Downcast<Stmt>(akg::Lower(sch, info.args, shape_vars, info.kernel_name, info.in_binds, attrs, false,
                                            true, false, target, config, true));
      // Return args as well to get binds through get_binds api in python.
      return Array<NodeRef>({stmt, info.args});
    }
  }

  return akg::Lower(sch, info.args, shape_vars, info.kernel_name, info.in_binds, attrs, false, true, tuning, target,
                    config);
}

std::vector<std::string> GetNames(const Array<NodeRef> &io) {
  std::vector<std::string> names;
  for (const auto &arg : io) {
    CHECK(arg.as<StringImm>());
    auto arg_name = arg.as<StringImm>()->value;
    names.emplace_back(arg_name);
  }
  return names;
}

Array<NodeRef> ReorderArgs(const Array<NodeRef> &inputs, const Array<NodeRef> &outputs, const Array<NodeRef> &all_args,
                           std::unordered_map<std::string, NodeRef> &outputs2args) {
  // reorder args_list, now args_list satisfies: op1_input op2_input ... op1_output op2_output ...
  // suppose all args info from original json satisfies this order
  Array<NodeRef> input_args, ordered_args;
  std::map<std::string, std::vector<NodeRef>> vmap;
  std::vector<std::string> inputs_name = GetNames(inputs);
  std::vector<std::string> outputs_name = GetNames(outputs);
  for (auto arg : all_args) {
    auto buffer = arg.as<BufferNode>();
    CHECK(buffer) << "arg must be a BufferNode";
    if (std::find(inputs_name.begin(), inputs_name.end(), buffer->name) != std::end(inputs_name)) {
      if (vmap.find(buffer->name) == vmap.end()) {
        input_args.push_back(arg);
        vmap[buffer->name] = {};
      }
      vmap[buffer->name].push_back(arg);
    }
  }
  // input_args is not ordered as args list, should make it first.
  CHECK(inputs_name.size() == input_args.size());
  for (const auto &input : inputs_name) {
    for (const auto &arg : input_args) {
      if (arg.as<BufferNode>()->name == input) {
        ordered_args.push_back(arg);
        break;
      }
    }
  }
  // output args keep order as origin output
  for (const auto &output : outputs_name) {
    if (outputs2args.find(output) != outputs2args.end()) {
      ordered_args.push_back(outputs2args[output]);
    }
  }
  return ordered_args;
}

class ElimDuplicateInputs : public IRMutator {
 public:
  explicit ElimDuplicateInputs(const Array<NodeRef> &inputs) { names_ = GetNames(inputs); }
  Stmt Run(Stmt &stmt) {
    is_mutate_ = false;
    static_cast<void>(Mutate(stmt));
    is_mutate_ = true;
    return Mutate(stmt);
  }

 private:
  Expr Mutate_(const Load *op, const Expr &e) final {
    Var var = op->buffer_var;
    auto name = var->name_hint;
    if (std::find(names_.begin(), names_.end(), name) != names_.end()) {
      auto it = vars_.find(name);
      if (it != vars_.end()) {
        if (is_mutate_) return Load::make(op->type, it->second, this->Mutate(op->index), op->predicate);
      } else {
        vars_[name] = var;
      }
    }
    return IRMutator::Mutate_(op, e);
  }

  Stmt Mutate_(const Store *op, const Stmt &s) final {
    Var var = op->buffer_var;
    auto name = var->name_hint;
    if (std::find(names_.begin(), names_.end(), name) != names_.end()) {
      auto it = vars_.find(name);
      if (it != vars_.end()) {
        if (is_mutate_) return Store::make(it->second, this->Mutate(op->value), this->Mutate(op->index), op->predicate);
      } else {
        vars_[name] = var;
      }
    }
    return IRMutator::Mutate_(op, s);
  }

 private:
  bool is_mutate_{false};
  std::unordered_map<std::string, Var> vars_;
  std::vector<std::string> names_;
};

#define DUMP_ORIGIN_IR(dump_manager, arg0) dump_manager.DumpStmt("Origin", arg0)
#define TRANSFORM_AND_TRY_DUMP(dump_manager, out0, call, arg0, ...) \
  do {                                                              \
    out0 = call(arg0, ##__VA_ARGS__);                               \
    dump_manager.DumpStmt(#call, out0);                             \
  } while (0)

class CompositeJsonList {
 public:
  CompositeJsonList(const Array<NodeRef> &json_str_node, const Array<NodeRef> &inputs, const Array<NodeRef> &outputs,
                    const Array<NodeRef> &alloc_map_list, const Array<NodeRef> &reuse_map_list,
                    const Array<NodeRef> &clean_op_map_list, const Array<NodeRef> &attrs_list, bool poly,
                    std::string target)
      : json_str_node_(json_str_node),
        inputs_(inputs),
        outputs_(outputs),
        alloc_map_list_(alloc_map_list),
        reuse_map_list_(reuse_map_list),
        clean_op_map_list_(clean_op_map_list),
        attrs_list_(attrs_list),
        poly_(poly),
        target_(target) {}

  virtual Stmt String2LowerStmt(const StringImm *json_str, const Map<std::string, NodeRef> &attrs) = 0;
  virtual Stmt StitchFusion(const NodeRef &block_json, Map<std::string, NodeRef> &attrs) = 0;

  enum JsonType { NORMAL_JSON, STITCHING_JSON, UNKNOWN };
  JsonType GetJsonType(const NodeRef &json) {
    JsonType type = UNKNOWN;
    if (json.as<StringImm>()) {
      type = NORMAL_JSON;
    } else {
      type = STITCHING_JSON;
    }
    return type;
  }

  void CheckFoldDim(const NodeRef &block_json) {
    std::vector<int> fold_index;
    for (auto &stitch_json : Downcast<Array<Expr>>(block_json)) {
      CHECK(stitch_json.as<StringImm>());
      picojson::value v = String2Json(stitch_json.as<StringImm>()->value);
      BuildInfo info;
      ExtractBuildInfo(v, info);
      if (info.opt.fold_dims_.empty()) {
        fold_dim_ = false;
        return;
      }
      if (fold_index.empty()) {
        fold_index = info.opt.fold_dims_.begin()->second;
      }
      for (auto &kv : info.opt.fold_dims_) {
        if (kv.second != fold_index) {
          fold_dim_ = false;
          return;
        }
      }
    }
  }

  Module Build() {
    CHECK(!json_str_node_.empty());
    std::vector<Stmt> block_irs;
    // Build each segment alone.
    for (; block_json_idx_ < json_str_node_.size(); ++block_json_idx_) {
      auto &block_json = json_str_node_[block_json_idx_];
      auto attrs = Downcast<Map<std::string, NodeRef>>(attrs_list_[block_json_idx_]);
      auto json_type = GetJsonType(block_json);
      switch (json_type) {
        case NORMAL_JSON: {
          ++each_ir_idx_;
          auto single_ir = String2LowerStmt(block_json.as<StringImm>(), attrs);
          block_irs.push_back(single_ir);
          break;
        }
        case STITCHING_JSON: {
          CheckFoldDim(block_json);
          auto stitched_ir = StitchFusion(block_json, attrs);
          stitched_ir = ElimDuplicateInputs(inputs_).Run(stitched_ir);
          block_irs.push_back(stitched_ir);
          break;
        }
        case UNKNOWN:
        default:
          CHECK(0) << "UNSUPPORTED JSON{" << json_type << "}: " << block_json;
          break;
      }
    }

    // Postprocess for segments: 1. Merge segments; 2. Process sync stmt; 3. Eliminate duplicate inputs.
    auto res_ir = MergeStmts(block_irs);
    auto build_rst = PostprocessToBuildRst(res_ir);
    return BuildToModule(build_rst, target_);
  }

 protected:
  virtual Stmt MergeStmts(std::vector<Stmt> &block_irs) = 0;
  virtual NodeRef PostprocessToBuildRst(Stmt &stmt) = 0;

  void GetRealOutputs() {
    auto outputs_name = GetNames(outputs_);
    for (const auto &output : outputs_name) {
      if (outputs2args_.find(output) != outputs2args_.end()) {
        real_outputs_[output] = outputs2args_[output];
      }
    }
  }
  Array<NodeRef> json_str_node_;
  Array<NodeRef> inputs_;
  Array<NodeRef> outputs_;
  Array<NodeRef> alloc_map_list_;
  Array<NodeRef> reuse_map_list_;
  Array<NodeRef> clean_op_map_list_;
  Array<NodeRef> attrs_list_;
  bool poly_{true};
  bool fold_dim_{true};
  std::string target_;
  Array<NodeRef> all_args_;
  std::unordered_map<std::string, NodeRef> outputs2args_;
  std::unordered_map<std::string, NodeRef> real_outputs_;
  std::string merge_name_;
  size_t each_ir_idx_{0};
  size_t block_json_idx_{0};
  std::vector<size_t> split_index_;
};

#ifdef USE_AKG_COMPILE_STUB
class CompositeJsonListGpu : public CompositeJsonList {
 public:
  CompositeJsonListGpu(const Array<NodeRef> &json_str_node, const Array<NodeRef> &inputs, const Array<NodeRef> &outputs,
                       const Array<NodeRef> &alloc_map_list, const Array<NodeRef> &reuse_map_list,
                       const Array<NodeRef> &clean_op_map_list, const Array<NodeRef> &attrs_list, bool poly,
                       std::string target)
      : CompositeJsonList(json_str_node, inputs, outputs, alloc_map_list, reuse_map_list, clean_op_map_list, attrs_list,
                          poly, target) {}

  Stmt StitchFusion(const NodeRef &block_json, Map<std::string, NodeRef> &attrs) override {
    auto alloc_map = Downcast<Map<std::string, Array<NodeRef>>>(alloc_map_list_[block_json_idx_]);
    auto reuse_map = Downcast<Map<std::string, Array<NodeRef>>>(reuse_map_list_[block_json_idx_]);
    auto clean_op_map = Downcast<Map<std::string, Array<NodeRef>>>(clean_op_map_list_[block_json_idx_]);
    StitchAttrInfo stitch_attr;
    std::vector<Stmt> stitch_irs = LowerStitchIRs(block_json, stitch_attr, attrs, alloc_map);
    StitchBufAlloc buf_manager(stitch_irs, alloc_map, reuse_map, clean_op_map, outputs2args_);
    buf_manager.BufferAllocReuse();
    GetRealOutputs();
    auto stitched_ir = StitchFusionGpu(stitch_irs, merge_name_, stitch_attr, buf_manager.stitch_buffer_map,
                                       buf_manager.buf_within_op_map, buf_manager.allocate_revoke, real_outputs_);
    return stitched_ir;
  }

  Stmt String2LowerStmt(const StringImm *json_str, const Map<std::string, NodeRef> &attrs) override {
    Map<std::string, Array<NodeRef>> alloc_map;
    return String2LowerStmt(json_str, attrs, 0, 0, false, true, alloc_map);
  }

  Map<std::string, NodeRef> SetSharedMemoryTensors(const Map<std::string, NodeRef> &attrs, const BuildInfo &info,
                                                   const Map<std::string, Array<NodeRef>> &alloc_map) {
    Map<std::string, NodeRef> new_attrs = attrs;
    std::string shared_name;
    for (auto &input : info.input_names) {
      if (alloc_map.count(input)) {
        shared_name += input + " ";
      }
    }
    for (auto &output : info.output_names) {
      if (alloc_map.count(output)) {
        auto iter = std::find_if(
          info.opt.tensor_map.begin(), info.opt.tensor_map.end(),
          [&output](const std::pair<const FunctionRef, Tensor> &kv) { return kv.first->func_name() == output; });
        CHECK(iter != info.opt.tensor_map.end()) << "output Tensor " << output << " not built.";
        LOG(INFO) << "output: " << output << " " << iter->second;
        shared_name += iter->second->op->func_name() + " ";
      }
    }
    new_attrs.Set("shared_memory_tensors", Expr(shared_name));
    return new_attrs;
  }
  Stmt String2LowerStmt(const StringImm *json_str, const Map<std::string, NodeRef> &attrs, int grid_dims,
                        int block_dims, bool buffer_stitch, bool fold_dim,
                        const Map<std::string, Array<NodeRef>> &alloc_map) {
    CHECK(json_str);
    picojson::value v = String2Json(json_str->value);
    BuildInfo info;
    info.opt.stitch_ir_idx_ = each_ir_idx_;
    info.opt.stitch = buffer_stitch;
    info.opt.fold_dim = fold_dim;
    ExtractBuildInfo(v, info);
    // ensure merge_name_ is the same as original json name
    if (merge_name_.empty()) merge_name_ = info.kernel_name;
    std::string sch_name = GetSchedule(info.tensors);
    const auto *sch_create = air::runtime::Registry::Get("select_cuda_scheduler");
    CHECK(sch_create != nullptr);
    Schedule sch = (*sch_create)(info.tensors, sch_name, poly_, grid_dims, block_dims, buffer_stitch);
    auto config = GetConfig();
    // use each_ir_idx_ to distinct different subgraph
    std::string distinct_name = info.kernel_name + "_" + std::to_string(each_ir_idx_);
    Array<NodeRef> args, shape_vars, arg_list_0;
    Map<Tensor, Buffer> binds, binds_0;
    std::vector<size_t> split_index;
    auto new_attrs = SetSharedMemoryTensors(attrs, info, alloc_map);
    auto stmt = LowerStmt(sch, info.args, shape_vars, distinct_name, info.in_binds, new_attrs, false, poly_, false,
                          "cuda", config, &args, &arg_list_0, &binds, &binds_0, &split_index, true);
    size_t count = 0;
    for (const auto &x : arg_list_0) {
      auto buffer = x.as<BufferNode>();
      CHECK(buffer) << "arg must be a BufferNode";
      if (std::find(info.input_names.begin(), info.input_names.end(), buffer->name) == std::end(info.input_names)) {
        CHECK(count < info.output_names.size());
        outputs2args_[info.output_names[count]] = x;
        count++;
      }
      all_args_.push_back(x);
    }
    return Downcast<Stmt>(stmt);
  }

  std::vector<Stmt> LowerStitchIRs(const NodeRef &block_json, StitchAttrInfo &stitch_attr,
                                   const Map<std::string, NodeRef> &attrs,
                                   const Map<std::string, Array<NodeRef>> &alloc_map) {
    std::vector<Stmt> stitch_irs;
    std::vector<Expr> loop_extent_array;
    std::vector<GridBlockDims> dim_array;
    std::vector<StitchOpType> ir_type_array;
    for (auto &stitch_json : Downcast<Array<Expr>>(block_json)) {
      ++each_ir_idx_;
      std::vector<OpDesc> op_v = ParseOpDesc(stitch_json.as<StringImm>()->value);
      auto kernel_name = ParseKernelName(stitch_json.as<StringImm>()->value);
      using std::placeholders::_1;
      using std::placeholders::_2;
      using std::placeholders::_3;
      using std::placeholders::_4;
      using std::placeholders::_5;
      using std::placeholders::_6;
      const std::function<Stmt(const StringImm *, const Map<std::string, NodeRef> &, bool, bool, bool,
                               std::vector<size_t> &)>
        f = std::bind(&String2LowerStmtSimple, _1, _2, _3, _4, _5, _6);
      BufferStitchAttr stitch_attr_info(f);
      stitch_attr_info.GetBufferStitchAttr(stitch_json, op_v, attrs, poly_, fold_dim_);
      auto dims = stitch_attr_info.dims;
      auto stitch_type = stitch_attr_info.stitch_type_;
      dim_array.push_back(dims);  // save current dims into array.
      IrAttrInfo ir_attr_info = GetIRAttr(stitch_type, stitch_attr_info, ir_type_array, dim_array, attrs);
      DumpIRAttr(kernel_name, ir_attr_info, each_ir_idx_);
      ir_type_array.push_back(stitch_type);  // Note this should be done AFTER GetIrAttr.
      auto new_attrs = BindBlockAndThread(ir_attr_info.dims, poly_, ir_attr_info.attrs);
      if (each_ir_idx_ == 1) split_index_ = stitch_attr_info.split_index;
      new_attrs = SetAutoFuseAttr(split_index_, new_attrs);
      new_attrs.Set("enable_stitch_fusion", Expr(true));

      auto single_ir = String2LowerStmt(stitch_json.as<StringImm>(), new_attrs, ir_attr_info.grid_dims,
                                        ir_attr_info.block_dims, true, fold_dim_, alloc_map);
      stitch_irs.emplace_back(InsertSync(single_ir));
    }
    stitch_attr.type_array = ir_type_array;
    return stitch_irs;
  }

 private:
  Stmt MergeStmts(std::vector<Stmt> &block_irs) final {
    auto config = GetConfig();
    auto dump_mng = DumpManager(merge_name_ + "_merge", config->dump_pass_ir);
    DUMP_ORIGIN_IR(dump_mng, block_irs);

    Stmt merged_ir;
    if (block_irs.size() == 1) {
      merged_ir = block_irs[0];
    } else {
      auto attrs = Downcast<Map<std::string, NodeRef>>(attrs_list_[0]);
      if (attrs.find("pipeline_groups") != attrs.end()) {
        auto pipeline_groups = Downcast<Array<Array<NodeRef>>>(attrs["pipeline_groups"]);
        TRANSFORM_AND_TRY_DUMP(dump_mng, block_irs, ir::PipelineFusion, block_irs, pipeline_groups, target_);
      }
      TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ir::BlockFusion, block_irs, target_);
    }

    TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ir::ProcessSyncInnerThread, merged_ir);
    auto ElimDupInputs = [](Stmt stmt, const Array<NodeRef> &inputs) { return ElimDuplicateInputs(inputs).Run(stmt); };
    TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ElimDupInputs, merged_ir, inputs_);
    return merged_ir;
  }

  NodeRef PostprocessToBuildRst(Stmt &stmt) final {
    auto config = GetConfig();
    Array<NodeRef> ordered_args = ReorderArgs(inputs_, outputs_, all_args_, outputs2args_);
    auto rst = LowerFunc(stmt, merge_name_, config, ordered_args);
    return BuildRstNode::make(rst, merge_name_);
  }
};

#else
class AddPeelInfoForLoop : public IRMutator {
 public:
  AddPeelInfoForLoop(const PeelInfo &peel_info, const Map<Tensor, Buffer> &extern_buffer)
      : peel_info_(peel_info), extern_buffer_(extern_buffer) {
    for (auto &kv : peel_info_.peels) {
      loop_var_[kv.first] = Var("peel_" + std::to_string(kv.first));
    }
  }

  Stmt Run(Stmt &s) {
    for (const auto &it : extern_buffer_) {
      s = ir::TensorSubstitute2(s, it.second->name, it.first->op, it.first->value_index);
    }
    s = this->Mutate(s);
    for (auto it = loop_var_.rbegin(); it != loop_var_.rend(); ++it) {
      s = For::make(it->second, 0, peel_info_.peels[it->first], ForType::Serial, DeviceAPI::None, s);
    }
    return s;
  }

  bool IsPeeledTensor(const std::string &name) {
    for (auto &tensor : peel_info_.real_peeled_tensors) {
      if (tensor.as<BufferNode>()->name == name) return true;
    }
    return false;
  }
  Array<Expr> FixArgs(const Array<Expr> &args) {
    Array<Expr> new_args;
    for (size_t i = 0; i < args.size(); ++i) {
      if (peel_info_.peels.find(i) != peel_info_.peels.end()) {
        new_args.push_back(loop_var_[i]);
      }
      new_args.push_back(args[i]);
    }
    return new_args;
  }
  Expr Mutate_(const Call *op, const Expr &e) final {
    if (op->func.defined() && IsPeeledTensor(op->func->func_name())) {
      return Call::make(op->type, op->name, FixArgs(op->args), op->call_type, op->func, op->value_index);
    }
    return IRMutator::Mutate_(op, e);
  }
  Stmt Mutate_(const Provide *op, const Stmt &s) final {
    if (IsPeeledTensor(op->func->func_name())) {
      return Provide::make(op->func, op->value_index, this->Mutate(op->value), FixArgs(op->args));
    }
    return IRMutator::Mutate_(op, s);
  }

 private:
  std::map<int, Var> loop_var_;
  PeelInfo peel_info_;
  Map<Tensor, Buffer> extern_buffer_;
};

class VarSubstitute : public IRMutator {
 public:
  explicit VarSubstitute(const Buffer b) : buffer_{b} {}
  ~VarSubstitute() override = default;

  Expr Mutate_(const Load *op, const Expr &e) final {
    auto name = op->buffer_var.get()->name_hint;
    if (name == buffer_->name) {
      return Load::make(op->type, buffer_->data, op->index, op->predicate);
    }
    return IRMutator::Mutate_(op, e);
  }

  Stmt Mutate_(const Store *op, const Stmt &s) final {
    auto name = op->buffer_var.get()->name_hint;
    if (name == buffer_->name) {
      return Store::make(buffer_->data, op->value, op->index, op->predicate);
    }
    return IRMutator::Mutate_(op, s);
  }

 private:
  Buffer buffer_;
};

class AddInnerForAndBlockInfo : public IRMutator {
 public:
  AddInnerForAndBlockInfo(const PeelInfo &peel_info, int block_dim, const Map<Tensor, Buffer> &extern_buffer,
                          const std::unordered_map<std::string, NodeRef> &outputs2args)
      : peel_info_(peel_info), block_dim_(block_dim), extern_buffer_(extern_buffer) {
    block_var_ = Variable::make(Int(32), kBlockIdxX);
    inner_size_ = peel_info_.peels.begin()->second / block_dim_;
    for (auto &iter : outputs2args) {
      outputs_map_[iter.second.as<BufferNode>()->name] = iter.first;
    }
  }

  Stmt Run(Stmt &s) {
    for (const auto &it : extern_buffer_) {
      s = VarSubstitute(it.second).Mutate(s);
    }

    // Modify index.
    if (block_dim_ > 1 || inner_size_ > 1) {
      s = this->Mutate(s);
    }
    // Add inner For.
    if (inner_size_ > 1) {
      s = For::make(loop_var_, 0, inner_size_, ForType::Serial, DeviceAPI::None, s);
    }
    // Add block info.
    if (block_dim_ > 1) {
      Expr block_ext = make_const(Int(32), block_dim_);
      IterVar block_iv = IterVarNode::make(Range(make_const(Int(32), 0), block_ext), block_var_,
                                           air::IterVarType::kThreadIndex, kBlockIdxX);
      s = AttrStmt::make(block_iv, kThreadExtent, block_ext, s);
    }
    return s;
  }

  bool IsPeeledTensor(const std::string &name) {
    for (auto &tensor : peel_info_.real_peeled_tensors) {
      if (tensor.as<BufferNode>()->name == name) {
        return true;
      }
    }
    return false;
  }

  Expr CalcOffset(Expr index, const std::string &name) {
    auto iter = peel_info_.peeled_tensors.find(name);
    if (iter == peel_info_.peeled_tensors.end()) {
      auto name_iter = outputs_map_.find(name);
      CHECK(name_iter != outputs_map_.end()) << name << " and its real name does not exist in peeled_tensors!";
      iter = peel_info_.peeled_tensors.find(name_iter->second);
    }
    CHECK(iter != peel_info_.peeled_tensors.end()) << name << " does not exist in peeled_tensors!";
    std::vector<int> dims = iter->second;
    // TODO(tronzhang): Maybe multiple dims should be support.
    CHECK_EQ(dims.size(), 1);
    Array<Expr> shape;
    for (auto &tensor : peel_info_.real_peeled_tensors) {
      if (tensor.as<BufferNode>()->name == name) {
        shape = tensor.as<BufferNode>()->shape;
        break;
      }
    }

    auto dim = dims.begin();
    int base = 1;
    for (size_t i = *dim + 1; i < shape.size(); ++i) {
      base *= shape[i].as<IntImm>()->value;
    }

    Expr offset(0);
    if (inner_size_ > 1) {
      offset = Mul::make(loop_var_, Expr(base));
    }
    if (block_dim_ > 1) {
      offset = Add::make(Mul::make(block_var_, Expr(base * inner_size_)), offset);
    }
    return Add::make(index, offset);
  }

  Expr Mutate_(const Load *op, const Expr &e) final {
    auto name = op->buffer_var.get()->name_hint;
    if (IsPeeledTensor(name)) {
      auto index_offset = CalcOffset(op->index, name);
      return Load::make(op->type, op->buffer_var, index_offset, op->predicate);
    }
    return IRMutator::Mutate_(op, e);
  }

  Stmt Mutate_(const Store *op, const Stmt &s) final {
    auto name = op->buffer_var.get()->name_hint;
    if (IsPeeledTensor(name)) {
      auto index_offset = CalcOffset(op->index, name);
      return Store::make(op->buffer_var, op->value, index_offset, op->predicate);
    }
    return IRMutator::Mutate_(op, s);
  }

 private:
  PeelInfo peel_info_;
  int block_dim_{1};
  Map<Tensor, Buffer> extern_buffer_;
  std::unordered_map<std::string, std::string> outputs_map_;
  Var loop_var_{"inner_peel"};
  int inner_size_{1};
  Var block_var_;
  Expr offset_;
};

class CompositeJsonListAscend : public CompositeJsonList {
 public:
  CompositeJsonListAscend(const Array<NodeRef> &json_str_node, const Array<NodeRef> &inputs,
                          const Array<NodeRef> &outputs, const Array<NodeRef> &alloc_map_list,
                          const Array<NodeRef> &reuse_map_list, const Array<NodeRef> &clean_op_map_list,
                          const Array<NodeRef> &attrs_list, bool poly, std::string target)
      : CompositeJsonList(json_str_node, inputs, outputs, alloc_map_list, reuse_map_list, clean_op_map_list, attrs_list,
                          poly, target) {}
  Stmt StitchFusion(const NodeRef &block_json, Map<std::string, NodeRef> &attrs) override {
    peeled_tensors_.clear();
    auto alloc_map = Downcast<Map<std::string, Array<NodeRef>>>(alloc_map_list_[block_json_idx_]);
    auto reuse_map = Downcast<Map<std::string, Array<NodeRef>>>(reuse_map_list_[block_json_idx_]);
    auto clean_op_map = Downcast<Map<std::string, Array<NodeRef>>>(clean_op_map_list_[block_json_idx_]);
    std::vector<Stmt> stitch_irs = LowerStitchIRs(block_json, attrs);
    auto stitch_buffer = GetStitchBuffer(alloc_map);
    GetRealOutputs();
    auto stitched_ir = StitchFusionAscend(stitch_irs, merge_name_, stitch_buffer, real_outputs_);
    MergeLowerData(stitch_lower_datas_);
    auto config = GetConfig();
    Array<NodeRef> ordered_args = ReorderArgs(inputs_, outputs_, all_args_, outputs2args_);
    final_data_.arg_list_0_ = ordered_args;
    final_data_.binds_0_ = FixBinds(final_data_.binds_0_, ordered_args);
    final_data_.name = merge_name_;

    PeelInfo peel_info;
    if (attrs.find("peeling") != attrs.end()) {
      auto peeling = attrs["peeling"].as<StringImm>();
      CHECK(peeling);
      auto parsed_peeling = Str2Peeling(peeling->value);
      CHECK(!parsed_peeling.empty());
      for (auto &kv : parsed_peeling) {
        peel_info.peels.insert(kv);
      }
      for (auto &item : peeled_tensors_) LOG(INFO) << item.first;
      peel_info.peeled_tensors = peeled_tensors_;
    }
    stitched_ir = AddPeelInfoForLoopAndData(stitched_ir, final_data_, peel_info);
    // todo: it's better to add attrs to lowerdata
    g_attrs.Set(kEnableMulticore, Expr(1));
    stitched_ir =
      Downcast<Stmt>(LowerAscend(stitched_ir, final_data_, LowerStage::FLATTEN, LowerStage::BEFORE_REWRITE));
    lower_datas_.emplace_back(final_data_);
    return stitched_ir;
  }

  Map<Tensor, Buffer> FixBinds(const Map<Tensor, Buffer> &origin_binds, const Array<NodeRef> &ordered_args) {
    Map<Tensor, Buffer> new_binds;
    for (auto &arg : ordered_args) {
      for (auto &kv : origin_binds) {
        if (kv.second == arg) {
          new_binds.Set(kv.first, kv.second);
        }
      }
    }
    return new_binds;
  }

  void GetPeeledTensors(LowerData &data, PeelInfo &peel_info, std::unordered_map<std::string, NodeRef> &outputs2args) {
    for (auto &t : peel_info.peeled_tensors) {
      auto real_tensor = t.first;
      if (outputs2args.count(t.first)) {
        real_tensor = outputs2args[t.first].as<BufferNode>()->name;
      }
      for (auto &arg : data.arg_list_0_) {
        auto buffer = arg.as<BufferNode>();
        CHECK(buffer) << "arg must be a BufferNode";
        if (buffer->name == real_tensor) {
          peel_info.real_peeled_tensors.push_back(arg);
        }
      }
    }
    for (auto &t : peel_info.peeled_tensors) LOG(INFO) << t.first;
    for (auto &t : peel_info.real_peeled_tensors) LOG(INFO) << t;
  }
  void AddPeelInfoForData(LowerData &data, PeelInfo &peel_info) {
    Array<NodeRef> out_args;
    Map<Tensor, Buffer> out_binds;
    for (const auto &kv : data.binds_0_) {
      bool found = false;
      for (auto &t : peel_info.real_peeled_tensors) {
        if (kv.second == t) found = true;
      }
      if (!found) out_binds.Set(kv.first, kv.second);
    }
    LOG(INFO) << out_binds;

    Map<Buffer, Buffer> buffer_replace;
    for (const auto &x : data.arg_list_0_) {
      if (x->IsInstance<BufferNode>()) {
        bool changed = false;
        for (auto &t : peel_info.real_peeled_tensors) {
          if (x == t) {
            auto old_shape = x.as<BufferNode>()->shape;
            Array<Expr> new_shape;
            for (size_t i = 0; i < old_shape.size(); ++i) {
              if (peel_info.peels.find(i) != peel_info.peels.end()) {
                new_shape.push_back(peel_info.peels[i]);
              }
              new_shape.push_back(old_shape[i]);
            }
            auto config = GetConfig();
            Tensor tt = air::placeholder(new_shape, x.as<BufferNode>()->dtype, x.as<BufferNode>()->name);
            auto buf = DeclBuffer(tt, config->data_alignment, config->offset_factor);
            out_args.push_back(buf);
            out_binds.Set(tt, buf);
            buffer_replace.Set(GetRef<Buffer>(x.as<BufferNode>()), buf);
            changed = true;
            break;
          }
        }
        if (changed) continue;
        out_args.push_back(x);
      } else {
        out_args.push_back(x);
      }
    }
    LOG(INFO) << data.arg_list_0_;
    LOG(INFO) << data.binds_0_;
    data.arg_list_0_ = out_args;
    data.binds_0_ = out_binds;
    LOG(INFO) << data.arg_list_0_;
    LOG(INFO) << data.binds_0_;

    Array<NodeRef> new_args;
    for (auto &arg : all_args_) {
      CHECK(arg->IsInstance<BufferNode>());
      Buffer buffer_node = GetRef<Buffer>(arg.as<BufferNode>());
      if (buffer_replace.count(buffer_node)) {
        new_args.push_back(buffer_replace[buffer_node]);
      } else {
        new_args.push_back(arg);
      }
    }
    all_args_ = new_args;
    for (auto &kv : outputs2args_) {
      Buffer buffer_node = GetRef<Buffer>(kv.second.as<BufferNode>());
      if (buffer_replace.count(buffer_node)) {
        outputs2args_[kv.first] = buffer_replace[buffer_node];
      }
    }
  }
  Stmt AddPeelInfoForLoopAndData(Stmt &s, LowerData &data, PeelInfo &peel_info) {
    GetPeeledTensors(data, peel_info, outputs2args_);
    AddPeelInfoForData(data, peel_info);
    s = AddPeelInfoForLoop(peel_info, data.binds_0_).Run(s);
    DumpStmt2File("stitch_info/" + merge_name_ + "_after_add_loop.cc", s);
    return s;
  }

  std::unordered_map<std::string, NodeRef> GetStitchBuffer(const Map<std::string, Array<NodeRef>> &alloc_map) {
    std::unordered_map<std::string, NodeRef> stitch_buffer;
    for (auto &kv : outputs2args_) {
      if (alloc_map.count(kv.first)) {
        stitch_buffer.insert(kv);
      }
    }
    return stitch_buffer;
  }
  std::vector<Stmt> LowerStitchIRs(const NodeRef &block_json, const Map<std::string, NodeRef> &attrs) {
    stitch_lower_datas_.clear();
    auto split = Evaluate::make(Expr("===========split=========="));
    std::vector<Stmt> stitch_irs;
    for (auto &stitch_json : Downcast<Array<Expr>>(block_json)) {
      ++each_ir_idx_;

      // Set compile attr for current split json
      Map<std::string, NodeRef> new_attrs;
      new_attrs.Set("enable_multicore", make_const(Int(32), 0));
      auto tiling_idx = "sub_attr_" + std::to_string(each_ir_idx_);
      for (const auto &it : attrs) {
        if (it.first != tiling_idx) {
          new_attrs.Set(it.first, it.second);
        } else {
          if (it.second.as<StrMapNode>() == nullptr) {
            continue;
          }
          auto tiling = Downcast<Map<std::string, NodeRef>>(it.second);
          for (const auto &t : tiling) {
            new_attrs.Set(t.first, t.second);
          }
        }
      }

      auto single_ir = String2LowerBeforeFlattern(stitch_json.as<StringImm>(), new_attrs, true);
      stitch_irs.emplace_back(single_ir);
      stitch_irs.emplace_back(split);
    }
    return stitch_irs;
  }
  Stmt String2LowerBeforeFlattern(const StringImm *json_str, const Map<std::string, NodeRef> &attrs, bool stitch) {
    CHECK(json_str);
    picojson::value v = String2Json(json_str->value);
    BuildInfo info;
    info.opt.stitch_ir_idx_ = each_ir_idx_;
    info.opt.stitch = stitch;
    info.opt.fold_dim = fold_dim_;
    if (attrs.find("peeling") != attrs.end()) {
      auto peeling = attrs["peeling"].as<StringImm>();
      CHECK(peeling != nullptr);
      info.opt.peeling = peeling->value;
    }
    ExtractBuildInfo(v, info);
    peeled_tensors_.insert(info.opt.peel_info.peeled_tensors.begin(), info.opt.peel_info.peeled_tensors.end());
    // ensure merge_name_ is the same as original json name
    if (merge_name_.empty()) merge_name_ = info.kernel_name;
    Array<Operation> ops;
    std::for_each(info.tensors.begin(), info.tensors.end(), [&ops](const Tensor &t) { ops.push_back(t->op); });
    Schedule sch = create_schedule(ops);
    auto config = GetConfig();
    // use each_ir_idx_ to distinct different subgraph
    std::string distinct_name = info.kernel_name + "_" + std::to_string(each_ir_idx_);
    Array<NodeRef> args, shape_vars, arg_list_0;
    Map<Tensor, Buffer> binds, binds_0;
    std::vector<size_t> split_index;
    auto node_ref = LowerStmt(sch, info.args, shape_vars, distinct_name, info.in_binds, attrs, false, poly_, false,
                              "cce", config, &args, &arg_list_0, &binds, &binds_0, &split_index, true);
    auto stmt = Downcast<Stmt>(node_ref);
    LowerData data(info.args, arg_list_0, binds, binds_0, shape_vars, distinct_name, false, true, false, "cce", config);
    node_ref = LowerAscend(stmt, data, LowerStage::BEGIN, LowerStage::BEFORE_FLATTEN);

    stitch_lower_datas_.emplace_back(data);

    size_t count = 0;
    for (const auto &x : arg_list_0) {
      auto buffer = x.as<BufferNode>();
      CHECK(buffer) << "arg must be a BufferNode";
      if (std::find(info.input_names.begin(), info.input_names.end(), buffer->name) == std::end(info.input_names)) {
        CHECK(count < info.output_names.size());
        outputs2args_[info.output_names[count]] = x;
        count++;
      }
      all_args_.push_back(x);
    }
    return Downcast<Stmt>(node_ref);
  }

  Stmt AddPeelInfoAndBlockAttr(Stmt &s, LowerData &data, PeelInfo &peel_info,
                               std::unordered_map<std::string, NodeRef> &outputs2args, int block) {
    GetPeeledTensors(data, peel_info, outputs2args);
    AddPeelInfoForData(data, peel_info);
    s = AddInnerForAndBlockInfo(peel_info, block, data.binds_0_, outputs2args).Run(s);
    return s;
  }

  Stmt String2LowerStmt(const StringImm *json_str, const Map<std::string, NodeRef> &attrs) override {
    CHECK(json_str);
    picojson::value v = String2Json(json_str->value);
    BuildInfo info;
    info.opt.stitch_ir_idx_ = each_ir_idx_;
    info.opt.stitch = false;
    info.opt.fold_dim = true;

    if (attrs.find("peeling") != attrs.end()) {
      auto peeling = attrs["peeling"].as<StringImm>();
      CHECK(peeling != nullptr);
      info.opt.peeling = peeling->value;
    }
    peeled_tensors_.clear();
    ExtractBuildInfo(v, info);
    peeled_tensors_.insert(info.opt.peel_info.peeled_tensors.begin(), info.opt.peel_info.peeled_tensors.end());

    // ensure merge_name_ is the same as original json name
    if (merge_name_.empty()) merge_name_ = info.kernel_name;
    Array<Operation> ops;
    std::for_each(info.tensors.begin(), info.tensors.end(), [&ops](const Tensor &t) { ops.push_back(t->op); });
    Schedule sch = create_schedule(ops);
    auto config = GetConfig();
    // use each_ir_idx_ to distinct different subgraph
    std::string distinct_name = info.kernel_name + "_" + std::to_string(each_ir_idx_);
    Array<NodeRef> args, shape_vars, arg_list_0;
    Map<Tensor, Buffer> binds, binds_0;
    std::vector<size_t> split_index;
    auto node_ref = LowerStmt(sch, info.args, shape_vars, distinct_name, info.in_binds, attrs, false, poly_, false,
                              "cce", config, &args, &arg_list_0, &binds, &binds_0, &split_index, true);
    auto stmt = Downcast<Stmt>(node_ref);

    LowerData data(info.args, arg_list_0, binds, binds_0, shape_vars, distinct_name, false, true, false, "cce", config);

    if (attrs.find("block_plan") != attrs.end()) {
      node_ref = LowerAscend(stmt, data, LowerStage::BEGIN, LowerStage::FLATTEN);
      stmt = Downcast<Stmt>(node_ref);

      PeelInfo peel_info;
      CHECK(attrs.find("peeling") != attrs.end());
      auto peeling = attrs["peeling"].as<StringImm>();
      CHECK(peeling);
      auto parsed_peeling = Str2Peeling(peeling->value);
      CHECK(!parsed_peeling.empty());
      for (auto item : parsed_peeling) {
        peel_info.peels.insert(item);
      }
      peel_info.peeled_tensors = peeled_tensors_;

      std::unordered_map<std::string, NodeRef> tmp_outputs2args;
      size_t count = 0;
      for (const auto &x : data.arg_list_0_) {
        auto buffer = x.as<BufferNode>();
        CHECK(buffer) << "arg must be a BufferNode";
        if (std::find(info.input_names.begin(), info.input_names.end(), buffer->name) == std::end(info.input_names)) {
          CHECK(count < info.output_names.size());
          tmp_outputs2args[info.output_names[count]] = x;
          count++;
        }
      }

      auto block_plan = attrs["block_plan"].as<IntImm>();
      CHECK(block_plan);
      int block = block_plan->value;
      stmt = AddPeelInfoAndBlockAttr(stmt, data, peel_info, tmp_outputs2args, block);
      stmt = NEXT_PASS(CanonicalSimplify, stmt);
      node_ref = LowerAscend(stmt, data, LowerStage::BEFORE_MULTICORE, LowerStage::BEFORE_REWRITE);
    } else {
      node_ref = LowerAscend(stmt, data, LowerStage::BEGIN, LowerStage::BEFORE_REWRITE);
    }
    lower_datas_.emplace_back(data);

    size_t count = 0;
    for (const auto &x : data.arg_list_0_) {
      auto buffer = x.as<BufferNode>();
      CHECK(buffer) << "arg must be a BufferNode";
      if (std::find(info.input_names.begin(), info.input_names.end(), buffer->name) == std::end(info.input_names)) {
        CHECK(count < info.output_names.size());
        outputs2args_[info.output_names[count]] = x;
        count++;
      }
      all_args_.push_back(x);
    }
    return Downcast<Stmt>(node_ref);
  }

 private:
  Stmt MergeStmts(std::vector<Stmt> &block_irs) final {
    auto dump_mng = DumpManager(merge_name_ + "_merge", getenv(GetDumpIRFlag().c_str()) != nullptr);
    DUMP_ORIGIN_IR(dump_mng, block_irs);

    auto RewriteBlocks = [this](std::vector<Stmt> &block_irs) {
      for (size_t i = 0; i < block_irs.size(); ++i) {
        lower_datas_[i].name = std::string("part_").append(std::to_string(i));
        block_irs[i] =
          Downcast<Stmt>(LowerAscend(block_irs[i], lower_datas_[i], LowerStage::REWRITE, LowerStage::BEFORE_LOWERFUNC));
      }
      return block_irs;
    };
    Stmt merged_ir;
    if (block_irs.size() == 1) {
      TRANSFORM_AND_TRY_DUMP(dump_mng, block_irs, RewriteBlocks, block_irs);
      merged_ir = block_irs[0];
    } else {
      auto attrs = Downcast<Map<std::string, NodeRef>>(attrs_list_[0]);
      if (attrs.find("pipeline_groups") != attrs.end()) {
        auto pipeline_groups = Downcast<Array<Array<NodeRef>>>(attrs["pipeline_groups"]);
        TRANSFORM_AND_TRY_DUMP(dump_mng, block_irs, ir::PipelineFusion, block_irs, pipeline_groups, target_);
        RearrangeLowerData(pipeline_groups);
      }
      TRANSFORM_AND_TRY_DUMP(dump_mng, block_irs, RewriteBlocks, block_irs);
      TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ir::BlockFusion, block_irs, target_);
    }

    auto ElimDupInputs = [](Stmt &stmt, const Array<NodeRef> &inputs) { return ElimDuplicateInputs(inputs).Run(stmt); };
    TRANSFORM_AND_TRY_DUMP(dump_mng, merged_ir, ElimDupInputs, merged_ir, inputs_);
    return merged_ir;
  }

  void RearrangeLowerData(const Array<Array<NodeRef>> &pipeline_groups) {
    std::set<size_t> visited;
    std::vector<std::set<size_t>> groups;
    groups.resize(pipeline_groups.size());
    for (size_t i = 0; i < pipeline_groups.size(); ++i) {
      for (auto group_id : pipeline_groups[i]) {
        auto segment_id = group_id.as<IntImm>()->value;
        groups[i].insert(segment_id);
        visited.insert(segment_id);
      }
    }

    std::vector<LowerData> new_data;
    for (size_t i = 0; i < lower_datas_.size(); ++i) {
      if (visited.count(i) == 0) {
        new_data.push_back(lower_datas_[i]);
      }
    }

    for (const auto &g : groups) {
      MergeLowerData(lower_datas_, g);
      new_data.push_back(final_data_);
    }

    lower_datas_ = new_data;
  }

  void MergeLowerData(const std::vector<LowerData> &lower_datas, const std::set<size_t> &specified = {}) {
    bool all_merge = specified.empty();
    final_data_ = LowerData();
    for (size_t idx = 0; idx < lower_datas.size(); ++idx) {
      auto &lower_data = lower_datas[idx];

      if (!all_merge && specified.count(idx) == 0) continue;
      for (auto arg : lower_data.args_) {
        final_data_.args_.push_back(arg);
      }
      for (auto arg_list : lower_data.arg_list_0_) {
        final_data_.arg_list_0_.push_back(arg_list);
      }
      for (auto iter : lower_data.binds_) {
        final_data_.binds_.Set(iter.first, iter.second);
      }
      for (auto iter : lower_data.binds_0_) {
        final_data_.binds_0_.Set(iter.first, iter.second);
      }
      for (auto shape_var : lower_data.shape_vars_) {
        final_data_.shape_vars_.push_back(shape_var);
      }

      final_data_.config_ = lower_data.config_;
      final_data_.name = lower_data.name;
    }
  }

  NodeRef PostprocessToBuildRst(Stmt &stmt) final {
    MergeLowerData(lower_datas_);
    auto config = GetConfig();
    Array<NodeRef> ordered_args = ReorderArgs(inputs_, outputs_, all_args_, outputs2args_);
    final_data_.arg_list_0_ = ordered_args;
    final_data_.name = merge_name_;
    auto rst = LowerAscend(stmt, final_data_, LowerStage::END, LowerStage::END);
    return BuildRstNode::make(rst, merge_name_);
  }

  std::unordered_map<std::string, std::vector<int>> peeled_tensors_;
  std::vector<LowerData> stitch_lower_datas_;
  std::vector<LowerData> lower_datas_;
  LowerData final_data_;
};
#endif

Module CompositeWithJsonList(const Array<NodeRef> &json_str_node, const Array<NodeRef> &inputs,
                             const Array<NodeRef> &outputs, const Array<NodeRef> &alloc_map_list,
                             const Array<NodeRef> &reuse_map_list, const Array<NodeRef> &clean_op_map_list,
                             const Array<NodeRef> &attrs_list, bool poly, const std::string &target) {
#ifdef USE_AKG_COMPILE_STUB
  if (target == "cuda") {
    return CompositeJsonListGpu(json_str_node, inputs, outputs, alloc_map_list, reuse_map_list, clean_op_map_list,
                                attrs_list, poly, target)
      .Build();
#else
  if (target == "cce") {
    return CompositeJsonListAscend(json_str_node, inputs, outputs, alloc_map_list, reuse_map_list, clean_op_map_list,
                                   attrs_list, poly, target)
      .Build();
#endif
  } else {
    CHECK(0) << "UNSUPPORTED TARGET: " << target;
    return Module();
  }
}

Stmt GetPeeledBody(const Stmt &stmt, const std::string &peeling) {
  CHECK(stmt.defined());
  DimensionPeeler peeler;
  peeler.Analyze(stmt);
  auto parsed_peeling = Str2Peeling(peeling);
  return peeler.GetPeelBody(parsed_peeling);
}

Map<std::string, NodeRef> CompositePeelAnalyze(const std::string &json_str) {
  CHECK(!json_str.empty());
  picojson::value v = String2Json(json_str);
  BuildInfo info;
  info.opt.tuning = true;
  ExtractBuildInfo(v, info);

  Array<Expr> input_names_arr;
  for (const auto &name : info.input_names) {
    input_names_arr.push_back(Expr(name));
  }
  Array<Expr> output_names_arr;
  for (const auto &name : info.output_names) {
    output_names_arr.push_back(Expr(name));
  }
  Map<std::string, NodeRef> build_info;
  build_info.Set("op", Expr(info.kernel_name));
  build_info.Set("process", Expr(info.opt.target));
  build_info.Set("input_names", input_names_arr);
  build_info.Set("output_names", output_names_arr);

  Map<std::string, NodeRef> ret;
  ret.Set("stmt", info.opt.optimized_stmt);
  ret.Set("build_info", build_info);
  ret.Set("peeling_space", info.opt.peeling_space);
  return ret;
}

TVM_REGISTER_GLOBAL("composite_with_json_to_func").set_body_typed(CompositeWithJsonToFunc);
TVM_REGISTER_GLOBAL("composite_with_json").set_body_typed(CompositeWithJson);
TVM_REGISTER_GLOBAL("composite_with_json_list").set_body_typed(CompositeWithJsonList);
TVM_REGISTER_GLOBAL("composite_lower").set_body_typed(CompositeLower);
TVM_REGISTER_GLOBAL("get_peeled_body").set_body_typed(GetPeeledBody);
TVM_REGISTER_GLOBAL("composite_peel_analyze").set_body_typed(CompositePeelAnalyze);
}  // namespace akg
