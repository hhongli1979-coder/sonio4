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
#include "codegen/lower.h"
#include <algorithm>
#include "codegen/stage_lower.h"
#include "schedule_pass.h"

namespace akg {

constexpr auto BIT32 = 32;
constexpr auto NUM_32 = 32;

void ConfigDumpIr(const std::string &name, const BuildConfig &config, bool lower_list) {
  CHECK(!name.empty()) << "name is empty.";
  CHECK(find_if(name.begin(), name.end(), [](char c) { return !std::isalnum(c) && c != '_'; }) == name.end())
    << "kernel name contains invalid chars: " << name;

  PassMgr::ClearPassId();
  g_attrs.Set(kKernelName, StringImm::make(name));
  g_attrs.Set(kDumpPassIr, air::make_const(Int(32), config->dump_pass_ir));
  if (config->dump_pass_ir) {
    std::string dump_ir_dir;
    if (g_attrs.GetStr(kDumpIrDir, &dump_ir_dir)) {
      PassMgr::SetDir(dump_ir_dir);
    } else {
      PassMgr::SetDir(name);
    }
    CreateDir(PassMgr::GetDir());
    std::string dump_poly_dir;
    if (!g_attrs.GetStr(kDumpPolyDir, &dump_poly_dir) || lower_list) {
      dump_poly_dir = PassMgr::GetDir() + "/poly";
      g_attrs.Set(kDumpPolyDir, StringImm::make(dump_poly_dir));
      CreateDir(dump_poly_dir);
    }
  }
}

LowerData LowerDataNode::make() {
  auto n = make_node<LowerDataNode>();
  return LowerData(n);
}

LowerData LowerDataNode::make(Schedule sch, const Array<NodeRef> &args, const Map<Tensor, Buffer> &binds,
                              const Map<std::string, NodeRef> &attrs, const std::string &target,
                              const std::string &name, const BuildConfig &config, bool polyhedral, bool tuning,
                              bool simple_mode, const Array<NodeRef> &shape_vars, const Array<Integer> &split_index,
                              const Array<NodeRef> &arg_list_0, const Map<Tensor, Buffer> &binds_0) {
  auto node = make_node<LowerDataNode>();

  node->args = args;
  node->arg_list_0 = arg_list_0;
  node->attrs = attrs;
  node->binds = binds;
  node->binds_0 = binds_0;
  node->config = config;
  node->name = name;
  node->polyhedral = polyhedral;
  node->sch = sch;
  node->shape_vars = shape_vars;
  node->simple_mode = simple_mode;
  node->split_index = split_index;
  node->target = target;
  node->tuning = tuning;

  return LowerData(node);
}
TVM_REGISTER_NODE_TYPE(LowerDataNode);
TVM_STATIC_IR_FUNCTOR(IRPrinter, vtable).set_dispatch<LowerDataNode>([](const ObjectRef &node, IRPrinter *p) {
  auto *data = static_cast<const LowerDataNode *>(node.get());
  std::stringstream ss;
  ss << "{" << std::endl;
  ss << "  name: " << data->name << std::endl;

  ss << "  args: " << std::endl;
  for (auto arg : data->args) {
    ss << "    " << arg << std::endl;
  }

  ss << "  arg_list_0: " << std::endl;
  for (auto arg_list : data->arg_list_0) {
    ss << "    " << arg_list << std::endl;
  }

  ss << "  binds: " << std::endl;
  for (auto iter : data->binds) {
    ss << "    " << iter.first << ": " << iter.second << std::endl;
  }

  ss << "  binds_0: " << std::endl;
  for (auto iter : data->binds_0) {
    ss << "    " << iter.first << ": " << iter.second << std::endl;
  }
  ss << "  attrs: " << std::endl;
  for (auto iter : data->attrs) {
    ss << "    " << iter.first << ": " << iter.second << std::endl;
  }

  ss << "  split index: [";
  for (auto i : data->split_index) {
    ss << i << ", ";
  }
  ss << "]" << std::endl;

  ss << "  polyhedral: " << data->polyhedral << std::endl;
  ss << "  simple mode: " << data->simple_mode << std::endl;
  ss << "  target: " << data->target << std::endl;
  ss << "  tuning: " << data->tuning << std::endl;
  ss << "}";
  p->stream << ss.str();
});

LowerImpl &LowerImpl::Instance() {
  static LowerImpl lower_impl;
  return lower_impl;
}

void LowerImpl::Register(const std::string &target, std::function<NodeRef(const LowerData &, bool)> impl) {
  if (impls_.find(target) != impls_.end()) {
    LOG(ERROR) << "Impl for " << target << " is all ready exist!";
    return;
  }

  impls_.insert({target, impl});
}

std::string GetErrorHint(const std::string &target) {
  static std::unordered_map<std::string, std::string> error_hint = {
    {"cce",
     "Can not enable target cce, because akg Ascend backend's binary files are not linked to"
     " libakg.so during the compiling process, please perform the following steps:\n"
     "1. Check if git lfs is installed:\n"
     "   which git-lfs\n"
     "2. If git lfs is not installed, then you need to install git lfs, refer"
     " https://github.com/git-lfs/git-lfs/wiki/installation\n"
     "3. After installing git lfs, do not forget executing the following command:\n"
     "   git lfs install\n"
     "4. Download the files tracked by git lfs:\n"
     "   cd akg_source_dir (e.g. cd /home/user_name/akg)\n"
     "   git lfs pull\n"
     "5. Re-compile the source codes"}};

  if (error_hint.find(target) == error_hint.end()) {
    return std::string("Unsupport lower for ") + target;
  }

  return error_hint[target];
}

NodeRef LowerImpl::Run(const LowerData &data, bool get_stmt) {
  Target target = Target::Create(data->target);
  CHECK(impls_.find(target->target_name) != impls_.end()) << GetErrorHint(target->target_name);
  return impls_[target->target_name](data, get_stmt);
}

Stmt LowerInitWithSchedule(LowerData &data) {
  CHECK(data->sch.defined()) << "sch is not defined.";
  ConfigDumpIr(data->name + "_0", data->config, true);

  GetBinds(data->args, data->binds, data->config, &data->arg_list_0, &data->binds_0);
  // Phase 0
  Target target_platform = Target::Create(data->target);
  if (data->polyhedral) {
    if (g_attrs.GetBool(kEnableAutoInline, true)) {
      akg::schedule::AutoInline(data->sch, target_platform, g_attrs.GetBool(kEnableCSE, false));
    }
    if ((target_platform->device_type == kDLGPU || target_platform->device_type == kDLCPU) &&
      (g_attrs.GetBool(kEnableAutoFuse, true) && !g_attrs.GetBool(kEnableMultiDimReduce, false))) {
      std::vector<size_t> split_index;
      akg::schedule::AutoFuse(data->sch, g_attrs.GetStr(kAutoFuseSplit, ""), split_index,
                              g_attrs.GetBool("enable_stitch_fusion", 0));
      data->split_index = Array<Integer>(split_index.begin(), split_index.end());
    }
  }

  data->sch = data->sch.normalize();
  auto bounds = air::schedule::InferBound(data->sch);
  Stmt stmt = make_pass("schedule.ScheduleOps", data->sch, bounds, false);
  if (g_attrs.count(kTensorAttrs) > 0) {
    const auto tensor_attrs = Downcast<Map<Tensor, Map<std::string, NodeRef>>>(g_attrs[kTensorAttrs]);
    stmt = NEXT_PASS(AddTensorAttrs, stmt, tensor_attrs);
  }
  stmt = NEXT_PASS(TensorAccessRewrite, stmt);
  return stmt;
}

bool IsStartsWith(const std::string &str, const std::string &prefix) {
  if (str.size() < prefix.size()) {
    return false;
  }
  std::string compare = str.substr(0, prefix.size());
  return (compare == prefix);
}

void ReplaceWithMicroKernelTensor(std::string micro_kernel_type, Map<Tensor, Buffer> old_buffer_map,
                                  Array<NodeRef> buffer_list, const Map<std::string, NodeRef> &attrs,
                                  Array<NodeRef> &micro_kernel_tensors, Array<Expr> &micro_kernel_vars,
                                  Map<std::string, Array<Array<Expr>>> &micro_kernel_var_pairs) {
  Map<Expr, Expr> symbolic_map;
  Expr const_one = 1;

  if (micro_kernel_type == MicroConv2D) {
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I0"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I1"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I2"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I3"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I4"));
  } else if (micro_kernel_type == MicroBatchMatMul) {
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I0"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I1"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I2"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I3"));
  } else if (micro_kernel_type == MicroMatMul) {
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I0"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I1"));
    micro_kernel_vars.push_back(Variable::make(Int(BIT32), "I2"));
  }

  for (const auto &buffer : buffer_list) {
    Array<Expr> symbolic_shape;
    Array<Array<Expr>> vars;
    std::string name = Downcast<Buffer>(buffer)->name;
    Tensor old_tensor;
    for (auto it : old_buffer_map) {
      if (it.second->name == name) {
        old_tensor = it.first;
        break;
      }
    }
    std::string tensor_name = old_tensor->op->func_name();

    if (micro_kernel_type == MicroConv2D) {
      // n h w o c, here kernel size is constant

      if (tensor_name == "input_0") {
        // image tensor: n h w c
        // here we need consider stride and pad for input h and w
        symbolic_shape.push_back(micro_kernel_vars[0]);
        // (h_out - 1) * stride - pad_top - pad_bottom + kh + h_round_err
        // (w_out - 1) * stride - pad_left - pad_right + kw + w_round_err
        Array<Expr> pad = Downcast<Array<Expr>>(attrs["pad"]);
        Array<Expr> kernel_size = Downcast<Array<Expr>>(attrs["kernel_size"]);
        Expr stride = Downcast<Expr>(attrs["stride"]);
        Expr h_in = Simplify((micro_kernel_vars[1] - 1) * stride - pad[0] - pad[2] + kernel_size[0]);
        Expr w_in = Simplify((micro_kernel_vars[2] - 1) * stride - pad[1] - pad[3] + kernel_size[1]);
        // for some cases like h_in = 14, stride = 2, kh = 1 ==> h_out = 7
        // there exists round error: 14 - ((7 - 1) * 2 + 1) = 1, because (14 - 1) / 2 + 1 = 7 + error
        Tensor output_tensor;
        for (auto it : old_buffer_map) {
          if (it.second->name.find("Conv") != std::string::npos || it.second->name == "unpad") {
            output_tensor = it.first;
            break;
          }
        }

        Expr h_round_err = Simplify(old_tensor->shape[1] -
                                  ((output_tensor->shape[1] - 1) * stride - pad[0] - pad[2] + kernel_size[0]));
        Expr w_round_err = Simplify(old_tensor->shape[2] -
                                  ((output_tensor->shape[2] - 1) * stride - pad[1] - pad[3] + kernel_size[1]));
        symbolic_shape.push_back(h_in + h_round_err);
        symbolic_shape.push_back(w_in + w_round_err);
        symbolic_shape.push_back(micro_kernel_vars[4]);

        int n_axis = old_tensor->shape[0].as<IntImm>()->value;
        int c_in_axis = old_tensor->shape[3].as<IntImm>()->value;
        
        if (n_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[0]});
        }
        if (pad[2].as<IntImm>()->value != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[1] + pad[0], h_in + pad[0]});
        }
        if (pad[3].as<IntImm>()->value != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[2] + pad[1], w_in + pad[1]});
        }
        if (c_in_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[3], micro_kernel_vars[4]});
        }
      
      } else if (tensor_name == "input_1") {
        // kernel tensor: o kh kw c
        symbolic_shape.push_back(micro_kernel_vars[3]);
        symbolic_shape.push_back(old_tensor->shape[1]);
        symbolic_shape.push_back(old_tensor->shape[2]);
        symbolic_shape.push_back(micro_kernel_vars[4]);

        int c_out_axis = old_tensor->shape[0].as<IntImm>()->value;
        int c_in_axis = old_tensor->shape[3].as<IntImm>()->value;
        if (c_out_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[3]});
        }
        if (c_in_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[3], micro_kernel_vars[4]});
        }

      } else if (IsStartsWith(tensor_name, "input")) {
        // elementwise tensor: (1, o, n h w o)
        if (old_tensor->shape.size() == 1) {
          if (Equal(old_tensor->shape[0], const_one)) {
            symbolic_shape.push_back(const_one);
          } else {
            symbolic_shape.push_back(micro_kernel_vars[3]);

            int c_out_axis = old_tensor->shape[0].as<IntImm>()->value;
            if (c_out_axis % NUM_32 != 0) {
              vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[3]});
            }
          }

        } else {
          for (size_t i = 0; i < old_tensor->shape.size(); i++) {
            symbolic_shape.push_back(micro_kernel_vars[i]);
          }

          int n_axis = old_tensor->shape[0].as<IntImm>()->value;
          int c_out_axis = old_tensor->shape[3].as<IntImm>()->value;
          if (n_axis % NUM_32 != 0) {
            vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[0]});
          }
          if (c_out_axis % NUM_32 != 0) {
            vars.push_back(Array<Expr>{old_tensor->shape[3], micro_kernel_vars[3]});
          }
        }

      } else {
        // output tensor: n h w o
        for (size_t i = 0; i < old_tensor->shape.size(); i++) {
          symbolic_shape.push_back(micro_kernel_vars[i]);
        }

        int n_axis = old_tensor->shape[0].as<IntImm>()->value;
        int c_out_axis = old_tensor->shape[3].as<IntImm>()->value;
        if (n_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[0]});
        }
        if (c_out_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[3], micro_kernel_vars[3]});
        }
      }
    
    } else if (micro_kernel_type == MicroBatchMatMul) {
      // B M N K
      if (tensor_name == "input_0") {
        // A tensor: B M K
        symbolic_shape.push_back(micro_kernel_vars[0]);
        symbolic_shape.push_back(micro_kernel_vars[1]);
        symbolic_shape.push_back(micro_kernel_vars[3]);

        int m_axis = old_tensor->shape[1].as<IntImm>()->value;
        int k_axis = old_tensor->shape[2].as<IntImm>()->value;
        if (m_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[1]});
        }
        if (k_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[2], micro_kernel_vars[3]});
        }
      
      } else if (tensor_name == "input_1") {
        // B tensor: B K N
        symbolic_shape.push_back(micro_kernel_vars[0]);
        symbolic_shape.push_back(micro_kernel_vars[3]);
        symbolic_shape.push_back(micro_kernel_vars[2]);

        int k_axis = old_tensor->shape[1].as<IntImm>()->value;
        int n_axis = old_tensor->shape[2].as<IntImm>()->value;
        if (k_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[3]});
        }
        if (n_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[2], micro_kernel_vars[2]});
        }

      } else if (IsStartsWith(tensor_name, "input")) {
        // elementwise tensor: (N, B M N)
        if (old_tensor->shape.size() == 1) {
          if (Equal(old_tensor->shape[0], const_one)) {
            symbolic_shape.push_back(const_one);
          } else {
            symbolic_shape.push_back(micro_kernel_vars[2]);

            int n_axis = old_tensor->shape[0].as<IntImm>()->value;
            if (n_axis % NUM_32 != 0) {
              vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[2]});
            }
          }

        } else {
          for (size_t i = 0; i < old_tensor->shape.size(); i++) {
            symbolic_shape.push_back(micro_kernel_vars[i]);
          }

          int m_axis = old_tensor->shape[1].as<IntImm>()->value;
          int n_axis = old_tensor->shape[2].as<IntImm>()->value;
          if (m_axis % NUM_32 != 0) {
            vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[1]});
          }
          if (n_axis % NUM_32 != 0) {
            vars.push_back(Array<Expr>{old_tensor->shape[2], micro_kernel_vars[2]});
          }
        }

      } else {
        // output tensor: B M N
        for (size_t i = 0; i < old_tensor->shape.size(); i++) {
          symbolic_shape.push_back(micro_kernel_vars[i]);
        }

        int m_axis = old_tensor->shape[1].as<IntImm>()->value;
        int n_axis = old_tensor->shape[2].as<IntImm>()->value;
        if (m_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[1]});
        }
        if (n_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[2], micro_kernel_vars[2]});
        }
      }
    
    } else if (micro_kernel_type == MicroMatMul) {
      // M N K
      if (tensor_name == "input_0") {
        // A tensor: M K
        symbolic_shape.push_back(micro_kernel_vars[0]);
        symbolic_shape.push_back(micro_kernel_vars[2]);

        int m_axis = old_tensor->shape[0].as<IntImm>()->value;
        int k_axis = old_tensor->shape[1].as<IntImm>()->value;
        if (m_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[0]});
        }
        if (k_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[2]});
        }
      
      } else if (tensor_name == "input_1") {
        // B tensor: N K
        symbolic_shape.push_back(micro_kernel_vars[1]);
        symbolic_shape.push_back(micro_kernel_vars[2]);

        int n_axis = old_tensor->shape[0].as<IntImm>()->value;
        int k_axis = old_tensor->shape[1].as<IntImm>()->value;
        if (n_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[1]});
        }
        if (k_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[2]});
        }

      } else if (IsStartsWith(tensor_name, "input")) {
        // elementwise tensor: (N, M N)
        if (old_tensor->shape.size() == 1) {
          if (Equal(old_tensor->shape[0], const_one)) {
            symbolic_shape.push_back(const_one);
          } else {
            symbolic_shape.push_back(micro_kernel_vars[1]);

            int n_axis = old_tensor->shape[0].as<IntImm>()->value;
            if (n_axis % NUM_32 != 0) {
              vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[1]});
            }
          }

        } else {
          for (size_t i = 0; i < old_tensor->shape.size(); i++) {
            symbolic_shape.push_back(micro_kernel_vars[i]);
          }

          int m_axis = old_tensor->shape[0].as<IntImm>()->value;
          int n_axis = old_tensor->shape[1].as<IntImm>()->value;
          if (m_axis % NUM_32 != 0) {
            vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[0]});
          }
          if (n_axis % NUM_32 != 0) {
            vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[1]});
          }
        }

      } else {
        // output tensor: M N
        for (size_t i = 0; i < old_tensor->shape.size(); i++) {
          symbolic_shape.push_back(micro_kernel_vars[i]);
        }

        int m_axis = old_tensor->shape[0].as<IntImm>()->value;
        int n_axis = old_tensor->shape[1].as<IntImm>()->value;
        if (m_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[0], micro_kernel_vars[0]});
        }
        if (n_axis % NUM_32 != 0) {
          vars.push_back(Array<Expr>{old_tensor->shape[1], micro_kernel_vars[1]});
        }
      }
    }

    micro_kernel_var_pairs.Set(tensor_name, vars);

    for (size_t i = 0; i < symbolic_shape.size(); i++) {
      auto shape_var = symbolic_shape[i];
      auto shape_val = old_tensor->shape[i];
      if (symbolic_map.count(shape_var) == 0) {
        symbolic_map.Set(shape_var, shape_val);
      } else {
        CHECK(Equal(symbolic_map[shape_var], shape_val)) << "Microkernel: " << micro_kernel_type << "'s " <<
        symbolic_shape[i] << " not equal";
      }
    }

    micro_kernel_tensors.push_back(placeholder(symbolic_shape, old_tensor->dtype, tensor_name));
  }
}

}  // namespace akg
