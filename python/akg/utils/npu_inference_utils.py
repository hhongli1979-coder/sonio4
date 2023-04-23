#!/usr/bin/env python3
# coding: utf-8
# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

akg_static_lowered_pass = [
    "ScheduleOps"
    "TensorAccessRewrite",
    "RewriteMultiValueFunc",
    "MathIntrinRewrite",
    "UnifyLoopVars",
    "RenameRealize",
    "CheckShapeParams",
    "AlignPartitionCCE",
    "LoopPartitionCCE",
    "ConvertExtentToCond",
    "ToThreeAddress",
    "InitMatrixcWithBias",
    "StmtCSE",
    "ValueNumbering",
    "HalfReduceSumRewrite",
    "StmtPatternRewrite",
    "CopyPropagation",
    "MathIntrinRewrite",
    "RewriteTensorIndex",
    "UnrollLoop",
    "SinkIfStmt",
    "AutoPoly",
    "ExprPatternRewrite",
    "HoistMatrixcInit",
    "FixMadAttrsForNpuInference",
    "AutoMadPragmaAttr",
    "PostFusion",
    "ReduceFusionOpt",
    "PostProcessImg2col",
    "PromoteIfStmt",
    "BypassL1",
    "LoadIm2colTrans",
    "LoopNormlize",
    "CopyPropagation",
    "ConvertCondToExtent",
    "StorageFlatten",
    "SinkAllocate",
    "MergeLoops",
    "InjectMultiCore",
    "AutoDoubleBuffer",
    "AutoPragmaForNpuInference",
    "UnifyLoopVars",
    "NpuInferenceAdapter",
    "ElementwiseFlatten",
    "AnalyzeMinAlignStatic",
    "RealizeCompress",  # enable it to reduce storage allocation
    "CastFilter",  # enable it to reduce storage allocation (in ascend matmul)
    "LoopSwitchHoist",  # enable it to reduce storage allocation (in ascend reduction)
    "PackStore",  # disbale pack and recover store because it generates TBE-unsupported insns
    "RecoverStore",  # (269673 -> 268841)  # disable it for now to support atomic reduction

    # "GatherLoopInfo",  # disable it for ascend matmul, otherwise undefined-variable in attr
    "InvariantHoist",  # enable it will cause matmul failure (for 1 will be eliminated)
    "HoistInsn",
    "Simplify",
    "RemoveNoOp",
    ]

akg_dynamic_lowered_pass = [
    "ElementwiseFlatten",
    # "RewriteMultiValueFunc",
    # "RenameRealize",
    # "SubstituteDivVar",
    "ScheduleOps"
    "TensorAccessRewrite",
    "RewriteMultiValueFunc",
    "MathIntrinRewrite",
    "UnifyLoopVars",
    "CheckShapeParams",
    "AlignPartitionCCE",
    "LoopPartitionCCE",
    "ConvertExtentToCond",
    "ToThreeAddress",
    "StmtCSE",
    "ValueNumbering",
    "HalfReduceSumRewrite",
    "StmtPatternRewrite",
    "CopyPropagation",
    "MathIntrinRewrite",
    "RewriteTensorIndex",
    "UnrollLoop",
    "SinkIfStmt",
    "AutoPoly",
    "ExprPatternRewrite",
    "HoistMatrixcInit",
    "FixMadAttrsForNpuInference",
    "AutoMadPragmaAttr",
    "PostFusion",
    "ReduceFusionOpt",
    "PostProcessImg2col",
    "PromoteIfStmt",
    "BypassL1",
    "LoadIm2colTrans",
    "LoopNormlize",
    "CopyPropagation",
    "ConvertCondToExtent",
    "StorageFlatten",
    # "SinkAllocate",
    # "MergeLoops",
    # "PackStore",
    "InjectMultiCore",
    "InjectMultiCoreVar",  # dynamic shape需要和多核pass一起开或关
    # "AutoDoubleBuffer",
    "AutoPragmaForNpuInference",
    "UnifyLoopVars",
    "NpuInferenceAdapter",
    # "IsolateLoops",
    # "PromoteLetStmt",
    "CollectExternalCall",
    "CastKernelParams",
    # "RealizeCompress",
    # "AnalyzeMinAlignStatic",
    # "CastFilter",
    # "RecoverStore",  # (269673 -> 268841)
    ]

def get_akg_lowered_passes(is_dynamic=False):
    return akg_dynamic_lowered_pass if is_dynamic else akg_static_lowered_pass

def save_tvm_node_to_json(node, name):
    if isinstance(node, (list, tuple)):
        save_list_to_json(node, name, save_type="tvm")
    else:
        import akg
        with open(name + ".json", "w") as f:
            s = akg.tvm.save_json(node)
            f.write(s)

def save_list_to_json(save_list, name, save_type):
    import akg
    import json
    args_dict = {}
    for i, node in enumerate(save_list):
        if save_type == "tvm":
            args_dict[i] = akg.tvm.save_json(node)
        else:
            args_dict[i] = node

    with open(name + ".json", "w") as f:
        s = json.dumps(args_dict)
        f.write(s)

def load_gen_data_args_from_json():
    args = []
    import os
    if os.path.exists("GEN_DATA.json"):
        with open("GEN_DATA.json", "r") as f:
            str_args = f.read()
            import json
            dict_args = json.loads(str_args)
            for i in sorted([int(idx) for idx in dict_args.keys()]):
                item = dict_args[str(i)]
                if isinstance(item, list):
                    item = tuple(item)
                args.append(item)
    return args

def clean_env():
    import gc
    import sys

    imported_modules = set(sys.modules.keys())
    for obj_key in imported_modules:
        if "conda" in obj_key:
            continue
        if "akg" in obj_key or "topi" in obj_key or "tvm" in obj_key:
            del sys.modules[obj_key]
            try:
                del globals()[obj_key]
            except KeyError:
                pass
            try:
                del locals()[obj_key]
            except KeyError:
                pass

    gc.collect()


def soc_init():
    import tvm
    func = tvm.get_global_func("cce.product_init")
    soc_version = "Ascend910"
    core_type = "AiCore"
    aicore_num = "32"
    l1_fusion = "false"
    value = func(soc_version, core_type, aicore_num, l1_fusion)
    print("Init value ", value)


def auto_init_soc():
    from te import platform as cceconf
    soc_ver_info = "Ascend910"
    cceconf.te_set_version(soc_ver_info)


def build_npu_for_akg(inputs_num=0,
                      evaluates=None,
                      simple_mode=False,
                      rule=-1,
                      kernel_name_file="KERNEL_NAME.json",
                      kernel_ir_file="AKG.json",
                      kernel_arglist_file="ARGLIST.json",
                      is_dynamic=False):
    print("build_cce_for_akg")
    from tbe.common.buildcfg.default_buildcfg import cce_default_static_build_config, dynamic_build_config_dict
    cfg = cce_default_static_build_config
    cfg.set_attr("dump_cce_code", True)
    cfg.set_attr("save_temp_cce_file", True)
    cfg.set_attr("dump_pass_ir", True)
    cfg.set_attr("dump_pass_ir_to_file", True)

    import te
    import tvm
    from tvm import ir_pass
    from tvm.cce_build_module import add_workspace, _count_time

    tvm._api_internal._EnterBuildConfigScope(cfg)

    use_akg = False
    import os
    name = ""
    if os.path.exists(kernel_name_file):
        with open(kernel_name_file, "r") as f:
            name = f.read()
    print("Name = ", name)

    os.environ["MS_DUMP_TBE_IR"] = "1"
    os.environ["MS_TBE_DUMP_IR_PATH"] = name + "_tbeir"

    if os.path.exists(kernel_ir_file):
        use_akg = True
        with open(kernel_ir_file, "r") as f:
            stmt = tvm.load_json(f.read())


    if os.path.exists(kernel_arglist_file):
        print("Start loading arglist")
        with open(kernel_arglist_file, "r") as f:
            import json
            args_dict = json.loads(f.read())
            arg_list = []
            for i in args_dict.keys():
                arg_list.append(tvm.load_json(args_dict[i]))
            print("Load arg list finished: {}".format(arg_list))
        if isinstance(arg_list[0], tvm.tensor.Tensor):
            print("Conver Tensor in arglist to Var")
            arg_list = [tvm.expr.Var(tensor_arg.op.name, tensor_arg.dtype) for tensor_arg in arg_list if "fake" not in tensor_arg.op.name]
        print("ArgList = {}".format(arg_list))

    if not use_akg:
        raise ValueError("No json, exit.")

    try:
        print("Auto Soc Init ")
        auto_init_soc()
    except Exception as e:
        print("Auto Soc Init fail: {}".format(e))
        try:
            print("Manual Ascend910 Soc Init")
            soc_init()
        except Exception as e:
            print("Manual Ascend910 Soc Init fail: {}".format(e))

    # _static_lower_phase_0
    stmt = ir_pass.InjectSocVersion(stmt)
    stmt = ir_pass.DeduceOpPlatform(stmt)

    def _emit_with_dynamic_func(idx, cfg, stmt):
        if idx == 2:
            from te.platform.cce_build import dynamic_build_config
            with dynamic_build_config:
                return ir_pass.EmitInsn(stmt)
        elif idx == 1:
            original_dict = {}
            for key, value in dynamic_build_config_dict.items():
                original_dict[key] = cfg.get_attr(key)
                cfg.set_attr(key, value)
            return ir_pass.EmitInsn(stmt)
        elif idx == 0:
            cfg.set_attr("dynamic_shape", True)
            return ir_pass.EmitInsn(stmt)
        else:
            cfg.set_attr("dynamic_shape", False)
            print("Static Emit!")
            return ir_pass.EmitInsn(stmt)

    use_dynamic_emit = True
    if use_dynamic_emit:
        for idx in range(3):
            try:
                stmt = _emit_with_dynamic_func(idx, cfg, stmt)
                break
            except Exception as e:
                print("Idx {} fail : {}".format(idx, e))
    else:
        stmt = _emit_with_dynamic_func(4, cfg, stmt)

    print("Emit insn:\n", stmt)
    # phase 1 _static_lower_phase_emit_insn
    from tbe.tvm.runtime import cce_runtime
    stmt = ir_pass.InjectMultiCoreSync(stmt, arg_list,
                                       cce_runtime.tbe_workspace_size_list_length())
    stmt = ir_pass.SplitCoproc(stmt)
    stmt = ir_pass.SequenceSprInsn(stmt)

    # phase 2
    stmt = ir_pass.TikDoubleBufferSupport(stmt)
    stmt = ir_pass.InjectPipeBuffer(stmt)
    stmt = ir_pass.OptimizeDMA(stmt)
    stmt, buffer_list = ir_pass.SubstituteInstr(stmt)
    arg_list = add_workspace(buffer_list, arg_list)
    stmt = ir_pass.InjectAccessPtrMSG(stmt)
    stmt = ir_pass.InjectPipe(stmt)
    not_tik_flag = True
    if not_tik_flag:
        stmt = ir_pass.DeSequenceSprInsn(stmt)
        stmt = ir_pass.CanonicalSimplify(stmt)
        stmt = ir_pass.SetSPROptimizer(stmt)
    if cfg.enable_const_fold:
        stmt = ir_pass.ConstantFolding(stmt)
    if not simple_mode:
        stmt = ir_pass.LoopPartition(stmt, cfg.partition_const_loop)
    if cfg.disable_vectorize:
        stmt = ir_pass.SkipVectorize(stmt)
    else:
        stmt = ir_pass.VectorizeLoop(stmt)
    stmt = ir_pass.InjectVirtualThread(stmt)

    # phase 3 _static_lower_phase_3
    vector_functions = []
    stmt, need_rollback = ir_pass.StorageRewriteCCE(stmt, vector_functions)
    stmt = ir_pass.ReorderProcess(stmt)
    if cfg.tik and not tik_hybrid and cfg.dynamic_tik:
        stmt = ir_pass.TikDynamicShapeAllocMem(stmt)
    stmt = ir_pass.UnrollLoop(
        stmt,
        cfg.auto_unroll_max_step,
        cfg.auto_unroll_max_depth,
        cfg.auto_unroll_max_extent,
        cfg.unroll_explicit)

    stmt = ir_pass.AutoFuseBuffer(stmt)
    stmt = ir_pass.SetCacheMode(stmt, inputs_num, arg_list)
    stmt = ir_pass.Simplify(stmt)
    stmt = ir_pass.GMConflictElimination(stmt)
    stmt, buffer_list = ir_pass.MarkScalarCoreType(stmt)
    arg_list = add_workspace(buffer_list, arg_list)

    # phase 4 _static_lower_phase_4
    stmt = ir_pass.JumpInstructionElimination(stmt)
    stmt = ir_pass.InjectSync(stmt)
    stmt = ir_pass.PackIntrinArgConfig(stmt)
    stmt = ir_pass.RemoveAccessPtrMSG(stmt)
    stmt = ir_pass.Simplify(stmt)
    stmt = ir_pass.GmAddrPrompt(stmt)
    stmt = ir_pass.InsertCheckInvalidAccessOfDDR(stmt)
    stmt = ir_pass.LowerStorageAccessInfo(stmt)
    stmt = ir_pass.RemoveNoOp(stmt)
    if not cfg.disable_select_rewriting:
        stmt = ir_pass.RewriteUnsafeSelect(stmt)
    stmt = ir_pass.DeviceMark(stmt)
    if cfg.instrument_bound_checkers:
        stmt = ir_pass.InstrumentBoundCheckers(stmt)
    stmt = ir_pass.ConvertFloorDivToTruncDiv(stmt)
    if evaluates is not None:
        stmt = ir_pass.EvaluateExternVar(stmt, evaluates)
    stmt = ir_pass.MultiCoreConstraintInjector(stmt)
    stmt = ir_pass.BuildVirtualCore(stmt)
    stmt = ir_pass._LowerIntrinStmt(stmt, "cce")

    _count_time(stmt)
    stmt = ir_pass.SplitCoreCode(stmt)
    ir_pass.CCECodegen(stmt, name, arg_list, cfg.restricted_func, rule, vector_functions)

def build_npu_inference(kernel_name, is_dynamic=False, quiet_mode=True):
    import sys
    path_set = set(sys.path)
    for p in path_set:
        if "conda" in p:
            continue
        if "akg" in p:
            sys.path.remove(p)
    
    clean_env()

    build_npu_for_akg(kernel_name_file=kernel_name + "_name.json",
                      kernel_ir_file=kernel_name + "_ir.json",
                      kernel_arglist_file=kernel_name + "_arglist.json",
                      is_dynamic=is_dynamic)
