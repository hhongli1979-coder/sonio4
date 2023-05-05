#!/usr/bin/env python3
# coding: utf-8
# Copyright 2021 Huawei Technologies Co., Ltd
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
    "FixMadAttrsForTBE",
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
    "AutoPragmaV2",
    "UnifyLoopVars",
    "TBEAdapter",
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
    "FixMadAttrsForTBE",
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
    "AutoPragmaV2",
    "UnifyLoopVars",
    "TBEAdapter",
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

def build_cce_with_tbe(kernel_name, is_dynamic=False, quiet_mode=True):
    import sys
    path_set = set(sys.path)
    for p in path_set:
        if "conda" in p:
            continue
        if "akg" in p:
            sys.path.remove(p)
    
    clean_env()

    import te
    import tvm
    from tvm import build_cce_for_akg
    build_cce_for_akg(kernel_name_file=kernel_name + "_name.json",
                      kernel_ir_file=kernel_name + "_ir.json",
                      kernel_arglist_file=kernel_name + "_arglist.json",
                      is_dynamic=is_dynamic)
