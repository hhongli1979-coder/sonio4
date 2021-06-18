# Copyright 2020 Huawei Technologies Co., Ltd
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

"""test composite json tuning"""
import os
import sys
import time
import getopt
import logging
import json
import math
from akg.composite.build_module import parallel_json_split, stitch_json_split
from functools import reduce
from akg.auto_tune.job import launch_json
from akg.auto_tune.runner import get_attr_from_config

logging.getLogger().setLevel(logging.WARNING)


def print_usage():
    logging.warning("Usage: python test_composite_tune.py <kernel_meta_path or info_file> [-f] -o <repo.json>")
    logging.warning("\nOptions:")
    logging.warning("<kernel_meta_path or info_file>")
    logging.warning("  kernel_meta directory or single file name, '*.info' or '*.json'.")
    logging.warning("-f")
    logging.warning("  tune for all jsons, including those already in repository")
    logging.warning("-o <repo.json>")
    logging.warning("  relative path of output repository")
    
def CompositePeelAnalyze(desc):
    return desc

def GetPeeledDesc(desc, peeling):
    return desc

def tuning_with_1block(json_str, tune_level=0, repo_path="repo.json", skip_exist=False):
    json_obj = json.loads(json_str)
    json_obj["extra"] = {"BlockMode": "single_block"}
    mod_json_str = json.dumps(json_obj)

    iter_times = [80, 160, 320] if tune_level == 0 else [15, 15, 15]
    self_attrs = None
    tuning_attrs = ['enable_pre_poly_loop_partition',
                    'enable_post_poly_loop_partition']

    best_results = launch_json(debug_mode=False, save_res=True, input_str=mod_json_str,
                               repo_path=repo_path, all_space=False, skip_exist=skip_exist,
                               skip_file=False, extra_tune=False, self_attrs=None,
                               tuning_attrs=tuning_attrs, iter_times=iter_times)

    attrs = {}
    if best_results is not None and len(best_results) == 1:
        bst = best_results[0]
        if bst is not None:
            if isinstance(bst, dict):
                # attrs = bst.get("metadata", {}).get("attrs", {})
                raise RuntimeError("Unspport now...")
            elif bst.best_config is not None:
                best_config = best_results[0].best_config.input
                index_table = best_results[0].index_table
                best_time = best_results[0].best_time
                attrs = get_attr_from_config(best_config, index_table)

    tiling_info = {"elapse": best_time, "args": attrs}
    return tiling_info

def GetPerfTime(descs, peel_tilings):
    return 1.0

def RecoredRepo(desc, args_and_plan):
    pass

def BlockPlan(candidate: list):
    def GetBlocksByCandidate(block_candidate, candidate):
        # here may be can judge with peeling space.
        res = []
        for bc, c in zip(block_candidate, candidate):
            bc = bc if bc > 0 else 1
            peel_max = c[1].dims
            for i in range(bc):
                if (bc - i) > peel_max:
                    block = peel_max
                elif peel_max % (bc - i) == 0:
                    block = bc - i
                    break
            res.append(block)
        return res

    BLOCK_TOTAL = 32
    costs = [peel.dims * tiling["elapse"] for peel, tiling in candidate]
    min_cost = min(costs)
    coefs = [cost / min_cost for cost in costs]
    core_base = BLOCK_TOTAL / sum(coefs)
    block_candidate = [math.floor(coef * core_base) for coef in coefs]
    return GetBlocksByCandidate(block_candidate, candidate)

def tune_parallel_segment(desc_in: str):
    descs, _, _ = parallel_json_split(json.loads(desc_in))
    peels = [CompositePeelAnalyze(desc) for desc in descs]
    candidates = []
    for desc, peel in zip(descs, peels):
        body_desc = GetPeeledDesc(desc, 0) # only tune body.
        best_tiling_info = tuning_with_1block(body_desc) # here should return elapse time and tiling ars
        candidates.append([peel, best_tiling_info])
    block_fusion_pan = BlockPlan(candidates)
    RecoredRepo(desc, [(tile_info["args"], pan) for tile_info, pan in zip(candidates, block_fusion_pan)])

def tune_stitch_segment(desc_in: str):
    descs, _, _, _, _, _ = stitch_json_split(json.loads(desc_in))
    peels = [CompositePeelAnalyze(desc) for desc in descs]
    best_tiling_info = {"perf": float("inf"), "args": None}
    for peel in reduce(lambda x, y: set(x).intersection(set(y)), peels):
        peel_descs = [GetPeeledDesc(desc, peel) for desc in descs]
        peel_tilings = [tuning_with_1block(peel_desc)["args"] for peel_desc in peel_descs]
        perf = GetPerfTime(descs, peel_tilings)
        if perf < best_tiling_info["perf"]:
            best_tiling_info = {"perf": perf, "args": peel_tilings}
    RecoredRepo(desc_in, best_tiling_info["args"])

def tune_composite_segment(json_str, tune_type="parallel", repo_path=repo_path):
    desc_d = json.loads(json_str)
    if tune_type == "parallel":
        tune_parallel_segment(desc_d)
    elif tune_type == "stitch":
        tune_stitch_segment(desc_d)

if __name__ == "__main__":
    try:
        if sys.argv[1] in ("-h", "--help"):
            sys.exit()
        input_str = sys.argv[1]
        if not os.path.isdir(input_str) and not os.path.isfile(input_str):
            logging.warning("ERROR: %s is not a directory or file.", input_str)
            sys.exit()
        options, args = getopt.getopt(sys.argv[2:], "-f-o:")
        skip_exist = True
        repo_path = None
        for option, value in options:
            if option == "-f":
                skip_exist = False
            elif option == "-o":
                repo_path = value
        if not repo_path:
            logging.warning("ERROR: Empty repository path.")
            sys.exit()
    except:
        print_usage()
        sys.exit()

    time_start = time.time()
    tune_composite_segment(input_str, "parallel", repo_path)
    time_end = time.time()
    logging.debug("launch time: %f", time_end - time_start)
