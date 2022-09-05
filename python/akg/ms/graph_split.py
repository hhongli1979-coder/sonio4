import os
import json
import multiprocessing
import json.decoder as jd
import logging
import traceback
import copy

from akg.utils import auto_tuning
import akg.utils as utils
from auto_graph_split.graph_runner import GraphRunner
from auto_graph_split.graph_tuner import GraphTuner
from auto_graph_split.utils import GraphTuneConfig
from auto_graph_split.utils import str_to_list
from .utils import get_target_from_processor


def _init_graph_tune_attrs(attrs):
    if attrs is None:
        attrs = {}
    tune_level = attrs.get("online_tuning", 0)
    if tune_level == 0:
        # heuristic plan for graph split
        attrs["trials"] = -1
        attrs["heuristic_plan"] = "naive"
    else:
        # tune for graph split
        attrs["heuristic_plan"] = "all"
        if tune_level == 2:
            # tune codegen for best micrographs
            attrs["enable_op_tune"] = 1
            attrs["save_best_kernel_meta"] = True

    if attrs.get("repository_path"):
        attrs["result_path"] = attrs.get("repository_path")

    if not attrs.get("result_path"):
        attrs["result_path"] = "split_tuning"

    if os.environ.get("AKG_TUNE_THREADS"):
        attrs["akg_num_threads"] = int(os.environ.get("AKG_TUNE_THREADS"))
    if os.environ.get("AKG_NUM_THREADS"):
        attrs["akg_num_threads"] = int(os.environ.get("AKG_NUM_THREADS"))

    attrs["tune_stitch"] = True
    return attrs


def _config_graph_tune_attrs(attrs, target):
    if target == utils.CPU:
        attrs["split_independent_graph"] = False
        if attrs.get("enable_op_tune"):
            attrs["max_job_running"] = 1
        attrs["enable_post_fuse_standalone"] = True
        attrs["compare_mode"] = 0  # temporarily skip compare for AKG-Matmul

    if target not in [utils.CUDA, utils.CPU]:
        print("Platform {} not supported for stitch tuning now, disable it.".format(target))
        attrs["tune_stitch"] = False


def _start_poly_graph_split(kernel_info, attrs, runner=None):
    """use polyhedral model to split graph."""
    # 1. init
    op_name = kernel_info.get("op")
    if not op_name:
        print("Invalid kernel, no kernel name: {}".format(kernel_info))
        return None
    attrs = _init_graph_tune_attrs(attrs)
    if not attrs.get("json_name"):
        attrs["json_name"] = op_name + ".json"
    processor = kernel_info.get('process', utils.CUDA)
    _config_graph_tune_attrs(attrs, processor)
    tune_cfg = GraphTuneConfig.from_dict(attrs)
    print("Start graph tune with config: {}".format(tune_cfg.to_dict()))

    if not os.path.exists(tune_cfg.result_path):
        os.mkdir(tune_cfg.result_path)

    subgraph_cache_path = tune_cfg.log_path + "/" + tune_cfg.subgraph_repo_path
    if not runner:
        runner = GraphRunner(compare_mode=tune_cfg.compare_mode, subgraph_cache_path=subgraph_cache_path)
    else:
        runner.subgraph_cache_path = subgraph_cache_path
    runner.switch_task(get_target_from_processor(processor))

    # 2. start tuning
    graph_tuner = GraphTuner(main_graph=json.dumps(kernel_info),
                             runner=runner,
                             tune_cfg=tune_cfg)
    best_tune_result = graph_tuner.tune()

    result_path = attrs.get("result_path", "split_tuning")

    def _wrap_result(best_tune_result):
        nonlocal result_path
        nonlocal kernel_info
        nonlocal attrs
        wrap_result = dict()
        best_split = dict()
        split_result = [-1, ] * len(kernel_info.get("op_desc"))
        tune_split = best_tune_result.get("tuned_graph_split")
        tune_result = best_tune_result.get("tune_result", {})
        for idx, k in enumerate(sorted(tune_split)):
            nodes = tune_split[k]
            for n in nodes:
                split_result[n] = idx
        best_split["group_num"] = len(tune_split)
        best_split["split_result"] = split_result
        if -1 in split_result:
            print("Graph Tune Fail: {}".format(kernel_info.get("op")))
            return None
        valid_for_akg = [1, ] * best_split["group_num"]
        tuned_valid_for_akg = tune_result.get("valid_for_akg")
        if tuned_valid_for_akg:
            try:
                tuned_valid_for_akg = str_to_list(tuned_valid_for_akg)
                if tuned_valid_for_akg:
                    valid_for_akg = [int(v) for v in tuned_valid_for_akg]
            except:
                pass
        best_split["graph_mode"] = []
        for is_valid in valid_for_akg:
            if is_valid:
                best_split["graph_mode"].append("composite")
            else:
                best_split["graph_mode"].append("basic")
        graph_attrs = dict()
        detail_info = best_tune_result.get("tune_result", {})
        if detail_info.get("attrs"):
            enable_atomic_graph_idx = detail_info.get("attrs").get("enable_atomic_graph_idx")
            enable_atomic_graph_idx = str_to_list(enable_atomic_graph_idx)
            graph_attrs["enable_atomic_add"] = [list(tune_split.values())[gidx][-1] for gidx in enable_atomic_graph_idx]
        if detail_info.get("stitch_buffer"):
            stitch_op = detail_info.get("stitch_buffer")
            stitch_op = str_to_list(stitch_op)
            if stitch_op:
                graph_attrs["buffer_stitch"] = {"stitch_op": stitch_op}
        if len(graph_attrs) > 0:
            best_split["attrs"] = graph_attrs

        wrap_result["graph_split"] = best_tune_result
        if attrs.get("repository_path"):
            repo_path = attrs.get("repository_path") + "/repo_op_tiling.json"
        else:
            try:
                from akg.composite.build_module import get_repository_file_path
                repo_path = get_repository_file_path(kernel_info, {})
            except:
                repo_path = None
        print("Op repo_path = {}".format(repo_path))
        if repo_path and os.path.exists(repo_path):
            try:
                with open(repo_path, "r") as f:
                    op_tune_repo = json.loads(f.read())
                from akg.composite.build_module import generate_trait
                hash_key = generate_trait(kernel_info)
                for key in hash_key:
                    if op_tune_repo.get(key):
                        op_tune_repo = op_tune_repo.get(key)
                if isinstance(op_tune_repo, dict) and op_tune_repo.get("metadata", {}).get("attrs"):
                    wrap_result["op_attrs"] = op_tune_repo.get("metadata", {}).get("attrs")
            except Exception as e:
                print("Load op tune result error: {}".format(e))

        try:
            with open(result_path + "/" + op_name + "_detail.json", "w") as f:
                f.write(json.dumps(wrap_result, indent=4))
        except:
            pass

        return best_split

    well_format_result = _wrap_result(best_tune_result)
    if well_format_result:
        try:
            if not os.path.exists(result_path):
                os.mkdir(result_path)
            with open(result_path + "/" + op_name + ".json", "w") as f:
                f.write(json.dumps(well_format_result))
        except:
            pass

    return well_format_result


def singleprocessing_tune_graph_split(json_str, attrs=None, graph_runner=None, task_res=None, task_id=None):
    if attrs is None:
        attrs = {}
    try:
        kernel_info = json.loads(json_str)
        if isinstance(attrs, str):
            attrs = json.loads(attrs)
    except jd.JSONDecodeError:
        logging.error(traceback.format_exc())
        return False

    try:
        result = _start_poly_graph_split(kernel_info, attrs, graph_runner)
        print("Finish single process tune, result = {}".format(result))
        if task_res is not None and task_id is not None:
            task_res[task_id] = result
        return True
    except Exception as e:
        raise e


def multiprocessing_tune_graph_split(json_dir, attrs=None):
    all_files = auto_tuning.get_all_infos_from_path(json_dir)

    process_tasks = []
    task_res = multiprocessing.Manager().dict()

    jobs_running = 0

    attrs = _init_graph_tune_attrs(attrs)
    result_path = attrs.get("result_path", "split_tuning")
    if not os.path.exists(result_path):
        os.mkdir(result_path)

    if os.environ.get("GRAPH_REPO_PATH"):
        repo_name = os.environ.get("GRAPH_REPO_PATH")
    else:
        repo_name = result_path + "/repo_graph_split.json"
    final_result = dict()

    if os.path.exists(repo_name):
        with open(repo_name, "r") as f:
            final_result.update(json.loads(f.read()))

    def _can_skip_tune(op_name, desc_d):
        nonlocal final_result
        nonlocal attrs
        result = None
        result_path = attrs.get("result_path", ".")
        alread_tuned = os.path.exists(result_path + "/" + op_name + ".json")
        if alread_tuned:
            try:
                with open(result_path + "/" + op_name + ".json", "r") as f:
                    result = json.loads(f.read())
                    print("Already tune: {}".format(result))
            except:
                pass
        not_supported = False
        if op_name in final_result:
            prev_result = final_result.get(op_name)
            if prev_result and -1 not in prev_result["split_result"] and prev_result["group_num"] == len(prev_result["graph_mode"]):
                alread_tuned = True
                result = prev_result
                with open(result_path + "/" + op_name + ".json", "w") as f:
                    f.write(json.dumps(prev_result))
        # fill in not supported ops name here
        not_supported_ops = set()
        op_desc = desc_d.get("op_desc")
        for op in op_desc:
            if op.get("name") in not_supported_ops:
                not_supported = True
                break

        return alread_tuned or not_supported, result

    i = -1

    graph_runner = GraphRunner()
    file_index = dict()

    for _, (path, info_file) in enumerate(all_files):
        # 1. get valid info
        if not info_file.endswith(".info"):
            continue

        with open(path + "/" + info_file, 'r') as f:
            desc = f.read()
            desc_d = json.loads(desc)

        op_name = desc_d.get("op")
        can_skip, result = _can_skip_tune(op_name, desc_d)

        if can_skip and not result:
            print("Skip tune {}, result = {}".format(info_file, result))
            continue

        i += 1
        file_index[i] = op_name

        if result:
            print("Load previous result for graph {}, result = {}".format(info_file, result))
            task_res[i] = result
            continue
        # 2. init runner
        target = desc_d.get("process")
        graph_runner.switch_task(target)
        _config_graph_tune_attrs(attrs, target)
        max_jobs_running = attrs.get("max_job_running", 4)

        p = multiprocessing.Process(target=singleprocessing_tune_graph_split,
                                    args=(desc, attrs, graph_runner, task_res, i))
        process_tasks.append(p)
        p.start()
        jobs_running += 1

        if jobs_running >= max_jobs_running:
            while jobs_running >= max_jobs_running:
                jobs_running = 0
                for p in process_tasks:
                    jobs_running += p.is_alive()

    for p in process_tasks:
        p.join()

    for idx, res in task_res.items():
        file_name = file_index[idx]
        if file_name in res:
            print("Invalid result format!!!: {}".format(file_name))
            continue
        final_result[file_name] = copy.deepcopy(res)

    with open(repo_name, "w") as f:
        f.write(json.dumps(final_result, indent=4))
    print(len(final_result))
    return True
