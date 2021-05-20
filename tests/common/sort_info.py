import os
import json
import subprocess
from functools import reduce

info_dir = "./info_dir/"
reduce_files_dir = "./reduce_infos/"
pure_elem_files_dir = "./pure_elem_infos/"
bc_elem_files_dir = "./bc_elem_infos/"

class JsonInfo():
    def __init__(self, desc_dict, file_path):
        self.desc_dict = desc_dict
        self.file_path = file_path
        self.op_types = list()
        self.input_shapes = list()
        self.output_shapes = list()
        self.max_problem_size = float('-inf')
        self.collect_op_type()
        self.collect_op_shapes()

    def collect_op_type(self):
        op_descs = self.desc_dict.get('op_desc')
        for op in op_descs:
            self.op_types.append(op.get('name'))
        print("Finish collect op type, all op types includes {}".format(self.op_types))

    def collect_op_shapes(self):
        op_descs = self.desc_dict.get('op_desc')
        for op in op_descs:
            input_descs = op.get('input_desc')
            while isinstance(input_descs, list) and len(input_descs) > 0 and not isinstance(input_descs[0], dict):
                input_descs = input_descs[0]
            for each_input in input_descs:
                shp = each_input.get('shape')
                problem_size = reduce(lambda x, y: x * y, shp)
                self.max_problem_size = max(self.max_problem_size, problem_size)
                self.input_shapes.append(tuple(shp))

            output_descs = op.get('output_desc')
            for each_output in output_descs:
                shp = each_output.get('shape')
                problem_size = reduce(lambda x, y: x * y, shp)
                self.max_problem_size = max(self.max_problem_size, problem_size)
                self.output_shapes.append(tuple(shp))

        print("Finish collect op shapes, Max problem size = {}, Input shapes = {}; Output shapes = {}".format(self.max_problem_size, self.input_shapes, self.output_shapes))

    def has_reduce(self):
        for op_type in self.op_types:
            if op_type.startswith("Reduce"):
                return True
        return False
    
    def has_broadcast(self):
        all_shapes_set = set(self.input_shapes + self.output_shapes)
        return len(all_shapes_set) != 1

    def __str__(self):
        line = "***********************START********************************************\n"
        for k, v in self.desc_dict.items():
            if isinstance(v, list):
                line += ("*[{}] ---> \n".format(k))
                for sv in v:
                    if isinstance(sv, dict):
                        for kk, vv in sv.items():
                            line += ("**[{}] -> {}\n".format(kk, vv))
                    else:
                        line += str(sv) + "\n"
                    line += ("~~~~~~~~~~~~~~~~~~~~\n")
            else:
                line += ("*{} ---> {}\n".format(k, v))
            line += "===================================\n"
        line += "*********************END**********************************************\n"
        
        return line

def sort_op_type_and_shape(json_info):
    op_path = ""
    if json_info.has_reduce():
        op_path = reduce_files_dir
    elif json_info.has_broadcast():
        op_path = bc_elem_files_dir
    else:
        op_path = pure_elem_files_dir

    if not os.path.exists(op_path):
        subprocess.run("mkdir " + op_path, shell=True)

    problem_size_path = op_path + "shape_" + str(json_info.max_problem_size)
    if not os.path.exists(problem_size_path):
        subprocess.run("mkdir " + problem_size_path, shell=True)
    subprocess.run("cp " + json_info.file_path + " " + problem_size_path , shell=True)



if __name__ == "__main__":
    # 1. sort op type and shape first
    files = os.listdir(info_dir)

    for d in [reduce_files_dir, pure_elem_files_dir, bc_elem_files_dir]:
        if not os.path.exists(d):
            subprocess.run("mkdir " + d, shell=True)

    all_json_info = list()
    for file in files:
        print(file)
        file_path = info_dir + file
        with open(file_path, "r") as f:
            desc_str = f.read()
            desc_dict = json.loads(desc_str)
            json_info = JsonInfo(desc_dict, file_path)
            all_json_info.append(json_info)

    for json_info in all_json_info:
        sort_op_type_and_shape(json_info)

    print("Finish Sort Op type of {} files".format(len(files)))

    # 2. pick each into dst_info
    dst_dir = "./dst_info/"
    if not os.path.exists(dst_dir):
        subprocess.run("mkdir " + dst_dir, shell=True)
    bc_dst_dir = dst_dir + "bc_info/"
    if not os.path.exists(bc_dst_dir):
        subprocess.run("mkdir " + bc_dst_dir, shell=True)
    pure_dst_dir = dst_dir + "pure_info/"
    if not os.path.exists(pure_dst_dir):
        subprocess.run("mkdir " + pure_dst_dir, shell=True)

    final_dst = [pure_dst_dir, bc_dst_dir]
    for op_path, dst_path in zip([pure_elem_files_dir, bc_elem_files_dir], final_dst):

        all_problem_sizes = os.listdir(op_path)
        for problem_size_path in all_problem_sizes:
            files = os.listdir(op_path + problem_size_path)
            if len(files) > 0:
                picked_file = files[0]
                cmd = "cp " + op_path + problem_size_path + "/" + picked_file + " " + dst_path
                print(cmd)
                subprocess.run(cmd, shell=True)


