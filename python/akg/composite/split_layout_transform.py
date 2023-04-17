import json
from collections import defaultdict
import copy

class LayoutTransformSplitter(object):
  def __init__(self, desc_d, layout_transform_ops):
      self.desc_d = desc_d
      self.layout_transform_ops = layout_transform_ops
      self.ops_num = len(desc_d['op_desc'])
      
      self.tensor_names_list = []
      self.in_tensor_names_list = []
      self.out_tensor_names_list = []
      self.tensor_jsons_map = {}
      
      if desc_d['input_desc'] != None:
        for tensor in desc_d['input_desc']:
          tensor_name = tensor[0]['tensor_name']
          self.in_tensor_names_list.append(tensor_name)
          self.tensor_names_list.append(tensor_name)
          self.tensor_jsons_map[tensor_name] = tensor[0]
        
      for op in desc_d['op_desc']:
        tensor_name = op['output_desc'][0]['tensor_name']
        self.tensor_names_list.append(tensor_name)
        self.tensor_jsons_map[tensor_name] = op['output_desc'][0]
      
      for tensor in desc_d['output_desc']:
        tensor_name = tensor['tensor_name']
        self.out_tensor_names_list.append(tensor_name)
        self.tensor_names_list.append(tensor_name)
        self.tensor_jsons_map[tensor_name] = tensor
        
      self.tensors_num = len(self.tensor_names_list)
      
      self.nodes_num = self.ops_num + self.tensors_num
      self.tensor_name_to_id = {}
      self.id_to_tensor_name = {}
      for i, tensor_name in enumerate(self.tensor_names_list):
        self.tensor_name_to_id[tensor_name] = i + self.ops_num
        self.id_to_tensor_name[i + self.ops_num] = tensor_name
      
      self.in_tensor_ids = tuple(self.tensor_name_to_id[tensor_name] for tensor_name in self.in_tensor_names_list)
      self.out_tensor_ids = tuple(self.tensor_name_to_id[tensor_name] for tensor_name in self.out_tensor_names_list)
      
  def get_name_by_id(self, node_id):
    if node_id < self.ops_num:
      return self.desc_d['op_desc'][node_id]['name']
    else:
      return self.id_to_tensor_name[node_id]
  
  def show_graph_by_name(self, graph_by_id):
    graph_by_name = defaultdict(list)
    for i in range(len(graph_by_id)):
      graph_by_name[self.get_name_by_id(i)].append([self.get_name_by_id(x) for x in graph_by_id[i]])
    return graph_by_name
    
  def construct_graph_by_json(self):
    def get_index_inputs(op_json):
      index_inputs = []
      if op_json['attr'] == None:
        return index_inputs
      for attr in op_json['attr']:
        if(attr['name'] == 'index_inputs'):
          index_inputs = attr['value']
          break
      return index_inputs
    
    def insert_index_tensor_names(op_json, index_tensor_name):
      find_attr = False
      if op_json['attr'] == None:
        op_json['attr'] = []
      for attr in op_json['attr']:
        if(attr['name'] == 'index_tensor_names'):
          attr['value'].append(index_tensor_name)
          find_attr = True
          break
      if not find_attr:
        op_json['attr'].append({
          'data_type': 'listStr',
          'name': 'index_tensor_names',
          'value': [index_tensor_name]
        })
          
    
    self.out_nodes = [list() for _ in range(self.nodes_num)]
    self.in_nodes = [list() for _ in range(self.nodes_num)]   
    for op_id, op in enumerate(self.desc_d['op_desc']):
      index_inputs = get_index_inputs(op)
      for j in range(len(op['input_desc'])):
        if j in index_inputs:
          insert_index_tensor_names(op, op['input_desc'][j][0]['tensor_name'])
          continue
        in_tensor_name = op['input_desc'][j][0]['tensor_name']
        in_tensor_id = self.tensor_name_to_id[in_tensor_name]
        self.out_nodes[in_tensor_id].append(op_id)
        self.in_nodes[op_id].append(in_tensor_id)
        # print('input: ', self.get_name_by_id(op_id), self.get_name_by_id(in_tensor_id))
      for j in range(len(op['output_desc'])):
        out_tensor_name = op['output_desc'][j]['tensor_name']
        out_tensor_id = self.tensor_name_to_id[out_tensor_name]
        self.out_nodes[op_id].append(out_tensor_id)
        self.in_nodes[out_tensor_id].append(op_id)
        # print('output: ', self.get_name_by_id(op_id), self.get_name_by_id(out_tensor_id))
    # print('in_nodes:\n', self.show_graph_by_name(self.in_nodes))
    # print('out_nodes:\n', self.show_graph_by_name(self.out_nodes))
  
  def generate_rebinding_map_by_layout_transform_nodes(self):
    father = [i for i in range(self.nodes_num)]
    def find_father(node_id):
      if(father[node_id] == node_id):
        return node_id
      f = find_father(father[node_id])
      father[node_id] = f
      return f
    for op_id in range(self.ops_num):
      op_name = self.desc_d['op_desc'][op_id]['name']
      if(op_name not in self.layout_transform_ops):
        continue
      target_node = self.in_nodes[op_id][0]
      # print(op_name, self.get_name_by_id(target_node))
      for in_node in self.in_nodes[op_id][1:]:
        father[find_father(in_node)] = find_father(target_node)
      for out_node in self.out_nodes[op_id]:
        father[find_father(out_node)] = find_father(target_node)
    groups = {}
    for node in range(self.ops_num, self.nodes_num):
      f = find_father(node)
      if(f in groups.keys()):
        groups[f].append(node)
      else:
        groups[f] = [node]
    
    rebinding_groups = filter(lambda l: len(l) > 1, groups.values())
    rebinding_map = {}
    for group in rebinding_groups:
      rebinding_target_id = -1
      for node in group:
        if (node in self.in_tensor_ids) or (node in self.out_tensor_ids):
          rebinding_target_id = node
          break
      assert rebinding_target_id > 0, 'group [{}] can not rebinding to an input or output tensor node'.format([self.get_name_by_id(id) for id in group])
      for node in group:
        if node == rebinding_target_id:
          continue
        rebinding_map[self.id_to_tensor_name[node]] = self.id_to_tensor_name[rebinding_target_id]
    
    return rebinding_map
  
  def remove_layout_transform_nodes(self):
    rest_out_nodes = copy.deepcopy(self.out_nodes)
    rest_in_nodes = copy.deepcopy(self.in_nodes)
    for op_id, op in enumerate(self.desc_d['op_desc']):
      op_name = op['name']
      if(op_name not in self.layout_transform_ops):
        continue
      for in_node in rest_in_nodes[op_id]:
        rest_out_nodes[in_node].remove(op_id)
      for out_node in rest_out_nodes[op_id]:
        rest_in_nodes[out_node].remove(op_id)
      rest_out_nodes[op_id] = []
      rest_in_nodes[op_id] = []
    
    return rest_out_nodes, rest_in_nodes

  @staticmethod
  def get_subgraphs(out_nodes, in_nodes):
    node_num = len(out_nodes)
    father = [i for i in range(node_num)]
    def find_father(node_id):
      if(father[node_id] == node_id):
        return node_id
      f = find_father(father[node_id])
      father[node_id] = f
      return f
    for node in range(node_num):
      for out_node in out_nodes[node]:
        father[find_father(out_node)] = find_father(node)
      for in_node in in_nodes[node]:
        father[find_father(in_node)] = find_father(node)
    
    groups = {}
    for node in range(node_num):
      f = find_father(node)
      if(f in groups.keys()):
        groups[f].append(node)
      else:
        groups[f] = [node]
    return groups.values()
  
  def generate_subgraphs(self, rest_out_nodes, rest_in_nodes):
    nodes_groups = self.get_subgraphs(rest_out_nodes, rest_in_nodes)
    # print(nodes_groups)
    nodes_groups = filter(lambda l: len(l) > 1, nodes_groups)
    subgraphs = []
    for group in nodes_groups:
      in_tensors = []
      out_tensors = []
      ops = []
      for node_id in group:
        if node_id < self.ops_num:
          ops.append(node_id)
        elif len(rest_in_nodes[node_id]) == 0:
          in_tensors.append(node_id)
        elif len(rest_out_nodes[node_id]) == 0:
          out_tensors.append(node_id)
      subgraph = {
        'all_nodes': group,
        'in_tensors': in_tensors,
        'out_tensors': out_tensors,
        'ops': ops
      }
      subgraphs.append(subgraph)
    return subgraphs
  
  def generate_sub_jsons(self, subgraphs):
    all_args_tensor_names = []
    sub_jsons_list = []
    for i, subgraph in enumerate(subgraphs):
      sub_json_dict = {}
      sub_json_dict['composite'] = True
      sub_json_dict['composite_graph'] = self.desc_d['composite_graph']
      sub_json_dict['id'] = self.desc_d['id']
      sub_json_dict['op'] = self.desc_d['op'] + '_subgraph_{}'.format(i)
      # sub_json_dict['op'] = 'zyy' + '_subgraph_{}'.format(i)
      
      args_tensor_names = []
      input = []
      for node_id in subgraph['in_tensors']:
        tensor_name = self.id_to_tensor_name[node_id]
        args_tensor_names.append(tensor_name)
        tensor_json = self.tensor_jsons_map[tensor_name]
        input.append([tensor_json])
        
      output = []
      for node_id in subgraph['out_tensors']:
        tensor_name = self.id_to_tensor_name[node_id]
        args_tensor_names.append(tensor_name)
        tensor_json = self.tensor_jsons_map[tensor_name]
        output.append(tensor_json)
      all_args_tensor_names.append(args_tensor_names)
      
      ops = []
      for node_id in subgraph['ops']:
        ops.append(self.desc_d['op_desc'][node_id])
      
      sub_json_dict['input_desc'] = input
      sub_json_dict['op_desc'] = ops
      sub_json_dict['output_desc'] = output
      sub_json_dict['platform'] = "AKG"
      sub_json_dict['process'] = self.desc_d['process']
      
      sub_jsons_list.append(json.dumps(sub_json_dict, indent=4))
    return sub_jsons_list, all_args_tensor_names
      
  def generate_layout_transform_paths(self, subgraphs):
    # print('in_nodes=', self.show_graph_by_name(self.in_nodes))
    # print('out_nodes=', self.show_graph_by_name(self.out_nodes))
    # print('in_tensor_ids=', self.in_tensor_ids)
    # print('out_tensor_ids=', self.out_tensor_ids)
    all_redirect_paths = []
    for subgraph in subgraphs:
      paths_of_subgraph = {}
      for node_id in subgraph['in_tensors']:
        path = []
        cur_node = node_id 
        
        while cur_node not in self.in_tensor_ids:
          # if cur_node >= self.ops_num:
          #   print(self.id_to_tensor_name[cur_node], self.in_nodes[cur_node])
          assert len(self.in_nodes[cur_node]) == 1, "the inputs of {} is not unique!".format(self.get_name_by_id(cur_node))
          cur_node = self.in_nodes[cur_node][0]
          if cur_node < self.ops_num:
            op = copy.deepcopy(self.desc_d['op_desc'][cur_node])
            op['direction'] = 'backward'
            path.append(json.dumps(op))
        # if len(path) > 0:
        paths_of_subgraph[self.id_to_tensor_name[node_id]] = path
          
      for node_id in subgraph['out_tensors']:
        path = []
        cur_node = node_id
        
        while cur_node not in self.out_tensor_ids:
          assert len(self.out_nodes[cur_node]) == 1, "the outputs of {} is not unique!".format(self.get_name_by_id(cur_node))
          if self.out_nodes[cur_node][0] < self.ops_num:
            op_node_id = self.out_nodes[cur_node][0]
            n_th = -1
            op = copy.deepcopy(self.desc_d['op_desc'][op_node_id])
            for i in range(len(op['input_desc'])):
              tensor_name = op['input_desc'][i][0]['tensor_name']
              if tensor_name == self.id_to_tensor_name[cur_node]:
                n_th = i
                break
            assert n_th >= 0, "fail to find output of {}".format(op['name'])
            op['index'] = n_th
            op['direction'] = 'forward'
            path.append(json.dumps(op))
          cur_node = self.out_nodes[cur_node][0]
        # if len(path) > 0:
        paths_of_subgraph[self.id_to_tensor_name[node_id]] = path
      
      all_redirect_paths.append(paths_of_subgraph)
      
    return all_redirect_paths
          
  def split(self):
    self.construct_graph_by_json()
    tensors_rebinding_map = self.generate_rebinding_map_by_layout_transform_nodes()
    rest_out_nodes, rest_in_nodes = self.remove_layout_transform_nodes()
    subgraphs = self.generate_subgraphs(rest_out_nodes, rest_in_nodes)
    total_jsons, origin_tensor_names = self.generate_sub_jsons(subgraphs)
    all_redirect_paths = self.generate_layout_transform_paths(subgraphs)
    # print('tensors_rebinding_map--------------:')
    # for k in tensors_rebinding_map.keys():
    #   print('[{} -> {}]'.format(k,tensors_rebinding_map[k]))
    
    # print('all_redirect_path---------------:')
    # for i in range(len(all_redirect_paths)):
    #   print('subgraph {} >>>>'.format(i))
    #   for tensor_name in all_redirect_paths[i].keys():
    #     print('--{}--'.format(tensor_name))
    #     for node in all_redirect_paths[i][tensor_name]:
    #       print('      --->    ')
    #       print(node)
    return total_jsons, all_redirect_paths, tensors_rebinding_map, origin_tensor_names

def layout_transform_split(desc_d, layout_transform_ops):
  # print(">>>>>>>>> Kernel_name = {} >>>>>>>>>>".format(desc_d['op']))
  return LayoutTransformSplitter(desc_d, layout_transform_ops).split()