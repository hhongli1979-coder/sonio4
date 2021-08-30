# Copyright 2019-2021 Huawei Technologies Co., Ltd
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

"""
Data dump load operation
"""
import struct
import numpy as np


def dump_tensor(tensor, file_path):
    rank = len(tensor.shape)
    t = (rank,) + tensor.shape
    desc = struct.pack('I%dI' % rank, *t)
    with open(file_path, 'wb') as f:
        f.write(desc)
        f.write(tensor.tobytes())


def load_tensor(file_path, dtype=None):
    with open(file_path, 'rb') as f:
        content = f.read()
    rank = struct.unpack_from('I', content, 0)[0]
    shape = struct.unpack_from('%dI' % rank, content, 4)
    data = np.frombuffer(
        content[4 + rank * 4:], dtype=dtype).reshape(shape)
    return rank, shape, data
