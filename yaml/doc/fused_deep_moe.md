# fused_deep_moe算子

## 描述

fused_deep_moe算子是Dispatch+FFN(GmmDeqSwigluQuantGmmDeq)+Combine子融合。

## 输入参数

| Name                               | DType           | Shape                                                                    | Description                    |
|------------------------------------|-----------------|----------------------------------------------------------|------------------------------------------------|
| x (required)                       | Tensor[float16/bfloat16] | ND:(bs, token_length)                           | dispatch输入                                   |
| expertIds (required)               | Tensor[int32]            | ND:(bs, topk)                                   | dispatch发送表                                 |
| gmm1PermutedWeight (required)      | Tensor[int8]             | NZ: (group_num, token_length, gmm1_hidden_size) | GMM1的权重矩阵 【重排、NZ格式】                  |
| gmm1PermutedWeightScale (required) | Tensor[float32]          | ND: (group_num, gmm1_hidden_size)               | GMM1的权重矩阵量化时使用的缩放系数【重排】        |
| gmm2Weight (required)              | Tensor[int8]             | NZ: (group_num, token_length, gmm2_hidden_size) | GMM2的权重矩阵 【转置、NZ格式】                  |
| gmm2WeightScale (required)         | Tensor[float32]          | ND: (group_num, token_length)                   | GMM1的权重矩阵量化时使用的缩放系数               |
| expertSmoothScales (optional)      | Tensor[float]            | NZ: (maxRecvTokenNum, token_length)             | -                                              |
| expertScales (optional)            | Tensor[float]            | ND: (bs, topk)                                  | 每个Token的topK个专家权重                       |
| groupEp (required)                 | char                     | -                                               | 通信域名称                                      |
| epRankSize (required)              | int64                    | -                                               | 通信域大小                                      |
| epRankId (required)                | int64                    | -                                               | 本卡在通信域的rankId                            |
| moeExpertNum (required)            | int64                    | -                                               | 路由专家数量                                    |
| shareExpertNum (required)          | int64                    | -                                               | 共享专家数量 【当前固定传1】                      |
| shareExpertRankNum (required)      | int64                    | -                                               | 共享专家卡数                                    |
| quantMode (optional)               | int64                    | -                                               | 量化模式【0：非量化，2：动态量化】                |
| globalBs (optional)                | int64                    | -                                               | EP域全局的batch size大小                        |
## 输出参数

| Name   | DType           | Shape                                | Description |
|--------|-----------------|--------------------------------------|-------------|
| output | Tensor[float16/bfloat16] | (bs, token_length)     | 处理后的token    |

## 使用示例

```python
import mindspore as ms
import ms_custom_ops

# 创建输入张量
bs = 16
token_length = 7168
topk = 8
group_num
gmm1_hidden_size = 7168
gmm2_hidden_size = 2048
ep_rank_size = 16
moe_expert_num = 64
share_expert_num = 1
share_expert_rank_num = 0
quantMode = 0
globalBs = bs * ep_rank_size
moe_rank_num = ep_rank_size - share_expert_rank_num
moe_expert_num_per_rank = moe_expert_num // moe_rank_num
tile_n = 128

init()
rank_id = get_rank()
ep_rank_list = [[i for i in range(ep_rank_size)]]
group_ep = None
for ep_rank in ep_rank_list:
    if rank_id in ep_rank:
        group_ep = "group_name_" + "_".join([str(i) for i in ep_rank])
        create_group(group_ep, ep_rank)
def generate_uniform_random_tensor(lower: float, upper: float, size, dtype: ms.dtype) -> ms.Tensor:
    return ms.mint.rand(size, dtype=dtype) * (upper - lower) + lower


def permute_weight(w: ms.Tensor, tile_n):
    *dims, n = w.shape
    order = list(range(len(dims))) + [-2, -3, -1]
    return w.reshape(*dims, 2, n // tile_n, tile_n // 2).permute(order).reshape(*dims, n).contiguous()


x = ms.mint.rand((bs, token_length), dtype=ms.float16)
expert_ids = (ms.mint.arange(0, bs * topk) + rank_id) % moe_expert_num
expert_scales = ms.ops.ones((RANK_BS, topK), dtype=ms.float32)
expert_smooth_scales = None

if rank_id < share_rank_num:
    group_num = 1
else:
    group_num = moe_expert_num_per_rank

if rank_id < share_rank_num:
    gmm_origin_weight1 = ms.ones(size=(group_num, token_length, gmm1_hidden_size), dtype=ms.int8)
    gmm_origin_scale1 = ms.ones(size=(group_num, gmm1_hidden_size,), dtype=ms.float32) * 0.004
else:
    gmm_origin_weight1 = ms.mint.randint(-16, 16, size=(group_num, token_length, gmm1_hidden_size), dtype=ms.int8)
    gmm_origin_scale1 = generate_uniform_random_tensor(0.004, 0.005, size=(group_num, gmm1_hidden_size,), dtype=ms.float32)
gmm_permute_weight1 = ms.ops.auto_generate.format_cast(permute_weight(gmm_origin_weight1, tile_n), 29)
gmm_permute_scale1 = permute_weight(gmm1_origin_scale1, tile_n)

if rank_id < SHARE_RANK_NUM:
    gmm_origin_weight2 = ms.ones(size=(group_num, gmm2_hidden_size, token_length), dtype=ms.int8)
    gmm_scale2 = ms.ones(size=(group_num, token_length,), dtype=ms.float32) * 0.004
else:
    gmm_origin_weight2 = ms.mint.randint(-16, 16, size=(group_num, gmm2_hidden_size, token_length), dtype=ms.int8)
    gmm_scale2 = generate_uniform_random_tensor(0.004, 0.005, size=(group_num, token_length,), dtype=ms.float32)
gmm_weight2 = ms.ops.auto_generate.format_cast(gmm_origin_weight2.transpose(0, 2, 1), 29)

# 调用算子
outputs = ms_custom_ops.fused_deep_moe(x, expert_ids, gmm_permute_weight1, gmm_permute_scale1, 
    gmm_weight2, gmm_scale2, expert_smooth_scales, expert_scales, group_ep, ep_rank_size, 
    rank_id, moe_expert_num, share_expert_num, share_expert_rank_num, quant_mode, globalBs)

```
