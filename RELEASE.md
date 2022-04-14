# MindAKG 1.7.0

## MindAKG 1.7.0 Release Notes

### Major Features and Improvements

* Support a new loop intrinsic for MindSpore HybridDSL. [!560](https://gitee.com/mindspore/akg/pulls/560) (ALL backends)
* Update the shared/local promotion strategy on GPU backend. [!556](https://gitee.com/mindspore/akg/pulls/556) (GPU)
* Use the new interface provided by isl to reconstruct the reschedule pass after the pluto scheduling algorithm on the Ascend backend.[!512](https://gitee.com/mindspore/akg/pulls/512) (Ascend)

### Bug fixes

* Fix the bug of Gemm/convolution operator due to repeated tiling. [!582](https://gitee.com/mindspore/akg/pulls/582) (GPU)
* Fixed the bug in the reduce operator when the Y direction is reduced and X is small. [!559](https://gitee.com/mindspore/akg/pulls/559) (CPU)

### Contributors

Thanks goes to these wonderful people:

yangsijia, polyhedral, zhangrenwei, yiyanzhi, hujiahui8, zhengzuohe, zhangzhaochuang, xuhui, liuchao, xiaruijie, DeshiChen, nelson.lossing, zhenzhang,

chenlei_autodiff, lingyunli63, wYann, hanhuifeng, gaoxiong, zichun_ye, chengbin, wangrao124, huangmengxi, harenome, lear, huoxinyou, yanglinfeng, Etienne, Trump