#include <torch/extension.h>

torch::Tensor relu_torchcpp_torch(torch::Tensor x) {
    // 确保输入是连续的
    if (!x.is_contiguous()) {
        x = x.contiguous();
    }
    
    // 检查数据类型，目前支持 float32 和 float16
    if (x.scalar_type() != torch::kFloat32 && x.scalar_type() != torch::kFloat16) {
        // 如果不支持的数据类型，转换为 float32
        x = x.to(torch::kFloat32);
    }
    
    // 创建输出张量，与输入具有相同的形状和数据类型
    torch::Tensor output = torch::zeros_like(x);
    
    // 根据数据类型执行 ReLU 操作
    if (x.scalar_type() == torch::kFloat32) {
        auto x_data = x.data_ptr<float>();
        auto output_data = output.data_ptr<float>();
        auto numel = x.numel();
        
        // 执行 ReLU 操作: max(0, x)
        for (int64_t i = 0; i < numel; ++i) {
            output_data[i] = std::max(0.0f, x_data[i]);
        }
    } else if (x.scalar_type() == torch::kFloat16) {
        auto x_data = x.data_ptr<c10::Half>();
        auto output_data = output.data_ptr<c10::Half>();
        auto numel = x.numel();
        
        // 执行 ReLU 操作: max(0, x)
        for (int64_t i = 0; i < numel; ++i) {
            float x_val = static_cast<float>(x_data[i]);
            float result = std::max(0.0f, x_val);
            output_data[i] = static_cast<c10::Half>(result);
        }
    }
    
    // 确保输出张量具有正确的形状
    if (!output.sizes().equals(x.sizes())) {
        output = output.view(x.sizes());
    }
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("relu_torchcpp_torch", &relu_torchcpp_torch, "ReLU operator implemented in C++");
}
