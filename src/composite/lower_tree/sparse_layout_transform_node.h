#ifndef AKG_SRC_COMPOSITE_LOWER_TREE_SPARSE_LAYOUT_TRANSFORM_NODE_H_
#define AKG_SRC_COMPOSITE_LOWER_TREE_SPARSE_LAYOUT_TRANSFORM_NODE_H_
#include "composite/lower_tree/layout_transform_node.h"
namespace akg {
namespace lower {
class SparseLayoutTransformLowerNode : public LayoutTransformLowerNode{
 public:
  explicit SparseLayoutTransformLowerNode(const std::string &target, 
                          const std::string &kernel_name,
                          const std::vector<std::string> &input_tensor_names, 
                          const std::vector<std::string> &output_tensor_names,
                          const Array<Array<Expr>> &input_tensor_shapes, 
                          const Array<Array<Expr>> &output_tensor_shapes,
                          const std::vector<std::string> &input_tensor_types,
                          const std::vector<std::string> &output_tensor_types,
                          const std::unordered_map<std::string, std::string> &tensors_rebinding_map,
                          const std::vector<std::unordered_map<std::string, std::vector<std::string>>> &all_redirect_paths,
                          const std::vector<std::vector<std::string>> &origin_tensor_names,
                          const std::vector<size_t> &compiled_cache)
    : LayoutTransformLowerNode(target, kernel_name, input_tensor_names, output_tensor_names, input_tensor_shapes, output_tensor_shapes,
                                input_tensor_types, output_tensor_types, tensors_rebinding_map, all_redirect_paths, origin_tensor_names), compiled_cache_(compiled_cache){
        entrance_stage_ = StageType::BeforeLowerFunc;
        name_ = __FUNCTION__;
      }
  ~SparseLayoutTransformLowerNode() override = default;
 protected:
  virtual void Lower(StageType to) override;
 private:
  virtual std::unordered_map<std::string, std::string> MapTensorNames(const std::vector<LowerData> &datas) override;
  std::vector<size_t> compiled_cache_;
};
} // namespace lower
} // namespace akg
#endif