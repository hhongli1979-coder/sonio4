/*!
 * \file micro_kernel.h
 * \brief Common data structure for micro-kernel transformation
 */
#ifndef TVM_PASS_MICRO_KERNEL_H_
#define TVM_PASS_MICRO_KERNEL_H_

#include <string>

namespace air {
namespace ir {

constexpr auto NUM_32 = 32;

bool IsStartsWith(const std::string &str, const std::string &prefix);

}  // namespace ir
}  // namespace air

#endif  // TVM_PASS_MICRO_KERNEL_H_