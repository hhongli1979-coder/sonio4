/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <sys/syscall.h>
#include <unistd.h>
#include <string.h>
#include "profile_mgr.h"
#include <dmlc/logging.h>
#include <tvm/runtime/registry.h>


namespace air {
namespace runtime {

bool ProfileMgr::StartupProfiling(const uint32_t device_id) {
  LOG(INFO) << "Start to profile";

  char *profile_dir = std::getenv("PROFILING_DIR");
  if (profile_dir == nullptr) {
    LOG(ERROR) << "Environment PROFILING_DIR not set";
    return false;
  }

  aclError ret = aclprofInit(profile_dir, strlen(profile_dir));
  if (ret != ACL_ERROR_NONE) {
    LOG(ERROR) << "aclprofInit failed, ret = " << ret;
    return false;
  }

  uint32_t device_list[1] = {device_id};
  uint32_t device_num = 1;
  uint32_t mask = ACL_PROF_ACL_API | ACL_PROF_TASK_TIME | ACL_PROF_AICORE_METRICS | ACL_PROF_RUNTIME_API;
  acl_config_ = aclprofCreateConfig(device_list, device_num, ACL_AICORE_PIPE_UTILIZATION, nullptr, mask);
  if (acl_config_ == nullptr) {
    LOG(ERROR) << "Failed to call aclprofCreateConfig function.";
    return false;
  }

  ret = aclprofStart(acl_config_);
  if (ret != ACL_ERROR_NONE) {
    LOG(ERROR) << "aclprofStart start failed, ret = " << ret;
    return false;
  }
  return true;
}

bool ProfileMgr::StopProfiling() {
  LOG(INFO) << "End to profile";
  aclError ret = aclprofStop(acl_config_);
  if (ret != ACL_ERROR_NONE) {
    LOG(ERROR) << "aclprofDestroyConfig failed, ret = " << ret;
    return false;
  }
  ret = aclprofDestroyConfig(acl_config_);
  if (ret != ACL_ERROR_NONE) {
    LOG(ERROR) << "aclprofDestroyConfig failed, ret = " << ret;
    return false;
  }
  ret = aclprofFinalize();
  if (ret != ACL_ERROR_NONE) {
    LOG(ERROR) << "aclProfFinalize failed, ret = " << ret;
    return false;
  }
  return true;
}

ProfileMgr &ProfileMgr::GetInstance() {
  static ProfileMgr mgr;
  return mgr;
}

TVM_REGISTER_GLOBAL("ascend_start_profiling").set_body([](TVMArgs args, TVMRetValue *ret) {
  auto device_id = static_cast<uint32_t>(args[0].operator int());
  ProfileMgr::GetInstance().StartupProfiling(device_id);
});

TVM_REGISTER_GLOBAL("ascend_stop_profiling").set_body([](TVMArgs args, TVMRetValue *ret) {
  ProfileMgr::GetInstance().StopProfiling();
});

}  // namespace runtime
}  // namespace air
