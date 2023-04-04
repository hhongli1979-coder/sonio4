#!/bin/bash

log() {
  cur_date=`date +"%Y-%m-%d %H:%M:%S"`
  echo "[runtime] [$cur_date] "$1
}

create_dir() {
  if [ ! -d $1 ]; then
    log "[INFO] create directory $1"
    mkdir -p $1
    if [ $? -eq 0 ]; then
      log "[INFO] create directory $1 success"
    fi
  fi
}

DEVICE_ARCH="ascend910"
if [ $# -ne 1 ]; then
  log "[WARNING] usage: bash $0 device_arch (e.g. bash $0 ascend910)"
else
  DEVICE_ARCH=$1
fi

CUSTOM_DIR="./custom_out"
log "[INFO] start preparing custom op files, these files will be saved to directory: $CUSTOM_DIR"
create_dir "$CUSTOM_DIR"
python -c "from akg import gen_custom_op_files;gen_custom_op_files(\"$DEVICE_ARCH\", \"$CUSTOM_DIR\")"
cd $CUSTOM_DIR

vendor_name=customize
ascend_opp_path="${ASCEND_OPP_PATH}"
vendors_dir="${ascend_opp_path}/vendors"
config_file="${vendors_dir}/config.ini"
customize_impl_path="${vendors_dir}/${vendor_name}/op_impl/ai_core/tbe/customize_impl"
ascend_flag=`echo $DEVICE_ARCH | tr '[A-Z]' '[a-z]'`
config_path="${vendors_dir}/${vendor_name}/op_impl/ai_core/tbe/config/${ascend_flag}"

if [ -z $ascend_opp_path ]; then
  log "[ERROR] ascend opp path is empty, please set a valid path in env ASCEND_OPP_PATH"
  exit 1
fi
if [ ! -d $ascend_opp_path ]; then
  log "[ERROR] ascend opp path $ascend_opp_path not exists, please set a valid path in env ASCEND_OPP_PATH"
  exit 1
fi

# Create custom op path
create_dir "${vendors_dir}"
create_dir "${customize_impl_path}"
create_dir "${config_path}"

# Create vendors config file
if [ ! -f ${config_file} ]; then
  touch ${config_file}
fi
echo "load_priority=$vendor_name" > ${config_file}

log "[INFO] copy custom op files to directory ${vendors_dir}"
cp -f ./*.py ${customize_impl_path}
cp -f ./aic-*.json ${config_path}
log "[INFO] copy custom op files success"
