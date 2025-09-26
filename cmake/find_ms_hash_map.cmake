# FindMindSporeHashMap.cmake
# 检测 MindSpore 的 HashMap 类型并保持一致

message(STATUS "=== 开始检测 MindSpore HashMap 类型 ===")

# 方法1: 查找 MindSpore 安装目录和库文件
execute_process(
    COMMAND python3 -c "import mindspore; print(mindspore.__file__)"
    OUTPUT_VARIABLE MINDSPORE_MODULE_PATH
    ERROR_VARIABLE MINDSPORE_MODULE_ERROR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "Python 模块路径: ${MINDSPORE_MODULE_PATH}")
message(STATUS "Python 错误信息: ${MINDSPORE_MODULE_ERROR}")

if(MINDSPORE_MODULE_PATH)
    # 从模块路径推导库路径
    string(REPLACE "/__init__.py" "" MINDSPORE_ROOT "${MINDSPORE_MODULE_PATH}")
    string(REPLACE "/mindspore/__init__.py" "" MINDSPORE_ROOT "${MINDSPORE_ROOT}")

    message(STATUS "MindSpore 根目录: ${MINDSPORE_ROOT}")

    # 查找 MindSpore 的库文件 - 修正路径
    file(GLOB MINDSPORE_LIBS "${MINDSPORE_ROOT}/lib/libmindspore_*.so")

    message(STATUS "找到的库文件数量: ${MINDSPORE_LIBS}")

    if(MINDSPORE_LIBS)
        # 选择主要的库文件进行检查（通常 libmindspore_core.so 包含核心功能）
        list(FIND MINDSPORE_LIBS "${MINDSPORE_ROOT}/lib/libmindspore_core.so" CORE_LIB_INDEX)
        message(STATUS "libmindspore_core.so 索引: ${CORE_LIB_INDEX}")

        if(CORE_LIB_INDEX GREATER_EQUAL 0)
            list(GET MINDSPORE_LIBS ${CORE_LIB_INDEX} MINDSPORE_LIB)
        else()
            list(GET MINDSPORE_LIBS 0 MINDSPORE_LIB)
        endif()

        message(STATUS "选择的库文件: ${MINDSPORE_LIB}")

        # 检查 MindSpore 库中是否包含 robin_hood 符号
        message(STATUS "开始检查 robin_hood 符号...")

        # 方法1: 使用 bash 执行命令
        execute_process(
            COMMAND bash -c "strings '${MINDSPORE_LIB}' | grep -i robin_hood | head -1"
            OUTPUT_VARIABLE ROBIN_HOOD_CHECK
            ERROR_VARIABLE ROBIN_HOOD_CHECK_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )

        message(STATUS "robin_hood 检查结果: '${ROBIN_HOOD_CHECK}'")
        message(STATUS "robin_hood 检查错误: '${ROBIN_HOOD_CHECK_ERROR}'")

        # 如果 bash 方法失败，尝试直接读取文件
        if(NOT ROBIN_HOOD_CHECK)
            message(STATUS "bash 方法失败，尝试直接读取文件...")
            file(READ ${MINDSPORE_LIB} LIB_CONTENT)
            string(FIND "${LIB_CONTENT}" "robin_hood" ROBIN_HOOD_POS)
            if(ROBIN_HOOD_POS GREATER_EQUAL 0)
                set(ROBIN_HOOD_CHECK "found_in_file")
                message(STATUS "在文件内容中找到 robin_hood")
            endif()
        endif()

        if(ROBIN_HOOD_CHECK)
            message(STATUS "MindSpore uses robin_hood::unordered_map")

            # 检查 robin_hood.h 是否存在
            if(EXISTS "${MINDSPORE_ROOT}/include/third_party/robin_hood_hashing/include/robin_hood.h")
                message(STATUS "Found robin_hood.h: ${MINDSPORE_ROOT}/include/third_party/robin_hood_hashing/include/robin_hood.h")
                add_compile_definitions(ENABLE_FAST_HASH_TABLE=1)
                add_compile_definitions(HASHMAP_TYPE="robin_hood")
                # 添加 robin_hood 头文件路径
                include_directories("${MINDSPORE_ROOT}/include/third_party/robin_hood_hashing")
                message(STATUS "Using fast hash table (robin_hood) for ms_custom_ops to match MindSpore")
            else()
                message(WARNING "robin_hood.h not found, falling back to std::unordered_map")
                add_compile_definitions(HASHMAP_TYPE="std")
                message(STATUS "Using standard hash table (std::unordered_map) for ms_custom_ops (robin_hood.h not found)")
            endif()
        else()
            message(STATUS "MindSpore uses std::unordered_map")
            add_compile_definitions(HASHMAP_TYPE="std")
            message(STATUS "Using standard hash table (std::unordered_map) for ms_custom_ops to match MindSpore")
        endif()
    else()
        message(WARNING "MindSpore library not found in ${MINDSPORE_ROOT}/mindspore/lib/")
        set(MINDSPORE_LIB "")
    endif()
else()
    message(WARNING "Could not find MindSpore Python module")
    set(MINDSPORE_LIB "")

    # 方法2: 通过环境变量检测
    if(DEFINED ENV{MINDSPORE_HASHMAP_TYPE})
        if($ENV{MINDSPORE_HASHMAP_TYPE} STREQUAL "robin_hood")
            message(STATUS "Using robin_hood from environment variable")
            add_compile_definitions(ENABLE_FAST_HASH_TABLE=1)
            add_compile_definitions(HASHMAP_TYPE="robin_hood")
        else()
            message(STATUS "Using std::unordered_map from environment variable")
            add_compile_definitions(HASHMAP_TYPE="std")
        endif()
    else()
        # 如果找不到 MindSpore 库，使用默认设置
        message(WARNING "MindSpore library not found and no environment variable set, using default HashMap implementation")
        add_compile_definitions(HASHMAP_TYPE="std")
    endif()
endif()

message(STATUS "=== MindSpore HashMap 类型检测完成 ===")

# 添加编译时日志定义（用于条件编译）
add_compile_definitions(LOG_HASHMAP_TYPE)
