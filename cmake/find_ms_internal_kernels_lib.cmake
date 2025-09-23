# =============================================================================
# Find MindSpore Internal Kernels Library (Dynamic Loading Configuration)
# =============================================================================

# Find Python for potential runtime detection
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# =============================================================================
# Dynamic Loading Configuration
# =============================================================================

# For dynamic loading, we don't need to find MindSpore at compile time
# The library will be discovered and loaded at runtime using dlopen

# Set up MindSpore paths - try multiple sources
set(MS_PATH "")
set(INTERNAL_KERNEL_INC_PATH "")

# Try user-provided MINDSPORE_PATH first
if(DEFINED ENV{MINDSPORE_PATH})
    set(MS_PATH $ENV{MINDSPORE_PATH})
    message(STATUS "Using user-provided MINDSPORE_PATH: ${MS_PATH}")
else()
    # Auto-detect MindSpore installation path via Python
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import mindspore; print(mindspore.__path__[0])"
        OUTPUT_VARIABLE PYTHON_MINDSPORE_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(PYTHON_MINDSPORE_PATH)
        set(MS_PATH "${PYTHON_MINDSPORE_PATH}")
        message(STATUS "Auto-detected MindSpore path via Python: ${MS_PATH}")
    endif()
endif()

# Set up include paths if MindSpore path is available
if(MS_PATH AND NOT MS_PATH STREQUAL "")
    set(INTERNAL_KERNEL_ROOT_PATH "${MS_PATH}/lib/plugin/ascend/ms_kernels_internal/internal_kernel")
    set(INTERNAL_KERNEL_LIB_PATH "${INTERNAL_KERNEL_ROOT_PATH}/lib")
    # Add both MindSpore internal path and project root path for ms_kernels_internal
    # The MindSpore installation path should take priority
    set(INTERNAL_KERNEL_INC_PATH 
        "${INTERNAL_KERNEL_ROOT_PATH}/include"
        "${INTERNAL_KERNEL_ROOT_PATH}" 
        "${CMAKE_CURRENT_SOURCE_DIR}/../../ms_kernels_internal/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../ms_kernels_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../"
    )
    
    # Check if paths exist (non-fatal for dynamic loading)
    foreach(INCLUDE_PATH ${INTERNAL_KERNEL_INC_PATH})
        if(NOT EXISTS ${INCLUDE_PATH})
            message(WARNING "Include path does not exist: ${INCLUDE_PATH}")
        endif()
    endforeach()
    
    message(STATUS "INTERNAL_KERNEL_INC_PATH: ${INTERNAL_KERNEL_INC_PATH}")
else()
    # No compile-time MindSpore dependency - pure dynamic loading
    message(STATUS "Using pure dynamic loading mode - no compile-time MindSpore dependency")
endif()

# =============================================================================
# Runtime Loading Configuration  
# =============================================================================

# Note: Library will be discovered at runtime using multiple strategies:
# 1. Standard system library paths (LD_LIBRARY_PATH)
# 2. Runtime MindSpore path detection via Python
# 3. Environment variables (MINDSPORE_PATH)
# 4. Common installation locations

# Make variables available to current and parent scope
set(INTERNAL_KERNEL_LIB_PATH "${INTERNAL_KERNEL_LIB_PATH}")
set(MINDSPORE_INTERNAL_KERNELS_LIB "")
set(INTERNAL_KERNEL_INC_PATH "${INTERNAL_KERNEL_INC_PATH}")

# Also set for parent scope if it exists
# Check if we have a parent scope before setting PARENT_SCOPE variables
get_property(PARENT_DIRECTORY DIRECTORY PROPERTY PARENT_DIRECTORY)
if(PARENT_DIRECTORY)
    set(INTERNAL_KERNEL_LIB_PATH "${INTERNAL_KERNEL_LIB_PATH}" PARENT_SCOPE)
    set(MINDSPORE_INTERNAL_KERNELS_LIB "" PARENT_SCOPE)
    set(INTERNAL_KERNEL_INC_PATH "${INTERNAL_KERNEL_INC_PATH}" PARENT_SCOPE)
endif()

message(STATUS "Dynamic loading configured - library will be found at runtime")
