# Adapter layer CMakeLists.txt - bridges to internal kernels
cmake_minimum_required(VERSION 3.16)

# This adapter layer is built as a separate shared library
# that compile-time links to internal kernels

if(DEFINED INTERNAL_KERNEL_LIB_PATH AND INTERNAL_KERNEL_LIB_PATH)
    message(STATUS "Building adapter layer with internal kernel path: ${INTERNAL_KERNEL_LIB_PATH}")
    message("-------------")
    message("MS_INC: ${MS_INC}")
    message("INTERNAL_KERNEL_INC_PATH: ${INTERNAL_KERNEL_INC_PATH}")
    message("-------------")
    
    # Set up include directories
    set(ADAPTER_INCLUDE_DIRS 
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${MS_INC}
        ${MS_INC}/..
        ${INTERNAL_KERNEL_INC_PATH}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
    )
    
    # Set up library directories
    set(ADAPTER_LIB_DIRS ${INTERNAL_KERNEL_LIB_PATH})
    
    # Adapter source files
    file(GLOB ADAPTER_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/*.cc"
    )
    
    # Create the adapter shared library
    add_library(ms_custom_ops_adapter SHARED ${ADAPTER_SOURCES})
    
    # Set include directories
    target_include_directories(ms_custom_ops_adapter PRIVATE ${ADAPTER_INCLUDE_DIRS})
    
    # Link to internal kernels library (compile-time linking)
    target_link_directories(ms_custom_ops_adapter PRIVATE ${ADAPTER_LIB_DIRS})
    target_link_libraries(ms_custom_ops_adapter PRIVATE ms_kernels_internal)
    
    # Set RPATH to ensure runtime library discovery
    set_target_properties(ms_custom_ops_adapter PROPERTIES
        INSTALL_RPATH "${INTERNAL_KERNEL_LIB_PATH}"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    
    message(STATUS "Adapter layer configured successfully")
    message(STATUS "ADAPTER_SOURCES: ${ADAPTER_SOURCES}")
    message(STATUS "ADAPTER_INCLUDE_DIRS: ${ADAPTER_INCLUDE_DIRS}")
    message(STATUS "ADAPTER_LIB_DIRS: ${ADAPTER_LIB_DIRS}")
    
else()
    # The adapter layer requires compile-time linking to ms_kernels_internal library
    # This is intentional - the adapter serves as an intermediate layer that:
    # 1. Compile-time links to libms_kernels_internal.so 
    # 2. Provides C interface for dynamic loading by main library
    # 3. Eliminates complex symbol resolution at runtime
    # If INTERNAL_KERNEL_LIB_PATH is not available, the adapter cannot be built
    # and the system will fall back to pure dynamic loading mode
    message(FATAL_ERROR "INTERNAL_KERNEL_LIB_PATH not defined - adapter layer will not be built")
endif()