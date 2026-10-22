cmake_minimum_required(VERSION 3.19)
project(ConvolutionBenchmark LANGUAGES CXX)

if("$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    message(FATAL_ERROR "Source the Fconv/CANN environment before building")
endif()
set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
set(OPP_ROOT "$ENV{ASCEND_OPP_PATH}")
if(NOT OPP_ROOT)
    set(OPP_ROOT "${CANN_ROOT}/opp")
endif()
string(REPLACE ":" ";" VENDOR_PATHS "$ENV{ASCEND_CUSTOM_OPP_PATH}")
# CANN may already expose a different custom operator vendor in this shell.
# Also search Fconv's installed vendor rather than dropping this fallback.
list(APPEND VENDOR_PATHS "${OPP_ROOT}/vendors/custom_nn" "${CANN_ROOT}/opp/vendors/custom_nn")
list(REMOVE_DUPLICATES VENDOR_PATHS)
foreach(vendor IN LISTS VENDOR_PATHS)
    list(APPEND VENDOR_INCLUDES "${vendor}/op_api/include")
endforeach()
find_path(FCONV_INCLUDE_DIR aclnn_fconv.h HINTS ${VENDOR_INCLUDES})
if(NOT FCONV_INCLUDE_DIR)
    message(FATAL_ERROR "Fconv API header aclnn_fconv.h was not found. Source your Fconv checkout's conv/fconv/pytorch/setup.sh, then retry. If Fconv is not installed, run that script with bash first. Searched: ${VENDOR_INCLUDES}")
endif()
# Use the library belonging to the header we found, not another vendor's
# libcust_opapi.so from ASCEND_CUSTOM_OPP_PATH or the system search path.
get_filename_component(FCONV_API_ROOT "${FCONV_INCLUDE_DIR}" DIRECTORY)
find_library(FCONV_LIBRARY cust_opapi HINTS "${FCONV_API_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(ACL_LIBRARY NAMES ascendcl acl_rt HINTS "${CANN_ROOT}/lib64" REQUIRED)
find_library(OPAPI_NN_LIBRARY opapi_nn HINTS "${OPP_ROOT}/lib64" "${CANN_ROOT}/lib64" REQUIRED)
find_library(OPAPI_MATH_LIBRARY opapi_math HINTS "${OPP_ROOT}/lib64" "${CANN_ROOT}/lib64" REQUIRED)
find_library(NNOPBASE_LIBRARY nnopbase HINTS "${CANN_ROOT}/lib64" REQUIRED)

add_executable(convolution_benchmark test_convolution.cpp)
target_compile_features(convolution_benchmark PRIVATE cxx_std_17)
target_include_directories(convolution_benchmark PRIVATE "${CANN_ROOT}/include"
    "${CANN_ROOT}/include/aclnnop" "${FCONV_INCLUDE_DIR}")
target_link_libraries(convolution_benchmark PRIVATE ${FCONV_LIBRARY} ${OPAPI_NN_LIBRARY}
    ${OPAPI_MATH_LIBRARY} ${ACL_LIBRARY} ${NNOPBASE_LIBRARY} ${CMAKE_DL_LIBS})
