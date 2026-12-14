# RDMA between host and GPU memory through EasyRMA's API (see main.cpp). HIP by default; -DEASYRMA_EXAMPLE_CUDA=ON for CUDA.
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=$ROCM_PATH && cmake --build build
cmake_minimum_required(VERSION 3.21)
option(EASYRMA_EXAMPLE_CUDA "Use CUDA instead of HIP" OFF)
if(EASYRMA_EXAMPLE_CUDA)
  set(GPU_LANGUAGE CUDA)
else()
  set(GPU_LANGUAGE HIP)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx90a) # Frontier's MI250X
  endif()
endif()
project(EasyRMAGpuTransfer LANGUAGES CXX ${GPU_LANGUAGE})
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBFABRIC REQUIRED IMPORTED_TARGET libfabric)

get_filename_component(EASYRMA_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
add_executable(ofi_gpu_transfer main.cpp Gpu.cpp "${EASYRMA_DIR}/OFIContext.cpp")
set_source_files_properties(Gpu.cpp PROPERTIES LANGUAGE ${GPU_LANGUAGE})
target_include_directories(ofi_gpu_transfer PRIVATE "${EASYRMA_DIR}")
target_compile_definitions(ofi_gpu_transfer PRIVATE __WITH_MPI __WITH_OFI OMPI_SKIP_MPICXX)
target_link_libraries(ofi_gpu_transfer PRIVATE MPI::MPI_CXX PkgConfig::LIBFABRIC)

# The library's GPU memory support
if(EASYRMA_EXAMPLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(ofi_gpu_transfer PRIVATE EASYRMA_WITH_GPU EASYRMA_GPU_CUDA)
  target_link_libraries(ofi_gpu_transfer PRIVATE CUDA::cudart)
else()
  find_package(hip REQUIRED)
  target_compile_definitions(ofi_gpu_transfer PRIVATE EASYRMA_WITH_GPU)
  target_link_libraries(ofi_gpu_transfer PRIVATE hip::host)
endif()
