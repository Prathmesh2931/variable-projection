cmake_minimum_required(VERSION 3.18)  # 3.18+ for first-class CUDA support

project(VARPRO LANGUAGES C CXX VERSION 0.1.0)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set the default build type to debug
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
    # set(CMAKE_BUILD_TYPE Debug)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release")
    message(STATUS "Setting build type to '${CMAKE_BUILD_TYPE}' as none was specified.")
else()
    message(STATUS "Build type set to '${CMAKE_BUILD_TYPE}'.")
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    # Add the -O3 optimization flag
    add_compile_options(-O3)
endif()

# Directory for built libraries
set(LIBRARY_OUTPUT_PATH ${CMAKE_BINARY_DIR}/lib CACHE PATH "Output directory for libraries")
# Directory for built executables
set(EXECUTABLE_OUTPUT_PATH ${CMAKE_BINARY_DIR}/bin CACHE PATH "Output directory for executables")

# BUILD CONFIGURATIONS
# Enable faster instruction sets (SIMD/AVX)
set(ENABLE_VECTORIZATION ON CACHE BOOL "Enable vectorized instruction sets (SIMD/AVX)? [enabled by default]")
# Enable OMP parallelization
set(ENABLE_OPENMP OFF CACHE BOOL "Enable OMP parallelization? [enabled by default]")
# Enable code profiling using gperftools
set(ENABLE_PROFILING OFF CACHE BOOL "Enable code profiling using gperftools")
# Run the experiments from the paper
set(PERFORM_EXPERIMENTS ON CACHE BOOL "Run the experiments from the paper.")
# Build C++ examples
set(BUILD_EXAMPLES ON CACHE BOOL "Build C++ examples.")
# Build Python bindings
set(BUILD_PYTHON_BINDINGS OFF CACHE BOOL "Build Python bindings.")
# Enable GPU (CUDA) acceleration
set(ENABLE_GPU OFF CACHE BOOL "Enable GPU (CUDA) acceleration for the VarPro solver.")
# Build tests
set(BUILD_TESTS ON CACHE BOOL "Build GPU solver unit tests.")
# Build benchmarks
set(BUILD_BENCHMARKS ON CACHE BOOL "Build GPU solver benchmarks.")

# Add the .cmake files that ship with Eigen3 to the CMake module path (useful for finding other stuff)
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake" CACHE STRING "The CMake module path used for this project")

# Find (system) Eigen library
find_package(Eigen3 3.3.7 REQUIRED)
if(EIGEN3_FOUND)
message(STATUS "Found Eigen3 library: ${EIGEN3_INCLUDE_DIR}\n")
endif()

if(${ENABLE_VECTORIZATION})
message(STATUS "Enabling SIMD/AVX instruction sets")
add_definitions(-march=native)
endif()

if(${ENABLE_OPENMP})
message(STATUS "Enabling OMP parallelization")
find_package(OpenMP)
if(OPENMP_FOUND)
message(STATUS "Found OpenMP library: ${OPENMP_INCLUDES}")
endif()
endif()

if(${ENABLE_PROFILING})
message(STATUS "Enabling code profiling using Google Performance Tools")
set(CMAKE_EXE_LINKER_FLAGS ${CMAKE_EXE_LINKER_FLAGS} -lprofiler)
endif()

if(${BUILD_PYTHON_BINDINGS})
message(STATUS "Building Python bindings")
endif()

# DEPENDENCIES

# FIND ADDITIONAL LIBRARIES
# These next operations make use of the .cmake files shipped with Eigen3
find_package(SPQR REQUIRED)
find_package(BLAS REQUIRED)

# print out the current_source_dir
message(STATUS "Current source directory: ${CMAKE_CURRENT_SOURCE_DIR}")

# set the libs directory
set(LIBS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs)


# Find Optimization library
set(OPTIMIZATION_DIR ${LIBS_DIR}/Optimization/ CACHE PATH "Path to top-level directory of Optimization library (the one containing CMakeLists.txt)")
# Run the Optimization package's CMake file
add_subdirectory(${OPTIMIZATION_DIR})
get_property(OPTIMIZATION_INCLUDE_DIR TARGET Optimization PROPERTY INTERFACE_INCLUDE_DIRECTORIES)

# Find Preconditioners library
set(PRECONDITIONERS_DIR ${LIBS_DIR}/Preconditioners/ CACHE PATH "Path to top-level directory of Preconditioners library (the one containing CMakeLists.txt)")
# Run the Preconditioners package's CMake file
add_subdirectory(${PRECONDITIONERS_DIR})

# BUILD VARPRO LIBRARY

set(VARPRO_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(VARPRO_HDR_DIR ${VARPRO_INCLUDE_DIR}/VarPro)
set(VARPRO_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(VARPRO_EXAMPLES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/examples/cpp)

# The VARPRO headers and and Eigen 3, SPQR, and Cholmod are all referenced by the
# header files of the VARPRO library, hence must be PUBLICLY included (i.e.
# clients using the VARPRO headers must also include these headers)
set(VARPRO_INCLUDES ${VARPRO_INCLUDE_DIR} ${EIGEN3_INCLUDE_DIR} ${SPQR_INCLUDES} CACHE INTERNAL "")

# The VARPRO header and source files
set(VARPRO_HDRS
${VARPRO_HDR_DIR}/Solver.h
${VARPRO_HDR_DIR}/Types.h
${VARPRO_HDR_DIR}/Utils.h
${VARPRO_HDR_DIR}/Problem.h
${VARPRO_HDR_DIR}/Preconditioners.h
${VARPRO_HDR_DIR}/Symbol.h
${VARPRO_HDR_DIR}/Measurements.h
${VARPRO_HDR_DIR}/PyfgTextParser.h
${VARPRO_HDR_DIR}/MatrixManifold.h
${VARPRO_HDR_DIR}/StiefelProduct.h
${VARPRO_HDR_DIR}/ScaledStiefelProduct.h
${VARPRO_HDR_DIR}/ObliqueManifold.h
)

set(VARPRO_SRCS
${VARPRO_SOURCE_DIR}/Solver.cpp
${VARPRO_SOURCE_DIR}/Problem.cpp
${VARPRO_SOURCE_DIR}/Utils.cpp
${VARPRO_SOURCE_DIR}/Preconditioners.cpp
${VARPRO_SOURCE_DIR}/Symbol.cpp
${VARPRO_SOURCE_DIR}/PyfgTextParser.cpp
${VARPRO_SOURCE_DIR}/ScaledStiefelProduct.cpp
${VARPRO_SOURCE_DIR}/StiefelProduct.cpp
${VARPRO_SOURCE_DIR}/ObliqueManifold.cpp
)

# >>> AcceleratedVarPro sources (vendored SPARSER-VarPro SE(3) prototype)
set(ACCEL_VARPRO_PROTO_NAMES
  sparser_varpro_se3_coefficients
  sparser_varpro_se3_graph
  sparser_varpro_se3_translation
  sparser_varpro_se3_reduced
  sparser_varpro_se3_g2o_dataset
  sparser_varpro_se3_manifold
  sparser_varpro_ptcg
  sparser_varpro_se3_rtr
  sparser_varpro_se3_preconditioner
  sparser_varpro_se3_certificate
)
set(ACCEL_VARPRO_HDRS "")
set(ACCEL_VARPRO_SRCS "")
foreach(_accel_name IN LISTS ACCEL_VARPRO_PROTO_NAMES)
  list(APPEND ACCEL_VARPRO_HDRS ${VARPRO_INCLUDE_DIR}/cora_symforce/${_accel_name}.hpp)
  list(APPEND ACCEL_VARPRO_SRCS ${VARPRO_SOURCE_DIR}/accelerated_varpro/${_accel_name}.cpp)
endforeach()
list(APPEND VARPRO_HDRS ${ACCEL_VARPRO_HDRS})
list(APPEND VARPRO_SRCS ${ACCEL_VARPRO_SRCS})

# The prototype calls CHOLMOD directly (AMD probe -> METIS supernodal switch).
find_path(ACCEL_VARPRO_CHOLMOD_INCLUDE_DIR cholmod.h PATH_SUFFIXES suitesparse REQUIRED)
find_library(ACCEL_VARPRO_CHOLMOD_LIBRARY cholmod REQUIRED)
find_library(ACCEL_VARPRO_METIS_LIBRARY metis)
message(STATUS "AcceleratedVarPro: CHOLMOD ${ACCEL_VARPRO_CHOLMOD_LIBRARY} (METIS: ${ACCEL_VARPRO_METIS_LIBRARY})")
# <<< AcceleratedVarPro sources
# >>> AcceleratedVarPro adapter (Formulation::AcceleratedVarPro)
list(APPEND VARPRO_HDRS
  ${VARPRO_HDR_DIR}/AcceleratedVarPro.h
  ${VARPRO_SOURCE_DIR}/accelerated_varpro/AcceleratedVarProBridge.h
  ${VARPRO_SOURCE_DIR}/accelerated_varpro/PrototypeGlue.h
)
list(APPEND VARPRO_SRCS
  ${VARPRO_SOURCE_DIR}/AcceleratedVarPro.cpp
  ${VARPRO_SOURCE_DIR}/accelerated_varpro/AcceleratedVarProBridge.cpp
  ${VARPRO_SOURCE_DIR}/accelerated_varpro/PrototypeGlue.cpp
)
# <<< AcceleratedVarPro adapter

# The VARPRO library
add_library(${PROJECT_NAME} SHARED ${VARPRO_HDRS} ${VARPRO_SRCS})
target_include_directories(${PROJECT_NAME} PUBLIC ${VARPRO_INCLUDES} ${OPTIMIZATION_INCLUDE_DIR})
target_link_libraries(${PROJECT_NAME} PUBLIC ILDL ${SPQR_LIBRARIES} ${BLAS_LIBRARIES} ${OPTIMIZATION_LIBRARIES} ${PRECONDITIONERS_LIBRARIES})

# >>> AcceleratedVarPro link
target_compile_definitions(${PROJECT_NAME} PUBLIC CORA_HAS_CHOLMOD=1)
target_include_directories(${PROJECT_NAME} PUBLIC ${ACCEL_VARPRO_CHOLMOD_INCLUDE_DIR})
target_link_libraries(${PROJECT_NAME} PUBLIC ${ACCEL_VARPRO_CHOLMOD_LIBRARY})
if(ACCEL_VARPRO_METIS_LIBRARY)
  target_link_libraries(${PROJECT_NAME} PUBLIC ${ACCEL_VARPRO_METIS_LIBRARY})
endif()
# <<< AcceleratedVarPro link

if(OPENMP_FOUND)
# Add additional compilation flags to enable OpenMP support
set_target_properties(${PROJECT_NAME} PROPERTIES COMPILE_FLAGS ${OpenMP_CXX_FLAGS})
set_target_properties(${PROJECT_NAME} PROPERTIES LINK_FLAGS "-fopenmp")
endif()

# If python bindings are enabled, set warning that this is not implemented yet
if(${BUILD_PYTHON_BINDINGS})
message(WARNING "Python bindings are not implemented yet.")
endif()

# Examples
if(${BUILD_EXAMPLES})
message(STATUS "Building c++ examples")
  add_subdirectory(${VARPRO_EXAMPLES_DIR})
endif()

# ============================================================
# GPU (CUDA) solver library
# ============================================================

if(${ENABLE_GPU})
  message(STATUS "Enabling GPU (CUDA) acceleration")

  # Enable CUDA language for this project
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  # GPU architecture. Default to the *native* architecture of the card in the
  # machine rather than a hardcoded sm_86: building sm_86 on a newer card means
  # every kernel is JIT-recompiled from Ampere PTX at load time, and (worse)
  # links whatever cuBLAS/cuSPARSE ship with the chosen toolkit, which for an
  # old nvcc have no tuning for the actual device.
  #
  # "native" needs CMake >= 3.24 and an nvcc that knows the arch; if the
  # toolkit is too old for the installed GPU, fall back to the newest virtual
  # architecture it does support so we at least emit forward-compatible PTX.
  # CMake "native" needs >= 3.24, so pick from the toolkit version instead.
  # 12.8+ can emit real SASS for Blackwell (sm_120); 12.0-12.7 top out at
  # sm_90, so emit compute_90 PTX and let the driver JIT forward to newer
  # cards; anything older keeps the historical sm_86 default.
  # CMake < 3.24 pre-populates CMAKE_CUDA_ARCHITECTURES with a low default
  # (often 52) during enable_language(CUDA), so NOT DEFINED is not enough --
  # also override that stale default unless the user asked for it explicitly.
  if(NOT DEFINED VARPRO_CUDA_ARCH_USER_SET AND
     (NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "52"))
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
      set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "CUDA architectures to compile for" FORCE)
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.0)
      set(CMAKE_CUDA_ARCHITECTURES "90-virtual" CACHE STRING "CUDA architectures to compile for" FORCE)
    else()
      set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA architectures to compile for" FORCE)
    endif()
    message(STATUS "auto-selected CUDA arch: ${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  message(STATUS "CUDA toolkit ${CUDAToolkit_VERSION} at ${CUDAToolkit_BIN_DIR}")

  set(VARPROGPU_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set(VARPROGPU_CUDA_DIR    ${CMAKE_CURRENT_SOURCE_DIR}/cuda)

  set(VARPROGPU_HDRS
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/CudaErrorCheck.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/DeviceBuffer.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/GpuLinearAlgebra.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/ManifoldKernels.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/MatrixFreeSchurOperator.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/RTRSolver.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/GpuRTRSolver.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/GpuSparseSolver.h
    ${VARPROGPU_INCLUDE_DIR}/VarProGPU/GpuDenseSchur.h
  )

  set(VARPROGPU_CUDA_SRCS
    ${VARPROGPU_CUDA_DIR}/gpu_linear_algebra.cu
    ${VARPROGPU_CUDA_DIR}/manifold_kernels.cu
  )

  # These files use cuBLAS/cuSPARSE C API + Eigen — compile with g++, not nvcc
  set(VARPROGPU_CXX_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/GpuLinearAlgebra.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/ManifoldOps.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/GpuSparseSolver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/GpuDenseSchur.cpp
  )

  # cuDSS: NVIDIA's sparse direct solver. Optional -- without it the
  # marginalized formulations fall back to solving M on the host via CHOLMOD,
  # which costs a synchronize + PCIe round-trip per inner tCG iteration.
  find_path(CUDSS_INCLUDE_DIR cudss.h
    HINTS ${CUDAToolkit_INCLUDE_DIRS} /usr/include/libcudss/12 /usr/include/libcudss
          /usr/local/cudss/include
    PATH_SUFFIXES include)
  find_library(CUDSS_LIBRARY NAMES cudss
    HINTS /usr/lib/x86_64-linux-gnu/libcudss/12 /usr/lib/x86_64-linux-gnu/libcudss
          /usr/local/cudss/lib64 ${CUDAToolkit_LIBRARY_DIR})
  if(CUDSS_INCLUDE_DIR AND CUDSS_LIBRARY)
    message(STATUS "Found cuDSS: ${CUDSS_LIBRARY}")
    set(VARPRO_CUDSS_FOUND TRUE)
  else()
    message(STATUS "cuDSS NOT found - GPU sparse solves will fall back to host CHOLMOD")
    set(VARPRO_CUDSS_FOUND FALSE)
  endif()

  add_library(VARPROGPU SHARED
    ${VARPROGPU_HDRS}
    ${VARPROGPU_CUDA_SRCS}
    ${VARPROGPU_CXX_SRCS}
  )
  target_include_directories(VARPROGPU PUBLIC
    ${VARPROGPU_INCLUDE_DIR}
    ${VARPRO_INCLUDES}
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(VARPROGPU PUBLIC
    VARPRO
    CUDA::cublas
    CUDA::cusparse
  )
  target_compile_definitions(VARPROGPU PUBLIC VARPRO_HAVE_CUDA)
  if(VARPRO_CUDSS_FOUND)
    target_include_directories(VARPROGPU PUBLIC ${CUDSS_INCLUDE_DIR})
    target_link_libraries(VARPROGPU PUBLIC ${CUDSS_LIBRARY})
    target_compile_definitions(VARPROGPU PUBLIC VARPRO_HAVE_CUDSS)
  endif()

  # Propagate definition to CPU targets that #include the GPU headers
  target_compile_definitions(VARPRO PUBLIC VARPRO_HAVE_CUDA)

  message(STATUS "GPU library VARPROGPU configured (arch=${CMAKE_CUDA_ARCHITECTURES})")
else()
  message(STATUS "GPU acceleration disabled (use -DENABLE_GPU=ON to enable)")
  # Create an empty interface target so test/benchmark CMakeLists can always link it
  add_library(VARPROGPU INTERFACE)
  target_include_directories(VARPROGPU INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(VARPROGPU INTERFACE VARPRO)
endif()

# ============================================================
# Tests
# ============================================================

if(${BUILD_TESTS})
  message(STATUS "Building GPU solver tests")
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/tests)
endif()

# ============================================================
# Benchmarks
# ============================================================

if(${BUILD_BENCHMARKS})
  message(STATUS "Building GPU solver benchmarks")
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/benchmarks)
endif()

# export VARPRO library

set(CMAKE_EXPORT_PACKAGE_REGISTRY TRUE)
export(PACKAGE ${PROJECT_NAME})

# configure and install VARPROConfig.cmake
message(WARNING "Currently not installing VARPROConfig.cmake -- this is not implemented yet.")
