sulimo_kernels_lib = static_library(
  'sulimo-kernels',
  files(
    'sulimo_abi.c',
    'sulimo_hal.c',
    'sulimo_kernels_cpu.c',
    'sulimo_sampler.c',
    'sulimo_infer.c'
  ),
  c_args: [
    '-Wall',
    '-Wextra',
    '-Werror=implicit-function-declaration',
    '-fno-math-errno',
    '-fno-trapping-math'
  ],
  include_directories: sulimo_kernels_inc,
  dependencies: [m_dep, pthread_dep],
  install: false
)

sulimo_kernels_vapi = files('sulimo-kernels.vapi')

sulimo_kernels_dep = declare_dependency(
  link_with: sulimo_kernels_lib,
  include_directories: sulimo_kernels_inc
)

sulimo_kernels_vala_dep = declare_dependency(
  dependencies: sulimo_kernels_dep,
  sources: sulimo_kernels_vapi
)
