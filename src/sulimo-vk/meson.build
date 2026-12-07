sulimo_vk_lib = static_library(
  'sulimo-vk',
  files('sulimo_vk.c'),
  dependencies: [dl_dep, m_dep, sulimo_kernels_dep],
  install: false
)

sulimo_vk_dep = declare_dependency(
  link_with: sulimo_vk_lib,
  include_directories: include_directories('.'),
  dependencies: [dl_dep, sulimo_kernels_dep]
)

sulimo_vk_vala_dep = declare_dependency(
  sources: files('sulimo-vk.vapi'),
  dependencies: [sulimo_vk_dep, sulimo_kernels_vala_dep]
)

glslang = find_program('glslangValidator', required: false)
if glslang.found()
  shader_names = [
    'matmul_q4_k.comp',
    'matmul_q8_0.comp',
    'rmsnorm.comp',
    'rope.comp',
    'flash_attn_decode.comp',
  ]
  spv_targets = []
  foreach shader : shader_names
    spv_targets += custom_target(
      shader + '.spv',
      input: files('shaders/' + shader),
      output: shader + '.spv',
      command: [glslang, '-V', '--target-env', 'vulkan1.2', '@INPUT@', '-o', '@OUTPUT@'],
      build_by_default: true
    )
  endforeach
endif
