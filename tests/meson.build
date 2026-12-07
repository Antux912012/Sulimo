test_abi_exe = executable(
  'test_abi',
  files('test_abi.c'),
  dependencies: [sulimo_kernels_dep],
  install: false
)

test('abi-c11-layout', test_abi_exe)

test_vala_abi_exe = executable(
  'test_vala_abi',
  files('test_vala_abi.vala'),
  dependencies: [glib_dep, gobject_dep, sulimo_kernels_vala_dep],
  install: false
)

test('abi-vala-vapi', test_vala_abi_exe)

test_kernels_exe = executable(
  'test_kernels',
  files('test_kernels.c'),
  dependencies: [sulimo_kernels_dep, m_dep],
  install: false
)

test('kernels-hal-simd-sampler', test_kernels_exe)

test_gguf_fuzz_exe = executable(
  'test_gguf_fuzz',
  files('../src/sulimo-core/sulimo-storage-c.vapi', 'test_gguf_fuzz.vala'),
  dependencies: [glib_dep, gobject_dep, gio_dep, sulimo_kernels_vala_dep, sulimo_core_dep],
  c_args: ['-include', 'sulimo-core.h'],
  install: false
)

test('gguf-fuzz-bounds-overflow', test_gguf_fuzz_exe)

test_ipc_watchdog_exe = executable(
  'test_ipc_watchdog',
  files('../src/sulimo-core/sulimo-storage-c.vapi', 'test_ipc_watchdog.vala'),
  dependencies: [glib_dep, gobject_dep, gio_dep, gio_unix_dep, sulimo_kernels_vala_dep, sulimo_core_dep],
  vala_args: ['--pkg', 'posix'],
  c_args: ['-include', 'sulimo-core.h'],
  install: false
)

test('ipc-spsc-watchdog-faults', test_ipc_watchdog_exe, timeout: 60)

test_storage_kv_exe = executable(
  'test_storage_kv',
  files('../src/sulimo-core/sulimo-storage-c.vapi', 'test_storage_kv.vala'),
  dependencies: [glib_dep, gobject_dep, gio_dep, sulimo_kernels_vala_dep, sulimo_core_dep],
  vala_args: ['--pkg', 'posix'],
  c_args: ['-include', 'sulimo-core.h'],
  install: false
)

test('storage-arena-kv-repack', test_storage_kv_exe, depends: [sulimo_opt_exe])
