sulimo_core_sources = files(
  'sulimo_storage_c.c',
  'sulimo-storage-c.vapi',
  'arena.vala',
  'gguf-reader.vala',
  'storage-engine.vala',
  'prefix-kv-cache.vala',
  'compute-pool.vala',
  'spsc-ipc.vala',
  'engine.vala',
)

sulimo_core_lib = static_library(
  'sulimo-core',
  sulimo_core_sources,
  include_directories: [
    include_directories('.'),
    sulimo_kernels_inc,
  ],
  dependencies: [
    glib_dep,
    gobject_dep,
    gio_dep,
    gio_unix_dep,
    pthread_dep,
    sulimo_kernels_vala_dep,
  ],
  vala_header: 'sulimo-core.h',
  vala_vapi: 'sulimo-core.vapi',
  install: false
)

sulimo_core_dep = declare_dependency(
  link_with: sulimo_core_lib,
  include_directories: include_directories('.'),
  dependencies: [glib_dep, gobject_dep, gio_dep, gio_unix_dep, sulimo_kernels_vala_dep]
)
