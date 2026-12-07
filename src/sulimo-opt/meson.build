sulimo_opt_exe = executable(
  'sulimo-opt',
  files(
    '../sulimo-core/sulimo-storage-c.vapi',
    'main.vala',
    'repack.vala',
    'quantize.vala',
  ),
  dependencies: [
    glib_dep,
    gobject_dep,
    gio_dep,
    gio_unix_dep,
    m_dep,
    sulimo_kernels_vala_dep,
    sulimo_core_dep,
  ],
  c_args: ['-include', 'sulimo-core.h'],
  install: true
)
