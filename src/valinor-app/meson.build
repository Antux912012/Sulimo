gnome = import('gnome')

valinor_resources = gnome.compile_resources(
  'valinor-resources',
  meson.project_source_root() / 'data' / 'valinor.gresource.xml',
  source_dir: meson.project_source_root() / 'data'
)

desktop_conf = configuration_data()
desktop_conf.set('EXEC', 'valinor')
desktop_conf.set('VERSION', meson.project_version())

configure_file(
  input: meson.project_source_root() / 'data' / 'io.github.antux912012.Valinor.desktop.in',
  output: 'io.github.antux912012.Valinor.desktop',
  configuration: desktop_conf,
  install: true,
  install_dir: get_option('datadir') / 'applications'
)

install_data(
  meson.project_source_root() / 'data' / 'io.github.antux912012.Valinor.metainfo.xml',
  install_dir: get_option('datadir') / 'metainfo'
)

install_data(
  meson.project_source_root() / 'data' / 'icons' / 'hicolor' / 'scalable' / 'apps' / 'io.github.antux912012.Sulimo.svg',
  rename: 'io.github.antux912012.Valinor.svg',
  install_dir: get_option('datadir') / 'icons' / 'hicolor' / 'scalable' / 'apps'
)

valinor_deps = [
  glib_dep,
  gobject_dep,
  gio_dep,
  gio_unix_dep,
  gtk4_dep,
  adw_dep,
  sulimo_kernels_vala_dep,
  sulimo_core_dep,
]

valinor_vala_args = [
  '--pkg', 'posix',
]

if get_option('enable_vulkan')
  valinor_deps += sulimo_vk_vala_dep
  valinor_vala_args += ['-D', 'ENABLE_VULKAN']
endif

valinor_exe = executable(
  'valinor',
  files(
    'main.vala',
    'provider.vala',
    'hud-bar.vala',
    'window.vala',
  ) + [valinor_resources],
  dependencies: valinor_deps,
  vala_args: valinor_vala_args,
  install: true
)
