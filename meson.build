project(
  'sulimo-valinor',
  'c', 'vala',
  version: '0.0.1',
  license: 'MIT',
  meson_version: '>= 0.62.0',
  default_options: [
    'c_std=c11',
    'warning_level=2',
    'buildtype=release',
    'b_lto=true',
  ]
)

cc = meson.get_compiler('c')

add_project_arguments(
  ['-D_GNU_SOURCE'],
  language: 'c'
)

# Core system & GNOME dependencies
glib_dep     = dependency('glib-2.0', version: '>= 2.80')
gobject_dep  = dependency('gobject-2.0', version: '>= 2.80')
gio_dep      = dependency('gio-2.0', version: '>= 2.80')
gio_unix_dep = dependency('gio-unix-2.0', version: '>= 2.80')
gtk4_dep     = dependency('gtk4', version: '>= 4.18')
adw_dep      = dependency('libadwaita-1', version: '>= 1.8')

m_dep        = cc.find_library('m', required: true)
dl_dep       = cc.find_library('dl', required: true)
pthread_dep  = dependency('threads')

# Shared include root for sulimo-abi.h
sulimo_kernels_inc = include_directories('src/sulimo-kernels')

subdir('src/sulimo-kernels')
subdir('src/sulimo-core')

if get_option('enable_vulkan')
  subdir('src/sulimo-vk')
endif

subdir('src/sulimo-opt')

if get_option('enable_valinor')
  subdir('src/valinor-app')
endif

if get_option('enable_tests')
  subdir('tests')
endif
