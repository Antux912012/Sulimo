Name:           sulimo-valinor
Version:        0.0.2
Release:        1%{?dist}
Summary:        Sulimo local LLM inference engine & Valinor GTK4 desktop app

License:        GPL-3.0-or-later AND MIT
URL:            https://github.com/Antux912012/Sulimo
Source0:        %{name}-%{version}.tar.gz

BuildRequires:  gcc
BuildRequires:  meson >= 0.62
BuildRequires:  ninja-build
BuildRequires:  pkgconf-pkg-config
BuildRequires:  vala >= 0.56
BuildRequires:  glib2-devel >= 2.80
BuildRequires:  gtk4-devel >= 4.18
BuildRequires:  libadwaita-devel >= 1.8
BuildRequires:  vulkan-headers

Requires:       glib2 >= 2.80
Requires:       gtk4 >= 4.18
Requires:       libadwaita >= 1.8
Recommends:     mesa-vulkan-drivers

%description
Valinor is a lightweight native GTK4 and Libadwaita desktop application for
local LLM inference, powered by Project Sulimo (Pure Vala + C11 SIMD kernels,
Hybrid Pin+Stream storage, and SPSC watchdog IPC).

%prep
%autosetup

%build
%meson -Denable_tests=false -Denable_vulkan=true -Denable_valinor=true
%meson_build

%install
%meson_install
install -Dm644 data/icons/hicolor/512x512/apps/io.github.antux912012.Valinor.png \
  %{buildroot}%{_datadir}/icons/hicolor/512x512/apps/io.github.antux912012.Valinor.png
install -Dm644 data/icons/hicolor/scalable/apps/io.github.antux912012.Sulimo.svg \
  %{buildroot}%{_datadir}/icons/hicolor/scalable/apps/io.github.antux912012.Sulimo.svg

%files
%license LICENSE THIRD_PARTY_NOTICES.md
%doc README.md 00_MASTER_ARCHITECTURE.md
%{_bindir}/valinor
%{_bindir}/sulimo-opt
%{_datadir}/applications/io.github.antux912012.Valinor.desktop
%{_datadir}/metainfo/io.github.antux912012.Valinor.metainfo.xml
%{_datadir}/icons/hicolor/512x512/apps/io.github.antux912012.Valinor.png
%{_datadir}/icons/hicolor/scalable/apps/io.github.antux912012.Sulimo.svg

%changelog
* Tue Dec 08 2026 Antonio <antux912012@users.noreply.github.com> - 0.0.2-1
- Implement C11 + Vala transformer forward pass (LFM2, LFM2-MoE, LLaMA/Qwen2)
- Preserve full GGUF metadata in sulimo-opt repack
