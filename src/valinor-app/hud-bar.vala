namespace Valinor {
    /**
     * Hardware, DDR4 & Storage HUD Bar displaying live pills for Engine,
     * DRAM Topology, Filesystem, NVMe Temp / RAPL Watts, RAM RSS, tok/s, and TTFT.
     */
    public class HudBar : Gtk.Box {
        private Gtk.Label _engine_pill;
        private Gtk.Label _dram_pill;
        private Gtk.Label _fs_pill;
        private Gtk.Label _thermal_pill;
        private Gtk.Label _rss_pill;
        private Gtk.Label _tps_pill;
        private Gtk.Label _ttft_pill;

        public HudBar () {
            Object (
                orientation: Gtk.Orientation.HORIZONTAL,
                spacing: 6
            );
            add_css_class ("hud-bar");

            var flow = new Gtk.FlowBox ();
            flow.selection_mode = Gtk.SelectionMode.NONE;
            flow.homogeneous = false;
            flow.row_spacing = 4;
            flow.column_spacing = 6;
            flow.min_children_per_line = 2;
            flow.max_children_per_line = 10;
            flow.hexpand = true;

            _engine_pill = make_pill ("Engine: Probing…", "pill-accent");
            _dram_pill = make_pill ("DRAM: Probing…", null);
            _fs_pill = make_pill ("FS: Probing…", null);
            _thermal_pill = make_pill ("NVMe: -- °C | -- W", "pill-ok");
            _rss_pill = make_pill ("RSS: -- MB", null);
            _tps_pill = make_pill ("0.0 tok/s", "pill-accent");
            _ttft_pill = make_pill ("TTFT: -- ms", null);

            flow.insert (_engine_pill, -1);
            flow.insert (_dram_pill, -1);
            flow.insert (_fs_pill, -1);
            flow.insert (_thermal_pill, -1);
            flow.insert (_rss_pill, -1);
            flow.insert (_tps_pill, -1);
            flow.insert (_ttft_pill, -1);

            append (flow);
        }

        private Gtk.Label make_pill (string text, string? extra_class) {
            var lbl = new Gtk.Label (text);
            lbl.add_css_class ("hud-pill");
            if (extra_class != null) {
                lbl.add_css_class (extra_class);
            }
            lbl.selectable = false;
            return lbl;
        }

        private void set_label_if_changed (Gtk.Label pill, string text) {
            if (pill.label != text) {
                pill.label = text;
            }
        }

        private void set_pill_state (Gtk.Label pill, string state_class) {
            if (state_class != "" && pill.has_css_class (state_class)) {
                return;
            }
            pill.remove_css_class ("pill-ok");
            pill.remove_css_class ("pill-warn");
            pill.remove_css_class ("pill-err");
            pill.remove_css_class ("pill-accent");
            if (state_class != "") {
                pill.add_css_class (state_class);
            }
        }

        public void update_from_hw (Sulimo.HwProfile hw, string engine_badge) {
            set_label_if_changed (_engine_pill, "Engine: %s".printf (engine_badge));

            string dram_str;
            switch (hw.dram_type) {
                case Sulimo.DramType.UDIMM_DUAL:
                    dram_str = "DDR4 UDIMM Dual";
                    break;
                case Sulimo.DramType.UDIMM_SINGLE:
                    dram_str = "DDR4 UDIMM Single";
                    break;
                case Sulimo.DramType.SODIMM_DUAL:
                    dram_str = "DDR4 SODIMM Dual";
                    break;
                case Sulimo.DramType.SODIMM_SINGLE:
                    dram_str = "DDR4 SODIMM Single";
                    break;
                case Sulimo.DramType.DDR5_DUAL:
                    dram_str = "DDR5 Dual";
                    break;
                default:
                    dram_str = "DRAM Unknown";
                    break;
            }
            if (hw.dram_bandwidth_gbps > 0.1) {
                set_label_if_changed (_dram_pill, "%s (%.1f GB/s)".printf (dram_str, hw.dram_bandwidth_gbps));
            } else {
                set_label_if_changed (_dram_pill, dram_str);
            }

            switch (hw.fs_type) {
                case Sulimo.FsType.EXT4:
                    set_label_if_changed (_fs_pill, "FS: EXT4");
                    break;
                case Sulimo.FsType.BTRFS:
                    set_label_if_changed (_fs_pill, "FS: BTRFS");
                    break;
                case Sulimo.FsType.OTHER:
                    set_label_if_changed (_fs_pill, "FS: OTHER");
                    break;
                default:
                    set_label_if_changed (_fs_pill, "FS: Unknown");
                    break;
            }

            double temp_c = (hw.nvme_temp_mc >= 0) ? ((double) hw.nvme_temp_mc / 1000.0) : -1.0;
            double watts = (double) hw.rapl_power_uw / 1000000.0;
            update_thermal_label (temp_c, watts);
        }

        public void update_from_stats (ProviderStats stats) {
            string badge = (stats.engine_badge != null && stats.engine_badge != "")
                ? stats.engine_badge
                : "Ready";
            if (stats.engine_badge != null && stats.engine_badge != "") {
                set_label_if_changed (_engine_pill, "Engine: %s".printf (stats.engine_badge));
            }
            if (stats.has_hw_profile) {
                update_from_hw (stats.hw_profile, badge);
            }

            double temp_c = stats.perf.nvme_temp_c;
            double watts = stats.perf.rapl_watts;
            if (temp_c >= 0 || watts > 0.0) {
                update_thermal_label (temp_c, watts);
            }

            double rss = stats.perf.rss_mb;
            set_label_if_changed (_rss_pill, (rss > 0.0) ? "RSS: %.1f MB".printf (rss) : "RSS: -- MB");
            set_label_if_changed (_tps_pill, "%.1f tok/s".printf (stats.perf.tok_per_sec));
            set_label_if_changed (_ttft_pill, (stats.perf.ttft_ms > 0.0)
                ? "TTFT: %.1f ms".printf (stats.perf.ttft_ms)
                : "TTFT: -- ms");
        }

        private void update_thermal_label (double temp_c, double watts) {
            string t_str = (temp_c >= 0.0) ? "%.1f °C".printf (temp_c) : "-- °C";
            string w_str = (watts > 0.0) ? "%.1f W".printf (watts) : "-- W";
            set_label_if_changed (_thermal_pill, "NVMe: %s | %s".printf (t_str, w_str));

            if (temp_c >= 72.0) {
                set_pill_state (_thermal_pill, "pill-err");
            } else if (temp_c >= 62.0) {
                set_pill_state (_thermal_pill, "pill-warn");
            } else {
                set_pill_state (_thermal_pill, "pill-ok");
            }
        }
    }
}
