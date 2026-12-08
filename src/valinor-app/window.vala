namespace Valinor {
    private class ModelItem : GLib.Object {
        public string path { get; private set; }
        public string name { get; private set; }
        public string dir { get; private set; }
        public bool is_placeholder { get; private set; }

        public ModelItem (string path, bool is_placeholder = false) {
            this.path = path;
            this.is_placeholder = is_placeholder;
            if (is_placeholder) {
                this.name = "No GGUF models found";
                this.dir = "Use Open (Ctrl+O) to select a .gguf file";
            } else {
                this.name = GLib.Path.get_basename (path);
                this.dir = GLib.Path.get_dirname (path);
            }
        }
    }

    private class HwProbeResult : GLib.Object {
        public Sulimo.HwProfile profile;
        public bool ok;

        public HwProbeResult (Sulimo.HwProfile profile, bool ok) {
            this.profile = profile;
            this.ok = ok;
        }
    }

    private class ModelScanResult : GLib.Object {
        public GLib.GenericArray<string> paths;

        public ModelScanResult (owned GLib.GenericArray<string> paths) {
            this.paths = (owned) paths;
        }
    }

    public class Window : Adw.ApplicationWindow {
        private ProviderManager _provider_mgr;
        private Sulimo.HwProfile _hw_profile;
        private bool _hw_ready = false;

        private Adw.ToastOverlay _toast_overlay;
        private Adw.NavigationSplitView _split_view;
        private Adw.Banner _alert_banner;
        private HudBar _hud_bar;

        private Gtk.DropDown _provider_dropdown;
        private Gtk.ListBox _model_list;
        private GLib.ListStore _model_store;
        private Gtk.Label _kv_status_label;
        private Gtk.Button _optimize_btn;
        private Gtk.Button _opt_cancel_btn;
        private Gtk.Button _rollback_btn;
        private Gtk.Button _clear_kv_btn;

        private Gtk.TextView _output_view;
        private Gtk.TextBuffer _output_buffer;
        private Gtk.TextMark _end_mark;
        private Gtk.ScrolledWindow _output_scroll;
        private Gtk.Entry _prompt_entry;
        private Gtk.Button _send_btn;
        private Gtk.Button _stop_btn;
        private Adw.WindowTitle _content_title;

        private string? _selected_model_path = null;
        private GLib.Cancellable? _gen_cancellable = null;
        private GLib.Cancellable? _opt_cancellable = null;

        /* 60fps Token Batching state */
        private GLib.StringBuilder _token_batch;
        private GLib.Mutex _batch_mutex;
        private uint _flush_tick_id = 0;
        private bool _is_generating = false;
        private uint _telemetry_timer_id = 0;

        /* Sampler settings */
        private float _temperature = 0.7f;
        private float _top_p = 0.9f;
        private int _top_k = 40;
        private float _min_p = 0.05f;
        private float _repeat_penalty = 1.1f;
        private uint64 _seed = 42;

        public Window (Adw.Application app) {
            Object (
                application: app,
                title: "Valinor",
                default_width: 1120,
                default_height: 740
            );
            add_css_class ("valinor-window");

            _provider_mgr = new ProviderManager ();
            _token_batch = new GLib.StringBuilder ();
            _hw_profile = Sulimo.HwProfile ();

            setup_actions ();
            build_ui ();
            connect_signals ();
            schedule_lazy_probe ();
        }

        ~Window () {
            if (_flush_tick_id != 0) {
                _output_view.remove_tick_callback (_flush_tick_id);
                _flush_tick_id = 0;
            }
            if (_telemetry_timer_id != 0) {
                GLib.Source.remove (_telemetry_timer_id);
                _telemetry_timer_id = 0;
            }
            if (_gen_cancellable != null) {
                _gen_cancellable.cancel ();
                _gen_cancellable = null;
            }
            if (_opt_cancellable != null) {
                _opt_cancellable.cancel ();
                _opt_cancellable = null;
            }
            _provider_mgr.unload_active ();
        }

        private void setup_actions () {
            var open_act = new GLib.SimpleAction ("open-model", null);
            open_act.activate.connect (() => open_model_dialog ());
            add_action (open_act);

            var prefs_act = new GLib.SimpleAction ("preferences", null);
            prefs_act.activate.connect (() => show_preferences_dialog ());
            add_action (prefs_act);

            var shortcuts_act = new GLib.SimpleAction ("shortcuts", null);
            shortcuts_act.activate.connect (() => show_shortcuts_dialog ());
            add_action (shortcuts_act);

            var clear_act = new GLib.SimpleAction ("clear-output", null);
            clear_act.activate.connect (() => {
                _output_buffer.set_text ("", 0);
            });
            add_action (clear_act);
        }

        private void build_ui () {
            _toast_overlay = new Adw.ToastOverlay ();

            _split_view = new Adw.NavigationSplitView ();
            _split_view.min_sidebar_width = 280;
            _split_view.max_sidebar_width = 360;

            /* Sidebar */
            var sidebar_toolbar = new Adw.ToolbarView ();
            var sidebar_header = new Adw.HeaderBar ();
            sidebar_header.title_widget = new Adw.WindowTitle ("Valinor Studio", "v0.0.2");
            sidebar_toolbar.add_top_bar (sidebar_header);

            var sidebar_scroll = new Gtk.ScrolledWindow ();
            sidebar_scroll.hscrollbar_policy = Gtk.PolicyType.NEVER;
            sidebar_scroll.add_css_class ("sidebar-panel");

            var sidebar_box = new Gtk.Box (Gtk.Orientation.VERTICAL, 10);
            sidebar_box.margin_top = 12;
            sidebar_box.margin_bottom = 12;
            sidebar_box.margin_start = 12;
            sidebar_box.margin_end = 12;

            var eng_lbl = new Gtk.Label ("INFERENCE ENGINE");
            eng_lbl.xalign = 0;
            eng_lbl.add_css_class ("sidebar-section-title");
            sidebar_box.append (eng_lbl);

            var provider_names = new Gtk.StringList (null);
            for (uint i = 0; i < _provider_mgr.count (); i++) {
                var p = _provider_mgr.get_provider (i);
                if (p != null) {
                    provider_names.append (p.display_name);
                }
            }
            _provider_dropdown = new Gtk.DropDown (provider_names, null);
            _provider_dropdown.selected = 0;
            sidebar_box.append (_provider_dropdown);

            var model_hdr_box = new Gtk.Box (Gtk.Orientation.HORIZONTAL, 6);
            var mod_lbl = new Gtk.Label ("GGUF MODELS");
            mod_lbl.xalign = 0;
            mod_lbl.hexpand = true;
            mod_lbl.add_css_class ("sidebar-section-title");
            model_hdr_box.append (mod_lbl);

            var open_btn = new Gtk.Button.from_icon_name ("document-open-symbolic");
            open_btn.tooltip_text = "Open GGUF Model (Ctrl+O)";
            open_btn.add_css_class ("flat");
            open_btn.action_name = "win.open-model";
            model_hdr_box.append (open_btn);

            var rescan_btn = new Gtk.Button.from_icon_name ("view-refresh-symbolic");
            rescan_btn.tooltip_text = "Rescan Model Directories";
            rescan_btn.add_css_class ("flat");
            rescan_btn.clicked.connect (() => scan_models_async ());
            model_hdr_box.append (rescan_btn);
            sidebar_box.append (model_hdr_box);

            _model_store = new GLib.ListStore (typeof (ModelItem));
            _model_list = new Gtk.ListBox ();
            _model_list.selection_mode = Gtk.SelectionMode.SINGLE;
            _model_list.add_css_class ("boxed-list");
            _model_list.bind_model (_model_store, (item) => {
                var mi = (ModelItem) item;
                var row = new Adw.ActionRow ();
                row.title = mi.name;
                row.subtitle = mi.dir;
                row.activatable = !mi.is_placeholder;
                row.set_data<string> ("model-path", mi.path);
                return row;
            });
            sidebar_box.append (_model_list);

            var opt_lbl = new Gtk.Label ("OPTIMIZER & PREFIX CACHE");
            opt_lbl.xalign = 0;
            opt_lbl.add_css_class ("sidebar-section-title");
            sidebar_box.append (opt_lbl);

            var opt_box = new Gtk.Box (Gtk.Orientation.HORIZONTAL, 6);
            _optimize_btn = new Gtk.Button.with_label ("Optimize Model (sulimo-opt repack)");
            _optimize_btn.sensitive = false;
            _optimize_btn.hexpand = true;
            _optimize_btn.add_css_class ("suggested-action");
            _optimize_btn.clicked.connect (() => run_model_optimizer ());
            opt_box.append (_optimize_btn);

            _opt_cancel_btn = new Gtk.Button.from_icon_name ("process-stop-symbolic");
            _opt_cancel_btn.tooltip_text = "Cancel Optimization";
            _opt_cancel_btn.add_css_class ("destructive-action");
            _opt_cancel_btn.visible = false;
            _opt_cancel_btn.clicked.connect (() => {
                if (_opt_cancellable != null) {
                    _opt_cancellable.cancel ();
                }
            });
            opt_box.append (_opt_cancel_btn);
            sidebar_box.append (opt_box);

            _kv_status_label = new Gtk.Label ("Prefix KV-Cache: 0 tokens");
            _kv_status_label.xalign = 0;
            _kv_status_label.add_css_class ("caption");
            sidebar_box.append (_kv_status_label);

            var kv_btn_box = new Gtk.Box (Gtk.Orientation.HORIZONTAL, 6);
            kv_btn_box.homogeneous = true;
            _rollback_btn = new Gtk.Button.with_label ("Rollback Prefix");
            _rollback_btn.clicked.connect (() => on_rollback_prefix ());
            _clear_kv_btn = new Gtk.Button.with_label ("Clear Cache");
            _clear_kv_btn.clicked.connect (() => on_clear_kv_cache ());
            kv_btn_box.append (_rollback_btn);
            kv_btn_box.append (_clear_kv_btn);
            sidebar_box.append (kv_btn_box);

            sidebar_scroll.child = sidebar_box;
            sidebar_toolbar.content = sidebar_scroll;

            var sidebar_page = new Adw.NavigationPage (sidebar_toolbar, "Engines & Models");
            _split_view.sidebar = sidebar_page;

            /* Content Area */
            var content_toolbar = new Adw.ToolbarView ();
            var content_header = new Adw.HeaderBar ();
            _content_title = new Adw.WindowTitle ("No Model Loaded", "Select a GGUF model or open one");
            content_header.title_widget = _content_title;

            var prefs_btn = new Gtk.Button.from_icon_name ("emblem-system-symbolic");
            prefs_btn.tooltip_text = "Preferences (Ctrl+,)";
            prefs_btn.action_name = "win.preferences";
            content_header.pack_end (prefs_btn);

            var shortcuts_btn = new Gtk.Button.from_icon_name ("preferences-desktop-keyboard-shortcuts-symbolic");
            shortcuts_btn.tooltip_text = "Keyboard Shortcuts (Ctrl+?)";
            shortcuts_btn.action_name = "win.shortcuts";
            content_header.pack_end (shortcuts_btn);

            content_toolbar.add_top_bar (content_header);

            var content_box = new Gtk.Box (Gtk.Orientation.VERTICAL, 0);

            _alert_banner = new Adw.Banner ("");
            _alert_banner.button_label = "Dismiss";
            _alert_banner.revealed = false;
            _alert_banner.button_clicked.connect (() => {
                _alert_banner.revealed = false;
            });
            content_box.append (_alert_banner);

            _hud_bar = new HudBar ();
            content_box.append (_hud_bar);

            _output_view = new Gtk.TextView ();
            _output_view.editable = false;
            _output_view.cursor_visible = false;
            _output_view.wrap_mode = Gtk.WrapMode.WORD_CHAR;
            _output_view.add_css_class ("telemetry-mono");
            _output_view.vexpand = true;
            _output_buffer = _output_view.buffer;
            Gtk.TextIter init_end;
            _output_buffer.get_end_iter (out init_end);
            _end_mark = _output_buffer.create_mark ("end-mark", init_end, false);

            _output_scroll = new Gtk.ScrolledWindow ();
            _output_scroll.vexpand = true;
            _output_scroll.child = _output_view;
            content_box.append (_output_scroll);

            var composer = new Gtk.Box (Gtk.Orientation.HORIZONTAL, 8);
            composer.add_css_class ("composer-box");

            _prompt_entry = new Gtk.Entry ();
            _prompt_entry.placeholder_text = "Enter prompt for local inference…";
            _prompt_entry.hexpand = true;
            _prompt_entry.add_css_class ("composer-entry");
            _prompt_entry.activate.connect (() => on_send_prompt ());
            composer.append (_prompt_entry);

            _send_btn = new Gtk.Button.with_label ("Generate");
            _send_btn.add_css_class ("suggested-action");
            _send_btn.clicked.connect (() => on_send_prompt ());
            composer.append (_send_btn);

            _stop_btn = new Gtk.Button.with_label ("Stop");
            _stop_btn.add_css_class ("destructive-action");
            _stop_btn.sensitive = false;
            _stop_btn.clicked.connect (() => {
                if (_gen_cancellable != null) {
                    _gen_cancellable.cancel ();
                }
            });
            composer.append (_stop_btn);

            content_box.append (composer);
            content_toolbar.content = content_box;

            var content_page = new Adw.NavigationPage (content_toolbar, "Workspace");
            _split_view.content = content_page;

            _toast_overlay.child = _split_view;
            content = _toast_overlay;
        }

        private void connect_signals () {
            _provider_dropdown.notify["selected"].connect (() => {
                uint idx = _provider_dropdown.selected;
                _provider_mgr.select_provider (idx);
                if (_selected_model_path != null) {
                    load_selected_model (_selected_model_path);
                } else {
                    refresh_hud_stats ();
                }
            });

            _provider_mgr.alert_raised.connect ((msg, is_error) => {
                show_banner (msg);
            });

            _model_list.row_activated.connect ((row) => {
                string? path = row.get_data<string> ("model-path");
                if (path != null) {
                    _selected_model_path = path;
                    _optimize_btn.sensitive = true;
                    load_selected_model (path);
                }
            });

            _telemetry_timer_id = GLib.Timeout.add_seconds (2, () => {
                refresh_hud_stats ();
                return GLib.Source.CONTINUE;
            });
        }

        /**
         * Strict Lazy Initialization: present window first, then run HAL probe
         * and model directory scan in background via GLib.Task.
         */
        private void schedule_lazy_probe () {
            GLib.Idle.add (() => {
                var task = new GLib.Task (this, null, (obj, res) => {
                    try {
                        GLib.Value val;
                        if (((GLib.Task) res).propagate_value (out val)) {
                            var hw_res = val.get_object () as HwProbeResult;
                            if (hw_res != null && hw_res.ok) {
                                _hw_profile = hw_res.profile;
                                _hw_ready = true;
                                var active = _provider_mgr.active_provider;
                                string badge = (active != null) ? active.display_name : "Sulimo";
                                _hud_bar.update_from_hw (_hw_profile, badge);

                                if (_hw_profile.nvme_temp_mc >= 72000) {
                                    show_banner ("Thermal Warning: NVMe temperature %.1f °C exceeds 72 °C threshold."
                                        .printf ((double) _hw_profile.nvme_temp_mc / 1000.0));
                                }
                            }
                        }
                    } catch (GLib.Error e) {
                        /* HAL probe failure is non-fatal */
                    }
                    scan_models_async ();
                });

                task.run_in_thread ((t, src_obj, task_data, canc) => {
                    Sulimo.HwProfile prof = Sulimo.HwProfile ();
                    bool ok = (Sulimo.hal_probe (null, out prof) == 0);
                    var val = GLib.Value (typeof (HwProbeResult));
                    val.set_object (new HwProbeResult (prof, ok));
                    t.return_value (val);
                });
                return GLib.Source.REMOVE;
            });
        }

        private static void scan_dir_recursive (
            string dir_path,
            int depth,
            int max_depth,
            GLib.GenericArray<string> found,
            GLib.HashTable<string, bool> seen
        ) {
            if (!GLib.FileUtils.test (dir_path, GLib.FileTest.IS_DIR)) {
                return;
            }
            try {
                var dir = GLib.Dir.open (dir_path, 0);
                string? name = null;
                while ((name = dir.read_name ()) != null) {
                    if (name == "." || name == "..") {
                        continue;
                    }
                    string full = GLib.Path.build_filename (dir_path, name);
                    if (name.has_suffix (".gguf") && GLib.FileUtils.test (full, GLib.FileTest.IS_REGULAR)) {
                        if (!seen.contains (full)) {
                            seen.insert (full, true);
                            found.add (full);
                        }
                    } else if (depth < max_depth && GLib.FileUtils.test (full, GLib.FileTest.IS_DIR)) {
                        scan_dir_recursive (full, depth + 1, max_depth, found, seen);
                    }
                }
            } catch (GLib.FileError e) {
                /* Ignore unreadable directories */
            }
        }

        private void scan_models_async () {
            var task = new GLib.Task (this, null, (obj, res) => {
                _model_store.remove_all ();

                GLib.GenericArray<string>? paths = null;
                try {
                    GLib.Value val;
                    if (((GLib.Task) res).propagate_value (out val)) {
                        var scan_res = val.get_object () as ModelScanResult;
                        if (scan_res != null) {
                            paths = scan_res.paths;
                        }
                    }
                } catch (GLib.Error e) {
                    /* Ignore scan error */
                }

                if (paths == null || paths.length == 0) {
                    _model_store.append (new ModelItem ("", true));
                    return;
                }

                for (uint i = 0; i < paths.length; i++) {
                    _model_store.append (new ModelItem (paths.get (i)));
                }
            });

            task.run_in_thread ((t, src_obj, task_data, canc) => {
                var found = new GLib.GenericArray<string> ();
                var seen = new GLib.HashTable<string, bool> (GLib.str_hash, GLib.str_equal);
                string home = GLib.Environment.get_home_dir ();
                string? snap_real_home = GLib.Environment.get_variable ("SNAP_REAL_HOME");
                string effective_home = (snap_real_home != null && snap_real_home.length > 0) ? snap_real_home : home;

                string[] flat_dirs = {
                    GLib.Path.build_filename (effective_home, "Models"),
                    GLib.Path.build_filename (home, "Models"),
                    GLib.Path.build_filename (GLib.Environment.get_user_data_dir (), "sulimo", "models"),
                    "/var/lib/sulimo/models"
                };
                foreach (unowned string dir_path in flat_dirs) {
                    scan_dir_recursive (dir_path, 0, 2, found, seen);
                }

                string dl_dir = GLib.Path.build_filename (effective_home, "Downloads");
                scan_dir_recursive (dl_dir, 0, 1, found, seen);

                string user_name = GLib.Environment.get_user_name ();
                string[] media_roots = {
                    GLib.Path.build_filename ("/run/media", user_name),
                    GLib.Path.build_filename ("/media", user_name)
                };
                foreach (unowned string mroot in media_roots) {
                    if (GLib.FileUtils.test (mroot, GLib.FileTest.IS_DIR)) {
                        try {
                            var mdir = GLib.Dir.open (mroot, 0);
                            string? dev = null;
                            while ((dev = mdir.read_name ()) != null) {
                                scan_dir_recursive (GLib.Path.build_filename (mroot, dev, "Models"), 0, 2, found, seen);
                            }
                        } catch (GLib.FileError e) {
                            /* Ignore unreadable removable media */
                        }
                    }
                }

                string hf_hub = GLib.Path.build_filename (effective_home, ".cache", "huggingface", "hub");
                scan_dir_recursive (hf_hub, 0, 3, found, seen);

                var val = GLib.Value (typeof (ModelScanResult));
                val.set_object (new ModelScanResult ((owned) found));
                t.return_value (val);
            });
        }

        private void add_model_row (string path) {
            uint n = _model_store.get_n_items ();
            if (n == 1) {
                var first = _model_store.get_item (0) as ModelItem;
                if (first != null && first.is_placeholder) {
                    _model_store.remove (0);
                    n = 0;
                }
            }
            for (uint i = 0; i < n; i++) {
                var item = _model_store.get_item (i) as ModelItem;
                if (item != null && item.path == path) {
                    return;
                }
            }
            _model_store.append (new ModelItem (path));
        }

        private void open_model_dialog () {
            var dialog = new Gtk.FileDialog ();
            dialog.title = "Select GGUF Model";
            var filter = new Gtk.FileFilter ();
            filter.name = "GGUF Models (*.gguf)";
            filter.add_pattern ("*.gguf");
            var filters = new GLib.ListStore (typeof (Gtk.FileFilter));
            filters.append (filter);
            dialog.filters = filters;

            dialog.open.begin (this, null, (obj, res) => {
                try {
                    var file = dialog.open.end (res);
                    if (file != null) {
                        string? path = file.get_path ();
                        if (path != null) {
                            _selected_model_path = path;
                            _optimize_btn.sensitive = true;
                            add_model_row (path);
                            load_selected_model (path);
                        }
                    }
                } catch (GLib.Error e) {
                    if (!(e is Gtk.DialogError.DISMISSED)) {
                        show_toast ("Failed to open file: %s".printf (e.message));
                    }
                }
            });
        }

        private void load_selected_model (string path) {
            var provider = _provider_mgr.active_provider;
            if (provider == null) {
                return;
            }
            _content_title.title = GLib.Path.get_basename (path);
            _content_title.subtitle = "Loading via %s…".printf (provider.display_name);

            provider.load_model_async.begin (path, _hw_profile, null, (obj, res) => {
                try {
                    provider.load_model_async.end (res);
                    _content_title.subtitle = "Loaded • %s".printf (provider.display_name);
                    _provider_mgr.touch_activity ();
                    refresh_hud_stats ();
                    show_toast ("Loaded %s".printf (GLib.Path.get_basename (path)));
                } catch (GLib.Error e) {
                    _content_title.subtitle = "Load failed";
                    show_banner ("Engine Error (%s): %s".printf (provider.display_name, e.message));
                }
            });
        }

        private void on_send_prompt () {
            string prompt = _prompt_entry.text.strip ();
            if (prompt == "" || _is_generating) {
                return;
            }
            var provider = _provider_mgr.active_provider;
            if (provider == null || !provider.is_loaded) {
                show_toast ("Select and load a GGUF model first.");
                return;
            }

            _provider_mgr.touch_activity ();
            _prompt_entry.text = "";
            append_text_immediate ("\n> %s\n".printf (prompt));

            _is_generating = true;
            _send_btn.sensitive = false;
            _stop_btn.sensitive = true;
            _gen_cancellable = new GLib.Cancellable ();
            start_60fps_flush_timer ();

            Sulimo.SamplerParams sp = Sulimo.SamplerParams ();
            sp.temperature = _temperature;
            sp.top_p = _top_p;
            sp.min_p = _min_p;
            sp.repeat_penalty = _repeat_penalty;
            sp.top_k = (int32) _top_k;
            sp.seed = _seed;

            provider.generate_stream_async.begin (
                prompt,
                sp,
                _gen_cancellable,
                (tok) => {
                    _batch_mutex.lock ();
                    _token_batch.append (tok);
                    _batch_mutex.unlock ();
                },
                (obj, res) => {
                    try {
                        provider.generate_stream_async.end (res);
                    } catch (GLib.Error e) {
                        if (!(e is GLib.IOError.CANCELLED)) {
                            show_banner ("Generation error: %s".printf (e.message));
                        }
                    }
                    _is_generating = false;
                    _send_btn.sensitive = true;
                    _stop_btn.sensitive = false;
                    _gen_cancellable = null;
                    refresh_hud_stats ();
                }
            );
        }

        /**
         * 60fps Token Batching: flushes buffered tokens to Gtk.TextBuffer synced to Gdk.FrameClock.
         */
        private void start_60fps_flush_timer () {
            if (_flush_tick_id != 0) {
                return;
            }
            _flush_tick_id = _output_view.add_tick_callback ((widget, frame_clock) => {
                string chunk = "";
                _batch_mutex.lock ();
                if (_token_batch.len > 0) {
                    chunk = _token_batch.str;
                    _token_batch.truncate (0);
                }
                _batch_mutex.unlock ();

                if (chunk.length > 0) {
                    append_text_immediate (chunk);
                }

                if (!_is_generating && chunk.length == 0) {
                    append_text_immediate ("\n");
                    _flush_tick_id = 0;
                    return GLib.Source.REMOVE;
                }
                return GLib.Source.CONTINUE;
            });
        }

        private void append_text_immediate (string text) {
            var adj = _output_scroll.vadjustment;
            bool at_bottom = (adj.value + adj.page_size >= adj.upper - 24.0) || (adj.upper <= adj.page_size);

            Gtk.TextIter end;
            _output_buffer.get_end_iter (out end);
            _output_buffer.insert (ref end, text, -1);
            _output_buffer.move_mark (_end_mark, end);

            if (at_bottom) {
                _output_view.scroll_to_mark (_end_mark, 0.0, false, 0.0, 1.0);
            }
        }

        private void refresh_hud_stats () {
            var provider = _provider_mgr.active_provider;
            if (provider == null) {
                return;
            }
            var stats = provider.get_stats ();
            _hud_bar.update_from_stats (stats);
            _kv_status_label.label = "Prefix KV-Cache: %u tokens".printf (stats.cached_prefix_tokens);
            if (stats.thermal_throttled && stats.status_message != null) {
                show_banner (stats.status_message);
            }
        }

        /**
         * One-Click Model Optimizer invoking sulimo-opt repack via GLib.Subprocess (zero shell).
         */
        private void run_model_optimizer () {
            if (_selected_model_path == null || _opt_cancellable != null) {
                return;
            }
            string? opt_bin = GLib.Environment.find_program_in_path ("sulimo-opt");
            if (opt_bin == null) {
                string? snap_dir = GLib.Environment.get_variable ("SNAP");
                if (snap_dir != null && snap_dir.length > 0) {
                    string snap_opt = GLib.Path.build_filename (snap_dir, "usr", "bin", "sulimo-opt");
                    if (GLib.FileUtils.test (snap_opt, GLib.FileTest.IS_EXECUTABLE)) {
                        opt_bin = snap_opt;
                    }
                }
            }
            if (opt_bin == null && GLib.FileUtils.test ("/app/bin/sulimo-opt", GLib.FileTest.IS_EXECUTABLE)) {
                opt_bin = "/app/bin/sulimo-opt";
            }
            if (opt_bin == null) {
                show_toast ("sulimo-opt binary not found in PATH.");
                return;
            }

            string parent_dir = GLib.Path.get_dirname (_selected_model_path);
            string out_path;
            if (Posix.access (parent_dir, Posix.W_OK) == 0) {
                out_path = _selected_model_path + ".repacked.gguf";
            } else {
                string local_models = GLib.Path.build_filename (GLib.Environment.get_user_data_dir (), "sulimo", "models");
                GLib.DirUtils.create_with_parents (local_models, 0755);
                out_path = GLib.Path.build_filename (local_models, GLib.Path.get_basename (_selected_model_path) + ".repacked.gguf");
            }
            string[] argv = { opt_bin, "repack", _selected_model_path, out_path, null };
            try {
                var sub = new GLib.Subprocess.newv (
                    argv,
                    GLib.SubprocessFlags.STDOUT_PIPE | GLib.SubprocessFlags.STDERR_PIPE
                );
                _opt_cancellable = new GLib.Cancellable ();
                _opt_cancellable.cancelled.connect (() => {
                    sub.force_exit ();
                });
                _optimize_btn.sensitive = false;
                _opt_cancel_btn.visible = true;

                sub.communicate_utf8_async.begin (null, _opt_cancellable, (obj, res) => {
                    _optimize_btn.sensitive = true;
                    _opt_cancel_btn.visible = false;
                    _opt_cancellable = null;
                    try {
                        string stdout_str;
                        string stderr_str;
                        sub.communicate_utf8_async.end (res, out stdout_str, out stderr_str);
                        if (sub.get_successful ()) {
                            show_toast ("Repack complete: %s".printf (GLib.Path.get_basename (out_path)));
                            add_model_row (out_path);
                        } else {
                            show_banner ("sulimo-opt repack failed: %s".printf (stderr_str.strip ()));
                        }
                    } catch (GLib.Error e) {
                        if (e is GLib.IOError.CANCELLED) {
                            show_toast ("Model optimization cancelled.");
                        } else {
                            show_banner ("sulimo-opt error: %s".printf (e.message));
                        }
                    }
                });
            } catch (GLib.Error e) {
                _optimize_btn.sensitive = true;
                _opt_cancel_btn.visible = false;
                _opt_cancellable = null;
                show_banner ("Failed to launch sulimo-opt: %s".printf (e.message));
            }
        }

        private void on_rollback_prefix () {
            var provider = _provider_mgr.active_provider as SulimoBaseProvider;
            if (provider != null && provider.is_loaded) {
                int32[] empty_prefix = {};
                uint32 kept = provider.rollback_prefix (empty_prefix);
                refresh_hud_stats ();
                show_toast ("Prefix KV-Cache rolled back (%u tokens kept).".printf (kept));
            } else {
                show_toast ("Prefix KV-Cache rollback is available on in-process Sulimo engines.");
            }
        }

        private void on_clear_kv_cache () {
            var provider = _provider_mgr.active_provider as SulimoBaseProvider;
            if (provider != null && provider.is_loaded) {
                provider.clear_kv_cache ();
                refresh_hud_stats ();
                show_toast ("Prefix KV-Cache cleared.");
            }
        }

        private void show_preferences_dialog () {
            var prefs = new Adw.PreferencesDialog ();
            prefs.title = "Preferences";

            var page = new Adw.PreferencesPage ();
            page.title = "Inference";
            page.icon_name = "applications-system-symbolic";

            /* Escape & as &amp; in Adw.PreferencesGroup titles! */
            var engine_group = new Adw.PreferencesGroup ();
            engine_group.title = "Engine &amp; Memory";
            engine_group.description = "Deterministic lifecycle and DDR4 bandwidth discipline";

            var idle_row = new Adw.SpinRow.with_range (0, 3600, 30);
            idle_row.title = "Idle Unload Timeout (seconds)";
            idle_row.subtitle = "0 disables automatic unload";
            idle_row.value = (double) _provider_mgr.idle_timeout_seconds;
            idle_row.notify["value"].connect (() => {
                _provider_mgr.idle_timeout_seconds = (uint) idle_row.value;
            });
            engine_group.add (idle_row);
            page.add (engine_group);

            var sampler_group = new Adw.PreferencesGroup ();
            sampler_group.title = "Sampling &amp; Telemetry";

            var temp_row = new Adw.SpinRow.with_range (0.0, 2.0, 0.05);
            temp_row.title = "Temperature";
            temp_row.digits = 2;
            temp_row.value = (double) _temperature;
            temp_row.notify["value"].connect (() => {
                _temperature = (float) temp_row.value;
            });
            sampler_group.add (temp_row);

            var topp_row = new Adw.SpinRow.with_range (0.1, 1.0, 0.05);
            topp_row.title = "Top-P";
            topp_row.digits = 2;
            topp_row.value = (double) _top_p;
            topp_row.notify["value"].connect (() => {
                _top_p = (float) topp_row.value;
            });
            sampler_group.add (topp_row);

            var topk_row = new Adw.SpinRow.with_range (0, 200, 1);
            topk_row.title = "Top-K";
            topk_row.subtitle = "0 disables Top-K filtering";
            topk_row.digits = 0;
            topk_row.value = (double) _top_k;
            topk_row.notify["value"].connect (() => {
                _top_k = (int) topk_row.value;
            });
            sampler_group.add (topk_row);

            var minp_row = new Adw.SpinRow.with_range (0.0, 1.0, 0.01);
            minp_row.title = "Min-P";
            minp_row.digits = 2;
            minp_row.value = (double) _min_p;
            minp_row.notify["value"].connect (() => {
                _min_p = (float) minp_row.value;
            });
            sampler_group.add (minp_row);

            var rep_row = new Adw.SpinRow.with_range (1.0, 2.0, 0.05);
            rep_row.title = "Repeat Penalty";
            rep_row.digits = 2;
            rep_row.value = (double) _repeat_penalty;
            rep_row.notify["value"].connect (() => {
                _repeat_penalty = (float) rep_row.value;
            });
            sampler_group.add (rep_row);

            var seed_row = new Adw.SpinRow.with_range (0, 999999999, 1);
            seed_row.title = "RNG Seed";
            seed_row.digits = 0;
            seed_row.value = (double) _seed;
            seed_row.notify["value"].connect (() => {
                _seed = (uint64) seed_row.value;
            });
            sampler_group.add (seed_row);

            page.add (sampler_group);
            prefs.add (page);
            prefs.present (this);
        }

        private void show_shortcuts_dialog () {
            var dialog = new Adw.ShortcutsDialog ();

            var general = new Adw.ShortcutsSection ("General");
            general.add (new Adw.ShortcutsItem ("Open GGUF Model", "<Control>o"));
            general.add (new Adw.ShortcutsItem ("Clear Output", "<Control>l"));
            general.add (new Adw.ShortcutsItem ("Preferences", "<Control>comma"));
            general.add (new Adw.ShortcutsItem ("Keyboard Shortcuts", "<Control>question"));
            dialog.add (general);

            dialog.present (this);
        }

        private void show_banner (string message) {
            _alert_banner.title = message;
            _alert_banner.revealed = true;
        }

        private void show_toast (string message) {
            var toast = new Adw.Toast (message);
            toast.timeout = 3;
            _toast_overlay.add_toast (toast);
        }
    }
}
