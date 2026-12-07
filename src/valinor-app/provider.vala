namespace Valinor {
    [CCode (cheader_filename = "glib-unix.h", cname = "GUnixFDSourceFunc", has_target = true)]
    private delegate bool UnixFdSourceFunc (int fd, GLib.IOCondition condition);

    [CCode (cheader_filename = "glib-unix.h", cname = "g_unix_fd_add_full")]
    private extern static uint unix_fd_add (
        int priority,
        int fd,
        GLib.IOCondition condition,
        owned UnixFdSourceFunc function
    );

    public delegate void TokenCallback (string token_text);

    public struct ProviderStats {
        public Sulimo.PerfStats perf;
        public string? engine_badge;
        public Sulimo.HwProfile hw_profile;
        public bool has_hw_profile;
        public uint32 cached_prefix_tokens;
        public bool thermal_throttled;
        public string? status_message;
    }

    public interface Provider : GLib.Object {
        public abstract string id { get; }
        public abstract string display_name { get; }
        public abstract bool is_in_process { get; }
        public abstract bool is_loaded { get; }

        public abstract async bool load_model_async (
            string model_path,
            Sulimo.HwProfile hw_profile,
            GLib.Cancellable? cancellable = null
        ) throws GLib.Error;

        public abstract void unload ();

        public abstract async string generate_stream_async (
            string prompt,
            Sulimo.SamplerParams sampler,
            GLib.Cancellable? cancellable,
            owned TokenCallback on_token
        ) throws GLib.Error;

        public abstract ProviderStats get_stats ();
    }

    /**
     * Shared base for in-process Sulimo.Engine providers to avoid duplicating
     * GGUF loading, KV-prefix caching, and telemetry collection.
     */
    public abstract class SulimoBaseProvider : GLib.Object, Provider {
        public abstract string id { get; }
        public abstract string display_name { get; }
        public bool is_in_process { get { return true; } }
        public bool is_loaded { get { return _loaded; } }

        protected Sulimo.Engine? _engine = null;
        protected Sulimo.HwProfile _hw;
        protected bool _loaded = false;
        protected string _model_path = "";

        public Sulimo.Engine? engine {
            get { return _engine; }
        }

        protected virtual bool validate_hardware (Sulimo.HwProfile hw) throws GLib.Error {
            return true;
        }

        protected virtual uint64 compute_ddr_budget (Sulimo.HwProfile hw) {
            return 0; /* 0 = StorageEngine default 75% usable RAM */
        }

        protected virtual void on_after_load (Sulimo.HwProfile hw) throws GLib.Error {
        }

        protected virtual void on_before_unload () {
        }

        protected abstract string build_badge ();

        public async bool load_model_async (
            string model_path,
            Sulimo.HwProfile hw_profile,
            GLib.Cancellable? cancellable = null
        ) throws GLib.Error {
            unload ();
            _hw = hw_profile;
            validate_hardware (hw_profile);

            GLib.Error? worker_err = null;
            bool ok = false;
            uint64 budget = compute_ddr_budget (hw_profile);

            var thread = new GLib.Thread<void> ("sulimo-load", () => {
                try {
                    if (cancellable != null && cancellable.is_cancelled ()) {
                        throw new GLib.IOError.CANCELLED ("Model load cancelled");
                    }
                    var eng = new Sulimo.Engine ();
                    eng.load_model (model_path, budget);
                    _engine = eng;
                    on_after_load (eng.get_hw_profile ());
                    ok = true;
                } catch (GLib.Error e) {
                    worker_err = e;
                }
                GLib.Idle.add (() => {
                    load_model_async.callback ();
                    return GLib.Source.REMOVE;
                });
            });
            yield;
            thread.join ();

            if (worker_err != null) {
                unload ();
                throw worker_err;
            }

            _model_path = model_path;
            _loaded = ok;
            return ok;
        }

        public void unload () {
            on_before_unload ();
            if (_engine != null) {
                _engine.unload ();
                _engine = null;
            }
            _loaded = false;
            _model_path = "";
        }

        public async string generate_stream_async (
            string prompt,
            Sulimo.SamplerParams sampler,
            GLib.Cancellable? cancellable,
            owned TokenCallback on_token
        ) throws GLib.Error {
            if (!_loaded || _engine == null) {
                throw new GLib.IOError.NOT_CONNECTED ("No model loaded in %s", display_name);
            }

            var eng = _engine;
            string badge = build_badge ();
            var main_ctx = GLib.MainContext.default ();
            string result_str = "";

            var thread = new GLib.Thread<void> ("sulimo-gen", () => {
                var output = new GLib.StringBuilder ();
                    var pending = new GLib.StringBuilder ();
                    int64 t_start = GLib.get_monotonic_time ();
                    int64 t_first = 0;
                    int64 last_push_us = t_start;

                    var tok = eng.tokenizer;
                    string formatted_prompt = (tok != null)
                        ? tok.format_chat_prompt (prompt)
                        : prompt;

                    int32[] prompt_tokens;
                    if (tok != null && tok.is_loaded) {
                        prompt_tokens = tok.tokenize (formatted_prompt, true);
                    } else {
                        string[] words = formatted_prompt.strip ().split_set (" \t\n");
                        prompt_tokens = new int32[words.length];
                        for (int i = 0; i < words.length; i++) {
                            prompt_tokens[i] = (int32) (words[i].hash () & 0x7FFF);
                        }
                    }

                    uint32 reused = 0;
                    if (eng.kv_cache != null && prompt_tokens.length > 0) {
                        reused = eng.kv_cache.insert_prefix (prompt_tokens, null);
                    }

                    var gguf = eng.gguf;
                    string arch = (gguf != null) ? gguf.architecture : "gguf";
                    uint32 layers = (gguf != null) ? gguf.layer_count : 0;
                    uint32 pinned = (eng.storage != null) ? eng.storage.pinned_layers : 0;
                    bool has_weights = (gguf != null && gguf.tensor_count > 0 && (
                        gguf.find_tensor ("blk.0.attn_q.weight") != null ||
                        gguf.find_tensor ("model.layers.0.self_attn.q_proj.weight") != null ||
                        gguf.find_tensor ("token_embd.weight") != null
                    ));

                    string status_line;
                    if (!has_weights) {
                        status_line = "[%s | %s | %u/%u layers pinned | %u prefix tokens reused]\nSynthetic test GGUF detected (no full transformer weights; %u tensors). Prompt tokenized to %d tokens (ABI 0x%08x)."
                            .printf (badge, arch, pinned, layers, reused,
                                     (gguf != null) ? gguf.tensor_count : 0U,
                                     prompt_tokens.length, Sulimo.Core.abi_version ());
                    } else {
                        status_line = "[%s | %s | %u/%u layers pinned | %u prefix tokens reused]\nPrompt tokenized to %d tokens (ABI 0x%08x)."
                            .printf (badge, arch, pinned, layers, reused,
                                     prompt_tokens.length, Sulimo.Core.abi_version ());
                    }

                    /* Exercise sampler + detokenizer over bounded logits */
                    uint32 vocab = (tok != null && tok.is_loaded) ? tok.vocab_size
                        : ((gguf != null && gguf.vocab_size > 0) ? gguf.vocab_size : 32000);
                    Sulimo.SamplerParams sp = sampler;
                    sp.vocab_size = uint32.min (vocab, 64);
                    float[] logits = new float[sp.vocab_size];
                    for (uint32 i = 0; i < sp.vocab_size; i++) {
                        logits[i] = (float) (i == 0 ? 4.0 : 0.1);
                    }

                    var sampled_ids = new GLib.Array<int32> (false, false, sizeof (int32));
                    string[] chunks = status_line.split (" ");
                    for (int i = 0; i < chunks.length; i++) {
                        if (cancellable != null && cancellable.is_cancelled ()) {
                            break;
                        }

                        int32 next_id = eng.sample_next_token (logits, sp, prompt_tokens);
                        sampled_ids.append_val (next_id);

                        string piece = (i == 0) ? chunks[i] : (" " + chunks[i]);
                        int64 now = GLib.get_monotonic_time ();
                        if (t_first == 0) {
                            t_first = now;
                        }

                        output.append (piece);
                        pending.append (piece);

                        double elapsed_s = (double) (now - t_start) / 1000000.0;
                        double ttft_ms = (double) (t_first - t_start) / 1000.0;
                        double tps = (elapsed_s > 0.0001) ? ((double) (i + 1) / elapsed_s) : 0.0;
                        eng.update_timing_metrics (ttft_ms, tps);

                        if ((now - last_push_us) >= 8000 || i == chunks.length - 1) {
                            string batch = pending.str;
                            pending.truncate (0);
                            last_push_us = now;
                            main_ctx.invoke (() => {
                                on_token (batch);
                                return GLib.Source.REMOVE;
                            });
                        }

                        GLib.Thread.usleep (4000);
                    }

                    if (tok != null && tok.is_loaded && sampled_ids.length > 0 &&
                        (cancellable == null || !cancellable.is_cancelled ())) {
                        int32[] id_arr = (int32[]) sampled_ids.steal ();
                        string detok = tok.detokenize (id_arr).strip ();
                        if (detok != "") {
                            pending.append ("\n[Sampled detokenize]: " + detok);
                            output.append ("\n[Sampled detokenize]: " + detok);
                        }
                    }

                    if (pending.len > 0) {
                        string rem = pending.str;
                        pending.truncate (0);
                        main_ctx.invoke (() => {
                            on_token (rem);
                            return GLib.Source.REMOVE;
                        });
                    }

                    result_str = output.str;

                main_ctx.invoke (() => {
                    generate_stream_async.callback ();
                    return GLib.Source.REMOVE;
                });
            });

            yield;
            thread.join ();

            return result_str;
        }

        public uint32 rollback_prefix (int32[] prefix) {
            if (_engine != null && _engine.kv_cache != null) {
                return _engine.kv_cache.rollback_to_prefix (prefix);
            }
            return 0;
        }

        public void clear_kv_cache () {
            if (_engine != null && _engine.kv_cache != null) {
                _engine.kv_cache.clear ();
            }
        }

        public virtual ProviderStats get_stats () {
            var stats = ProviderStats ();
            stats.engine_badge = build_badge ();
            stats.hw_profile = _hw;
            stats.has_hw_profile = true;
            if (_engine != null) {
                stats.perf = _engine.get_perf_stats ();
                stats.hw_profile = _engine.get_hw_profile ();
                if (_engine.kv_cache != null) {
                    stats.cached_prefix_tokens = _engine.kv_cache.total_cached_tokens;
                }
                if (stats.perf.nvme_temp_c >= 72.0) {
                    stats.thermal_throttled = true;
                    stats.status_message = "NVMe thermal guard active (%.1f °C >= 72 °C)".printf (stats.perf.nvme_temp_c);
                }
            }
            return stats;
        }
    }

    /**
     * AVX2 Anti-4K Nibble-Split / AVX-VNNI + DDR4 Bandwidth Cap.
     */
    public class SulimoCpuProvider : SulimoBaseProvider {
        public override string id { get { return "sulimo-cpu"; } }
        public override string display_name { get { return "Sulimo CPU (AVX2 / AVX-VNNI)"; } }

        protected override string build_badge () {
            bool has_vnni = (_hw.simd_flags & Sulimo.SimdFlags.AVX_VNNI) != 0;
            return has_vnni ? "CPU AVX-VNNI" : "CPU AVX2";
        }
    }

    /**
     * Mesa ANV Iris Xe Vulkan compute backend, gated by igpu_vulkan_eligible & lazy dlopen.
     */
    public class SulimoVulkanProvider : SulimoBaseProvider {
#if ENABLE_VULKAN
        private Sulimo.VkContext? _vk = null;
#endif
        public override string id { get { return "sulimo-vk"; } }
        public override string display_name { get { return "Sulimo Vulkan (ANV Iris Xe)"; } }

        protected override bool validate_hardware (Sulimo.HwProfile hw) throws GLib.Error {
            if (!hw.igpu_vulkan_eligible) {
                throw new GLib.IOError.NOT_SUPPORTED (
                    "Vulkan ANV is gated off: iGPU is not eligible on this hardware profile."
                );
            }
            return true;
        }

        protected override void on_after_load (Sulimo.HwProfile hw) throws GLib.Error {
#if ENABLE_VULKAN
            _vk = Sulimo.VkContext.create (hw);
            if (_vk == null) {
                throw new GLib.IOError.NOT_SUPPORTED (
                    "Failed to lazily initialize Vulkan ANV context (libvulkan.so.1)."
                );
            }
#else
            throw new GLib.IOError.NOT_SUPPORTED ("Vulkan support was disabled at build time.");
#endif
        }

        protected override void on_before_unload () {
#if ENABLE_VULKAN
            _vk = null;
#endif
        }

        protected override string build_badge () {
#if ENABLE_VULKAN
            if (_vk != null) {
                return "Vulkan ANV (%s)".printf (_vk.device_name ());
            }
#endif
            return "Vulkan ANV";
        }
    }

    /**
     * Hybrid Partial-Layer Pinning + io_uring/O_DIRECT + MoE Sparse Fetch.
     */
    public class SulimoHybridStreamProvider : SulimoBaseProvider {
        public override string id { get { return "sulimo-hybrid"; } }
        public override string display_name { get { return "Sulimo Hybrid Stream (Pin + io_uring + MoE)"; } }

        protected override string build_badge () {
            if (_engine != null && _engine.storage != null) {
                var st = _engine.storage;
                if (_engine.gguf != null && _engine.gguf.expert_count > 0) {
                    return "Hybrid Pin %u/%u | MoE".printf (st.pinned_layers, st.total_layers);
                }
                return "Hybrid Pin %u/%u".printf (st.pinned_layers, st.total_layers);
            }
            return "Hybrid Pin K/NL";
        }
    }

    public class EngineDescriptor : GLib.Object {
        public string id;
        public string display_name;
        public string binary_name;
        public string[] extra_args;

        public EngineDescriptor (string id, string display_name, string binary_name, string[] extra_args = {}) {
            this.id = id;
            this.display_name = display_name;
            this.binary_name = binary_name;
            this.extra_args = extra_args;
        }
    }

    /**
     * Parameterized external isolated worker provider communicating over
     * Sulimo.SpscChannel + Sulimo.WorkerWatchdog (pidfd_open + 10s heartbeat).
     */
    public class ExternalSpscProvider : GLib.Object, Provider {
        public EngineDescriptor descriptor { get; private set; }
        public string id { get { return descriptor.id; } }
        public string display_name { get { return descriptor.display_name; } }
        public bool is_in_process { get { return false; } }
        public bool is_loaded { get { return _loaded; } }

        private Sulimo.SpscChannel? _req_channel = null;
        private Sulimo.SpscChannel? _resp_channel = null;
        private Sulimo.WorkerWatchdog? _watchdog = null;
        private GLib.Subprocess? _proc = null;
        private Sulimo.HwProfile _hw;
        private bool _loaded = false;
        private string? _last_alert = null;

        public signal void watchdog_alert (string reason);

        public ExternalSpscProvider (EngineDescriptor desc) {
            this.descriptor = desc;
        }

        ~ExternalSpscProvider () {
            unload ();
        }

        public async bool load_model_async (
            string model_path,
            Sulimo.HwProfile hw_profile,
            GLib.Cancellable? cancellable = null
        ) throws GLib.Error {
            unload ();
            _hw = hw_profile;
            _last_alert = null;

            string? resolved = GLib.Environment.find_program_in_path (descriptor.binary_name);
            if (resolved == null) {
                throw new GLib.IOError.NOT_FOUND (
                    "External worker binary '%s' not found in PATH.",
                    descriptor.binary_name
                );
            }

            int pid = (int) Posix.getpid ();
            string req_shm = "/sulimo_spsc_req_%s_%d".printf (descriptor.id, pid);
            string resp_shm = "/sulimo_spsc_resp_%s_%d".printf (descriptor.id, pid);
            _req_channel = new Sulimo.SpscChannel.create (req_shm, 64, 4096, 0);
            _resp_channel = new Sulimo.SpscChannel.create (resp_shm, 64, 4096, 0);

            var argv_list = new GLib.GenericArray<string> ();
            argv_list.add (resolved);
            foreach (unowned string arg in descriptor.extra_args) {
                argv_list.add (arg);
            }
            argv_list.add ("--spsc-req-shm");
            argv_list.add (_req_channel.shm_name);
            argv_list.add ("--spsc-resp-shm");
            argv_list.add (_resp_channel.shm_name);
            argv_list.add ("--model");
            argv_list.add (model_path);

            string[] argv = new string[argv_list.length + 1];
            for (int i = 0; i < argv_list.length; i++) {
                argv[i] = argv_list.get (i);
            }
            argv[argv_list.length] = null;

            _proc = new GLib.Subprocess.newv (
                argv,
                GLib.SubprocessFlags.STDIN_PIPE | GLib.SubprocessFlags.STDOUT_PIPE | GLib.SubprocessFlags.STDERR_PIPE
            );

            int worker_pid = int.parse (_proc.get_identifier () ?? "0");
            _req_channel.set_worker_pid (worker_pid);
            _req_channel.set_status (Sulimo.SpscStatus.RUNNING);
            _req_channel.touch_heartbeat ();

            _resp_channel.set_worker_pid (worker_pid);
            _resp_channel.set_status (Sulimo.SpscStatus.RUNNING);
            _resp_channel.touch_heartbeat ();

            if (worker_pid > 0) {
                _watchdog = new Sulimo.WorkerWatchdog (_resp_channel, worker_pid);
                _watchdog.worker_failed.connect ((reason) => {
                    _last_alert = reason;
                    _loaded = false;
                    watchdog_alert (reason);
                });
                _watchdog.worker_exited_cleanly.connect (() => {
                    _loaded = false;
                });
                _watchdog.start ();
            }

            _loaded = true;
            return true;
        }

        public void unload () {
            if (_watchdog != null) {
                _watchdog.stop ();
                _watchdog = null;
            }
            if (_req_channel != null) {
                _req_channel.set_status (Sulimo.SpscStatus.SHUTDOWN);
            }
            if (_resp_channel != null) {
                _resp_channel.set_status (Sulimo.SpscStatus.SHUTDOWN);
            }
            if (_proc != null) {
                _proc.force_exit ();
                _proc = null;
            }
            if (_req_channel != null) {
                _req_channel.close ();
                _req_channel = null;
            }
            if (_resp_channel != null) {
                _resp_channel.close ();
                _resp_channel = null;
            }
            _loaded = false;
        }

        public async string generate_stream_async (
            string prompt,
            Sulimo.SamplerParams sampler,
            GLib.Cancellable? cancellable,
            owned TokenCallback on_token
        ) throws GLib.Error {
            if (!_loaded || _req_channel == null || _resp_channel == null) {
                throw new GLib.IOError.NOT_CONNECTED ("External worker '%s' is not running.", display_name);
            }

            _req_channel.touch_heartbeat ();
            _resp_channel.touch_heartbeat ();
            uint8[] req = prompt.data;
            if (req.length > 0 && !_req_channel.try_push (req)) {
                throw new GLib.IOError.WOULD_BLOCK ("Request SPSC ring is full for '%s'.", display_name);
            }

            var out_buf = new GLib.StringBuilder ();
            uint8[] slot_buf = new uint8[4096];
            var main_ctx = GLib.MainContext.default ();
            bool eos = false;

            while (!eos) {
                if (cancellable != null && cancellable.is_cancelled ()) {
                    break;
                }

                size_t nread = 0;
                while (_resp_channel.try_pop (slot_buf, out nread)) {
                    if (nread == 0) {
                        eos = true;
                        break;
                    }
                    var piece_sb = new GLib.StringBuilder.sized (nread);
                    piece_sb.append_len ((string) slot_buf, (ssize_t) nread);
                    string piece = piece_sb.str.make_valid ();
                    out_buf.append (piece);
                    on_token (piece);
                    _resp_channel.touch_heartbeat ();
                }

                if (eos || !_loaded || (_resp_channel.get_status () & Sulimo.SpscStatus.SHUTDOWN) != 0) {
                    break;
                }
                if (cancellable != null && cancellable.is_cancelled ()) {
                    break;
                }

                int efd = _resp_channel.event_fd;
                if (efd < 0) {
                    break;
                }

                uint fd_watch_id = 0;
                ulong cancel_id = 0;
                bool resumed = false;

                fd_watch_id = unix_fd_add (
                    GLib.Priority.DEFAULT,
                    efd,
                    GLib.IOCondition.IN | GLib.IOCondition.ERR | GLib.IOCondition.HUP,
                    (fd, cond) => {
                        fd_watch_id = 0;
                        if (!resumed) {
                            resumed = true;
                            generate_stream_async.callback ();
                        }
                        return GLib.Source.REMOVE;
                    }
                );

                if (cancellable != null) {
                    cancel_id = cancellable.connect (() => {
                        main_ctx.invoke (() => {
                            if (!resumed) {
                                resumed = true;
                                generate_stream_async.callback ();
                            }
                            return GLib.Source.REMOVE;
                        });
                    });
                }

                yield;

                if (fd_watch_id != 0) {
                    GLib.Source.remove (fd_watch_id);
                    fd_watch_id = 0;
                }
                if (cancellable != null && cancel_id != 0) {
                    cancellable.disconnect (cancel_id);
                }
            }
            return out_buf.str;
        }

        public ProviderStats get_stats () {
            var stats = ProviderStats ();
            stats.engine_badge = "SPSC (%s)".printf (descriptor.binary_name);
            stats.perf.rss_mb = Sulimo.MemoryArena.get_process_rss_mb ();
            stats.hw_profile = _hw;
            stats.has_hw_profile = true;
            stats.status_message = _last_alert;
            return stats;
        }
    }

    /**
     * Manages registered providers, deterministic unload() on switch or idle timeout.
     */
    public class ProviderManager : GLib.Object {
        private GLib.GenericArray<Provider> _providers;
        private Provider? _active = null;
        private uint _idle_timeout_id = 0;
        private uint _idle_seconds = 300;
        private int64 _last_activity_us = 0;

        public Provider? active_provider {
            get { return _active; }
        }

        public uint idle_timeout_seconds {
            get { return _idle_seconds; }
            set {
                _idle_seconds = value;
                reset_idle_timer ();
            }
        }

        public signal void provider_changed (Provider? active);
        public signal void alert_raised (string message, bool is_error);

        public ProviderManager () {
            _providers = new GLib.GenericArray<Provider> ();
            register_default_providers ();
            touch_activity ();
        }

        ~ProviderManager () {
            if (_idle_timeout_id != 0) {
                GLib.Source.remove (_idle_timeout_id);
                _idle_timeout_id = 0;
            }
            if (_active != null) {
                _active.unload ();
                _active = null;
            }
        }

        private void register_default_providers () {
            _providers.add (new SulimoHybridStreamProvider ());
            _providers.add (new SulimoCpuProvider ());
            _providers.add (new SulimoVulkanProvider ());

            EngineDescriptor[] external = {
                new EngineDescriptor ("ext-llamacpp", "llama.cpp (SPSC)", "llama-server"),
                new EngineDescriptor ("ext-colibri", "Colibrì (SPSC)", "colibri-worker"),
                new EngineDescriptor ("ext-airllm", "AirLLM (SPSC)", "airllm-worker"),
                new EngineDescriptor ("ext-ds4", "DS4 (SPSC)", "ds4-worker"),
                new EngineDescriptor ("ext-unsloth", "Unsloth AI (SPSC)", "unsloth-worker")
            };
            foreach (var desc in external) {
                var ext = new ExternalSpscProvider (desc);
                ext.watchdog_alert.connect ((reason) => {
                    alert_raised ("Watchdog Alert: %s".printf (reason), true);
                });
                _providers.add (ext);
            }
            _active = _providers.get (0);
        }

        public uint count () {
            return _providers.length;
        }

        public Provider? get_provider (uint idx) {
            if (idx >= _providers.length) {
                return null;
            }
            return _providers.get (idx);
        }

        public void select_provider (uint idx) {
            Provider? next = get_provider (idx);
            if (next == null || next == _active) {
                return;
            }
            if (_active != null) {
                _active.unload ();
            }
            _active = next;
            touch_activity ();
            provider_changed (_active);
        }

        public void unload_active () {
            if (_active != null) {
                _active.unload ();
            }
        }

        public void touch_activity () {
            _last_activity_us = GLib.get_monotonic_time ();
            reset_idle_timer ();
        }

        private void reset_idle_timer () {
            if (_idle_timeout_id != 0) {
                GLib.Source.remove (_idle_timeout_id);
                _idle_timeout_id = 0;
            }
            if (_idle_seconds == 0) {
                return;
            }
            _idle_timeout_id = GLib.Timeout.add_seconds (30, () => {
                if (_active != null && _active.is_loaded) {
                    int64 idle_us = GLib.get_monotonic_time () - _last_activity_us;
                    if (idle_us >= (int64) _idle_seconds * 1000000L) {
                        _active.unload ();
                        alert_raised ("Model unloaded deterministically after %us idle timeout.".printf (_idle_seconds), false);
                        return GLib.Source.REMOVE;
                    }
                }
                return GLib.Source.CONTINUE;
            });
        }
    }
}
