namespace Sulimo {
    [CCode (cheader_filename = "sulimo-core.h")]
    namespace Core {
        public static uint32 abi_version () {
            return Sulimo.abi_get_version ();
        }
    }

    /**
     * BPE Tokenizer populated from GGUF tokenizer.ggml.* metadata.
     */
    public class BpeTokenizer : GLib.Object {
        private string[] _tokens = {};
        private string[] _merges = {};
        private GLib.HashTable<string, int32> _token_to_id;
        private GLib.HashTable<string, uint32> _merge_ranks;
        private bool _uses_sp_space = false;
        private bool _uses_gpt2_space = false;

        public uint32 vocab_size { get; private set; default = 0; }
        public uint32 bos_token_id { get; private set; default = 0; }
        public uint32 eos_token_id { get; private set; default = 0; }
        public string chat_template { get; private set; default = ""; }
        public bool is_loaded {
            get { return _tokens.length > 0; }
        }

        public BpeTokenizer () {
            _token_to_id = new GLib.HashTable<string, int32> (GLib.str_hash, GLib.str_equal);
            _merge_ranks = new GLib.HashTable<string, uint32> (GLib.str_hash, GLib.str_equal);
        }

        public BpeTokenizer.from_gguf (GgufReader gguf) {
            this ();
            load_from_gguf (gguf);
        }

        public void load_from_gguf (GgufReader gguf) {
            _token_to_id.remove_all ();
            _merge_ranks.remove_all ();

            _tokens = gguf.tokens;
            _merges = gguf.merges;
            vocab_size = (uint32) _tokens.length;
            bos_token_id = gguf.bos_token_id;
            eos_token_id = gguf.eos_token_id;
            chat_template = gguf.chat_template;

            for (int32 i = 0; i < _tokens.length; i++) {
                if (_tokens[i] != null && !_token_to_id.contains (_tokens[i])) {
                    _token_to_id.insert (_tokens[i], i);
                }
            }
            for (uint32 i = 0; i < _merges.length; i++) {
                if (_merges[i] != null && !_merge_ranks.contains (_merges[i])) {
                    _merge_ranks.insert (_merges[i], i);
                }
            }

            _uses_sp_space = _token_to_id.contains ("\xe2\x96\x81"); /* U+2581 */
            _uses_gpt2_space = _token_to_id.contains ("\xc4\xa0");   /* U+0120 */
        }

        public int32[] tokenize (string text, bool add_bos = false) {
            var out_ids = new GLib.Array<int32> (false, false, sizeof (int32));
            if (add_bos && _tokens.length > 0) {
                int32 bos = (int32) bos_token_id;
                out_ids.append_val (bos);
            }
            if (_tokens.length == 0 || text.length == 0) {
                return (int32[]) out_ids.steal ();
            }

            string normalized = text;
            if (_uses_sp_space) {
                normalized = ("\xe2\x96\x81" + text).replace (" ", "\xe2\x96\x81");
            } else if (_uses_gpt2_space) {
                normalized = text.replace (" ", "\xc4\xa0");
            }

            var symbols = new GLib.GenericArray<string> ();
            int idx = 0;
            unichar ch;
            while (normalized.get_next_char (ref idx, out ch)) {
                string s = ch.to_string ();
                if (_token_to_id.contains (s)) {
                    symbols.add (s);
                } else {
                    uint8[] raw = s.data;
                    for (int b = 0; b < raw.length; b++) {
                        string hex = "<0x%02X>".printf (raw[b]);
                        symbols.add (_token_to_id.contains (hex) ? hex : s);
                    }
                }
            }

            /* Iteratively merge lowest-rank adjacent symbol pair */
            while (symbols.length >= 2) {
                uint32 best_rank = uint32.MAX;
                int best_pos = -1;
                for (int i = 0; i < (int) symbols.length - 1; i++) {
                    string pair = "%s %s".printf (symbols.get ((uint) i), symbols.get ((uint) (i + 1)));
                    if (_merge_ranks.contains (pair)) {
                        uint32 rank = _merge_ranks.lookup (pair);
                        if (rank < best_rank) {
                            best_rank = rank;
                            best_pos = i;
                        }
                    }
                }
                if (best_pos < 0) {
                    break;
                }
                string merged = symbols.get ((uint) best_pos) + symbols.get ((uint) (best_pos + 1));
                symbols.set ((uint) best_pos, merged);
                symbols.remove_index ((uint) (best_pos + 1));
            }

            for (uint i = 0; i < symbols.length; i++) {
                string sym = symbols.get (i);
                if (_token_to_id.contains (sym)) {
                    int32 tid = _token_to_id.lookup (sym);
                    out_ids.append_val (tid);
                } else {
                    /* Fallback: greedy longest-prefix / byte match */
                    uint8[] raw = sym.data;
                    for (int b = 0; b < raw.length; b++) {
                        string hex = "<0x%02X>".printf (raw[b]);
                        if (_token_to_id.contains (hex)) {
                            int32 tid = _token_to_id.lookup (hex);
                            out_ids.append_val (tid);
                        }
                    }
                }
            }

            return (int32[]) out_ids.steal ();
        }

        public string detokenize (int32[] token_ids) {
            var sb = new GLib.StringBuilder ();
            var byte_buf = new GLib.ByteArray ();

            for (int i = 0; i < token_ids.length; i++) {
                int32 tid = token_ids[i];
                if (tid < 0 || tid >= _tokens.length) {
                    continue;
                }
                if ((uint32) tid == bos_token_id || (uint32) tid == eos_token_id) {
                    continue;
                }
                string piece = _tokens[tid];
                if (piece.length == 6 && piece.has_prefix ("<0x") && piece.has_suffix (">")) {
                    uint64 val = 0;
                    if (uint64.try_parse (piece.substring (3, 2), out val, null, 16)) {
                        uint8 b = (uint8) val;
                        byte_buf.append ({ b });
                        continue;
                    }
                }
                if (byte_buf.len > 0) {
                    uint8 zero = 0;
                    byte_buf.append ({ zero });
                    sb.append ((string) byte_buf.data);
                    byte_buf.set_size (0);
                }
                sb.append (piece.replace ("\xe2\x96\x81", " ").replace ("\xc4\xa0", " "));
            }

            if (byte_buf.len > 0) {
                uint8 zero = 0;
                byte_buf.append ({ zero });
                sb.append ((string) byte_buf.data);
            }
            return sb.str;
        }

        public string format_chat_prompt (string user_prompt, string? system_prompt = null) {
            string sys = (system_prompt != null && system_prompt != "")
                ? system_prompt
                : "You are a helpful AI assistant.";

            if (chat_template.contains ("<|start_header_id|>")) {
                return "<|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n".printf (
                    sys,
                    user_prompt
                );
            }
            if (chat_template.contains ("[INST]")) {
                return "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]".printf (sys, user_prompt);
            }
            /* Default ChatML format */
            return "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n".printf (
                sys,
                user_prompt
            );
        }
    }

    /**
     * High-level Sulimo Engine orchestrating HAL, StorageEngine, ComputePool,
     * PrefixKvCache, Sampler, and Performance Telemetry (Sulimo.PerfStats).
     */
    public class Engine : GLib.Object {
        private HwProfile _profile;
        private bool _initialized = false;
        private GgufReader? _gguf = null;
        private StorageEngine? _storage = null;
        private ComputePool? _pool = null;
        private PrefixKvCache? _kv_cache = null;
        private BpeTokenizer? _tokenizer = null;

        private double _ttft_ms = 0.0;
        private double _tok_per_sec = 0.0;
        private uint32 _active_moe_experts = 0;

        public HwProfile get_hw_profile () {
            return _profile;
        }

        public bool is_initialized {
            get { return _initialized; }
        }

        public StorageEngine? storage {
            get { return _storage; }
        }

        public ComputePool? compute_pool {
            get { return _pool; }
        }

        public PrefixKvCache? kv_cache {
            get { return _kv_cache; }
        }

        public GgufReader? gguf {
            get { return _gguf; }
        }

        public BpeTokenizer? tokenizer {
            get { return _tokenizer; }
        }

        public Engine () {
            _profile = HwProfile ();
        }

        ~Engine () {
            unload ();
        }

        public bool initialize (string? probe_path = null) {
            if (_initialized) {
                return true;
            }
            if (Sulimo.hal_probe (probe_path, out _profile) != 0) {
                return false;
            }
            _pool = new ComputePool (_profile);
            _storage = new StorageEngine (_profile);
            _kv_cache = new PrefixKvCache (KvQuantFormat.Q8_0, 4096);
            _initialized = true;
            return true;
        }

        public void load_model (string gguf_path, uint64 ddr_budget_override = 0) throws GLib.Error {
            if (!_initialized) {
                initialize (gguf_path);
            }

            var reader = new GgufReader ();
            reader.parse_file (gguf_path);
            _gguf = reader;
            _active_moe_experts = reader.active_expert_count;

            uint32 ctx_len = (reader.context_length > 0) ? reader.context_length : 4096U;
            ctx_len = uint32.max (512U, uint32.min (32768U, ctx_len));
            _kv_cache = new PrefixKvCache (KvQuantFormat.Q8_0, 4096U, ctx_len);
            _tokenizer = new BpeTokenizer.from_gguf (reader);

            if (_storage != null) {
                _storage.open_model (reader, ddr_budget_override);
            }
        }

        public int32 sample_next_token (
            float[] logits,
            SamplerParams params,
            int32[]? recent_tokens = null
        ) {
            SamplerParams p = params;
            return Sulimo.sample_logits (logits, &p, recent_tokens);
        }

        public void update_timing_metrics (double ttft_ms, double tok_per_sec) {
            _ttft_ms = ttft_ms;
            _tok_per_sec = tok_per_sec;
        }

        public PerfStats get_perf_stats () {
            PerfStats stats = PerfStats ();
            stats.ttft_ms = _ttft_ms;
            stats.tok_per_sec = _tok_per_sec;
            stats.rss_mb = MemoryArena.get_process_rss_mb ();

            int32 temp_mc = StorageC.read_nvme_temp_mc ();
            stats.nvme_temp_c = (temp_mc >= 0) ? ((double) temp_mc / 1000.0) : -1.0;
            stats.rapl_watts = (double) _profile.rapl_power_uw / 1000000.0;

            if (_storage != null) {
                stats.pinned_layers = _storage.pinned_layers;
                stats.total_layers = _storage.total_layers;
            }
            if (_gguf != null) {
                stats.active_moe_experts = _active_moe_experts;
                stats.total_moe_experts = _gguf.expert_count;
            }
            return stats;
        }

        public void unload () {
            if (_storage != null) {
                _storage.unload ();
                _storage = null;
            }
            if (_pool != null) {
                _pool.shutdown ();
                _pool = null;
            }
            if (_kv_cache != null) {
                _kv_cache.clear ();
                _kv_cache = null;
            }
            _tokenizer = null;
            _gguf = null;
            _initialized = false;
        }
    }
}
