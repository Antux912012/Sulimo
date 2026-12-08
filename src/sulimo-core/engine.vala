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
                normalized = text.replace (" ", "\xc4\xa0").replace ("\n", "\xc4\x8a");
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
                sb.append (piece.replace ("\xe2\x96\x81", " ").replace ("\xc4\xa0", " ").replace ("\xc4\x8a", "\n"));
            }

            if (byte_buf.len > 0) {
                uint8 zero = 0;
                byte_buf.append ({ zero });
                sb.append ((string) byte_buf.data);
            }
            return sb.str;
        }

        public bool is_stop_token (int32 tid) {
            if (tid < 0 || tid >= _tokens.length) {
                return false;
            }
            if ((uint32) tid == eos_token_id && eos_token_id != 0) {
                return true;
            }
            string s = _tokens[tid];
            return (s == "<|im_end|>" || s == "<|eot_id|>" || s == "<|endoftext|>" || s == "</s>");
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
        private InferCtx? _infer = null;
        private uint32 _infer_max_seq = 2048;
        private uint32 _infer_vocab_size = 0;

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

        public bool is_infer_ready {
            get { return _infer != null; }
        }

        public delegate void StreamPieceCallback (string piece);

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

            _infer = null;
            init_inference (reader);
        }

        private static InferTensor fill_infer_tensor (GgufTensorEntry? entry) {
            var t = InferTensor ();
            if (entry == null) {
                return t;
            }
            t.offset = entry.desc.offset;
            t.size_bytes = entry.desc.size_bytes;
            t.ggml_type = entry.raw_ggml_type;
            t.cols = (uint32) entry.desc.ne[0];
            t.rows = (entry.desc.ne[1] > 0) ? (uint32) entry.desc.ne[1] : 1U;
            t.n_slices = (entry.desc.ne[2] > 0) ? (uint32) entry.desc.ne[2] : 1U;
            return t;
        }

        private void init_inference (GgufReader reader) {
            unowned GgufTensorEntry? emb = reader.find_tensor ("token_embd.weight");
            if (emb == null || reader.layer_count == 0 || reader.embedding_length == 0 || reader.head_count == 0) {
                return;
            }

            var cfg = InferConfig ();
            string arch_lower = reader.architecture.down ();
            if (arch_lower == "lfm2moe") {
                cfg.arch_type = InferArch.LFM2MOE;
                cfg.rope_neox = 1;
            } else if (arch_lower == "lfm2") {
                cfg.arch_type = InferArch.LFM2;
                cfg.rope_neox = 1;
            } else {
                cfg.arch_type = InferArch.LLAMA;
                cfg.rope_neox = (arch_lower.contains ("qwen")) ? 1U : 0U;
            }

            cfg.n_layers = reader.layer_count;
            cfg.n_embd = reader.embedding_length;
            cfg.n_head = reader.head_count;
            cfg.head_dim = cfg.n_embd / cfg.n_head;
            cfg.n_kv_head = (reader.head_count_kv > 0) ? reader.head_count_kv : cfg.n_head;
            cfg.n_ff = reader.feed_forward_length;
            cfg.vocab_size = (reader.vocab_size > 0) ? reader.vocab_size : (uint32) emb.desc.ne[1];
            if (cfg.vocab_size == 0 && _tokenizer != null && _tokenizer.vocab_size > 0) {
                cfg.vocab_size = _tokenizer.vocab_size;
            }
            _infer_max_seq = (reader.context_length > 0 && reader.context_length < 2048U) ? reader.context_length : 2048U;
            cfg.max_seq_len = _infer_max_seq;
            cfg.shortconv_l_cache = 3;
            cfg.n_experts = reader.expert_count;
            cfg.n_experts_used = (reader.active_expert_count > 0) ? reader.active_expert_count : 4U;
            cfg.n_threads = (_profile.recommended_compute_threads > 0) ? _profile.recommended_compute_threads : 4U;
            cfg.anti4k_pad_bytes = reader.anti4k_pad_bytes;
            cfg.rms_eps = (reader.rms_norm_eps > 0.0f) ? reader.rms_norm_eps : 1e-5f;
            cfg.rope_freq_base = (reader.rope_freq_base > 0.0f) ? reader.rope_freq_base : ((cfg.arch_type != InferArch.LLAMA) ? 10000000.0f : 10000.0f);
            cfg.hw_profile = _profile;

            cfg.token_embd = fill_infer_tensor (emb);
            unowned GgufTensorEntry? onorm = reader.find_tensor ("output_norm.weight");
            if (onorm == null) {
                onorm = reader.find_tensor ("token_embd_norm.weight");
            }
            cfg.output_norm = fill_infer_tensor (onorm);
            cfg.output_proj = fill_infer_tensor (reader.find_tensor ("output.weight"));

            var layers = new InferLayerDesc[cfg.n_layers];
            for (uint32 l = 0; l < cfg.n_layers; l++) {
                var ld = InferLayerDesc ();
                ld.span_file_offset = (_storage != null) ? _storage.get_layer_file_offset ((int) l) : 0;

                ld.attn_norm = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_norm.weight".printf (l)));
                unowned GgufTensorEntry? sc_in = reader.find_tensor ("blk.%u.shortconv.in_proj.weight".printf (l));
                if (sc_in != null) {
                    ld.has_shortconv = 1;
                    ld.shortconv_in = fill_infer_tensor (sc_in);
                    ld.shortconv_conv = fill_infer_tensor (reader.find_tensor ("blk.%u.shortconv.conv.weight".printf (l)));
                    ld.shortconv_out = fill_infer_tensor (reader.find_tensor ("blk.%u.shortconv.out_proj.weight".printf (l)));
                } else {
                    ld.has_shortconv = 0;
                    unowned GgufTensorEntry? k_t = reader.find_tensor ("blk.%u.attn_k.weight".printf (l));
                    ld.attn_q = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_q.weight".printf (l)));
                    ld.attn_k = fill_infer_tensor (k_t);
                    ld.attn_v = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_v.weight".printf (l)));
                    ld.attn_q_norm = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_q_norm.weight".printf (l)));
                    ld.attn_k_norm = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_k_norm.weight".printf (l)));
                    ld.attn_output = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_output.weight".printf (l)));
                    ld.attn_q_bias = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_q.bias".printf (l)));
                    ld.attn_k_bias = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_k.bias".printf (l)));
                    ld.attn_v_bias = fill_infer_tensor (reader.find_tensor ("blk.%u.attn_v.bias".printf (l)));
                    if (k_t != null && cfg.head_dim > 0) {
                        ld.n_kv_head = (uint32) k_t.desc.ne[1] / cfg.head_dim;
                        if (cfg.n_kv_head == cfg.n_head && ld.n_kv_head > 0) {
                            cfg.n_kv_head = ld.n_kv_head;
                        }
                    } else {
                        ld.n_kv_head = cfg.n_kv_head;
                    }
                }

                ld.ffn_norm = fill_infer_tensor (reader.find_tensor ("blk.%u.ffn_norm.weight".printf (l)));
                unowned GgufTensorEntry? ginp = reader.find_tensor ("blk.%u.ffn_gate_inp.weight".printf (l));
                if (ginp != null) {
                    ld.is_moe = 1;
                    ld.ffn_gate_inp = fill_infer_tensor (ginp);
                    ld.exp_probs_b = fill_infer_tensor (reader.find_tensor ("blk.%u.exp_probs_b.bias".printf (l)));
                    unowned GgufTensorEntry? ge = reader.find_tensor ("blk.%u.ffn_gate_exps.weight".printf (l));
                    ld.ffn_gate_exps = fill_infer_tensor (ge);
                    ld.ffn_up_exps = fill_infer_tensor (reader.find_tensor ("blk.%u.ffn_up_exps.weight".printf (l)));
                    ld.ffn_down_exps = fill_infer_tensor (reader.find_tensor ("blk.%u.ffn_down_exps.weight".printf (l)));
                    if (ge != null && cfg.n_ff_exp == 0) {
                        cfg.n_ff_exp = (uint32) ge.desc.ne[1];
                    }
                    if (cfg.n_experts == 0 && ginp != null) {
                        cfg.n_experts = (uint32) ginp.desc.ne[1];
                    }
                } else {
                    ld.is_moe = 0;
                    unowned GgufTensorEntry? fg = reader.find_tensor ("blk.%u.ffn_gate.weight".printf (l));
                    ld.ffn_gate = fill_infer_tensor (fg);
                    ld.ffn_up = fill_infer_tensor (reader.find_tensor ("blk.%u.ffn_up.weight".printf (l)));
                    ld.ffn_down = fill_infer_tensor (reader.find_tensor ("blk.%u.ffn_down.weight".printf (l)));
                    if (fg != null && cfg.n_ff == 0) {
                        cfg.n_ff = (uint32) fg.desc.ne[1];
                    }
                }

                layers[l] = ld;
            }

            _infer_vocab_size = cfg.vocab_size;
            _infer = InferCtx.create (ref cfg, layers, reader.file_path);
            if (_infer != null && _storage != null) {
                for (uint32 l = 0; l < cfg.n_layers; l++) {
                    uint64 span_off = 0;
                    void* ptr = _storage.get_pinned_layer_ptr ((int) l, out span_off);
                    if (ptr != null) {
                        _infer.set_layer_ptr (l, ptr, span_off);
                    }
                }
                _infer.set_layer_callback ((l_idx, out out_b) => {
                    out_b = 0;
                    try {
                        if (l_idx + 1 < _storage.total_layers) {
                            _storage.prefetch_layer ((int) l_idx + 1);
                        }
                        return _storage.acquire_layer ((int) l_idx, out out_b);
                    } catch (GLib.Error e) {
                        return null;
                    }
                });
            }
        }

        public string generate_sync (
            string? system_prompt,
            string user_prompt,
            SamplerParams sampler,
            int max_tokens = 256,
            GLib.Cancellable? cancellable = null,
            StreamPieceCallback? on_piece = null
        ) throws GLib.Error {
            if (_infer == null || _gguf == null) {
                throw new GLib.IOError.NOT_SUPPORTED ("Inference context not initialized for this GGUF");
            }
            if (_tokenizer == null || !_tokenizer.is_loaded) {
                throw new GLib.IOError.FAILED (
                    "GGUF model has no embedded tokenizer (tokenizer.ggml.tokens is missing). " +
                    "Re-export or repack the GGUF with full metadata."
                );
            }

            int64 t_start = GLib.get_monotonic_time ();
            int64 t_first = 0;

            string formatted = _tokenizer.format_chat_prompt (user_prompt, system_prompt);
            int32[] prompt_tokens = _tokenizer.tokenize (formatted, true);
            if (prompt_tokens.length == 0) {
                throw new GLib.IOError.INVALID_DATA ("Prompt tokenized to 0 tokens");
            }

            if (_kv_cache != null) {
                _kv_cache.insert_prefix (prompt_tokens, null);
            }

            _infer.reset ();

            uint32 vocab = (_infer_vocab_size > 0) ? _infer_vocab_size : _tokenizer.vocab_size;
            float[] logits = new float[vocab];

            int max_prefill = (int) uint32.min ((uint32) prompt_tokens.length, _infer_max_seq - 1U);
            for (int i = 0; i < max_prefill; i++) {
                if (cancellable != null && cancellable.is_cancelled ()) {
                    return "";
                }
                bool need_logits = (i == max_prefill - 1);
                int rc = _infer.eval_token (prompt_tokens[i], (uint32) i, need_logits, need_logits ? logits : null);
                if (rc != 0) {
                    throw new GLib.IOError.FAILED ("Forward pass failed during prefill (rc=%d)", rc);
                }
            }

            SamplerParams sp = sampler;
            sp.vocab_size = vocab;
            if (sp.seed == 0) {
                sp.seed = (uint64) GLib.get_monotonic_time ();
            }

            var history = new GLib.Array<int32> (false, false, sizeof (int32));
            for (int i = 0; i < max_prefill; i++) {
                history.append_val (prompt_tokens[i]);
            }

            var out_sb = new GLib.StringBuilder ();
            uint32 pos = (uint32) max_prefill;
            int gen_limit = (max_tokens > 0) ? max_tokens : 256;

            for (int step = 0; step < gen_limit && pos < _infer_max_seq; step++) {
                if (cancellable != null && cancellable.is_cancelled ()) {
                    break;
                }

                unowned int32[] hist_arr = (int32[]) history.data;
                hist_arr.length = (int) history.length;
                int32 next_id = sample_next_token (logits, sp, hist_arr);
                if (_tokenizer.is_stop_token (next_id)) {
                    break;
                }

                history.append_val (next_id);
                string piece = _tokenizer.detokenize ({ next_id });
                if (t_first == 0) {
                    t_first = GLib.get_monotonic_time ();
                }
                if (piece.length > 0) {
                    out_sb.append (piece);
                    if (on_piece != null) {
                        on_piece (piece);
                    }
                }

                int64 now = GLib.get_monotonic_time ();
                double elapsed_s = (double) (now - t_start) / 1000000.0;
                double ttft_ms = (double) (t_first - t_start) / 1000.0;
                double tps = (elapsed_s > 0.0001) ? ((double) (step + 1) / elapsed_s) : 0.0;
                update_timing_metrics (ttft_ms, tps);

                if (step + 1 < gen_limit && pos + 1 < _infer_max_seq) {
                    int rc = _infer.eval_token (next_id, pos, true, logits);
                    if (rc != 0) {
                        break;
                    }
                }
                pos++;
            }

            return out_sb.str;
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
            _infer = null;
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
