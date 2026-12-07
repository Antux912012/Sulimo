using Sulimo;

namespace SulimoTests {
    private static string g_test_exe;

    private static void append_u32 (GLib.ByteArray buf, uint32 v) {
        uint8[] b = {
            (uint8) (v & 0xFF),
            (uint8) ((v >> 8) & 0xFF),
            (uint8) ((v >> 16) & 0xFF),
            (uint8) ((v >> 24) & 0xFF)
        };
        buf.append (b);
    }

    private static void append_u64 (GLib.ByteArray buf, uint64 v) {
        uint8[] b = new uint8[8];
        for (int i = 0; i < 8; i++) {
            b[i] = (uint8) ((v >> (i * 8)) & 0xFF);
        }
        buf.append (b);
    }

    private static void append_str (GLib.ByteArray buf, string s) {
        uint8[] raw = s.data;
        append_u64 (buf, (uint64) raw.length);
        if (raw.length > 0) {
            buf.append (raw);
        }
    }

    private static void test_arena_100_cycles_rss () {
        double baseline_rss = MemoryArena.get_process_rss_mb ();
        const size_t ARENA_BYTES = 8 * 1024 * 1024; /* 8 MB (> 1 MB mmap threshold) */

        for (int i = 0; i < 100; i++) {
            try {
                var arena = new MemoryArena (ARENA_BYTES, false);
                assert (arena.is_loaded);
                /* Fault in physical pages */
                GLib.Memory.set (arena.data, (uint8) (i & 0xFF), ARENA_BYTES);
                arena.unload ();
                assert (!arena.is_loaded);
            } catch (GLib.Error e) {
                assert_not_reached ();
            }
        }

        double final_rss = MemoryArena.get_process_rss_mb ();
        double delta_mb = final_rss - baseline_rss;
        GLib.Test.message ("MemoryArena 100x8MB RSS: baseline=%.2f MB, final=%.2f MB, delta=%.2f MB",
                           baseline_rss, final_rss, delta_mb);
        /* 100 * 8MB = 800 MB total churn; munmap must return RSS immediately */
        assert (delta_mb < 16.0);
    }

    private static void test_prefix_kv_rollback () {
        var kv = new PrefixKvCache (KvQuantFormat.Q8_0, 128);
        int32[] prefix_a = { 10, 20, 30, 40, 50 };
        uint8[] payload_a = new uint8[5 * 128];
        GLib.Memory.set (payload_a, 0x11, payload_a.length);

        uint32 m1 = kv.insert_prefix (prefix_a, payload_a);
        assert (m1 == 0);
        assert (kv.total_cached_tokens == 5);

        int32[] prefix_b = { 10, 20, 30, 60, 70 };
        uint32 m2 = kv.insert_prefix (prefix_b, payload_a);
        assert (m2 == 3);
        assert (kv.total_cached_tokens == 7);

        /* Rollback to shared prefix [10, 20, 30] */
        uint32 kept = kv.rollback_to_prefix ({ 10, 20, 30 });
        assert (kept == 3);
        assert (kv.total_cached_tokens == 3);
        assert (kv.free_slot_count == 4);

        RadixKvNode? leaf = null;
        uint32 l1 = kv.lookup_longest_prefix ({ 10, 20, 30, 40, 50 }, out leaf);
        assert (l1 == 3);
        uint32 l2 = kv.lookup_longest_prefix ({ 10, 20, 30, 60, 70 }, out leaf);
        assert (l2 == 3);

        string kv_path = "/tmp/sulimo_test_kv_%d.skvc".printf ((int) Posix.getpid ());
        try {
            assert (kv.save_to_file (kv_path));
            uint8[] raw;
            GLib.FileUtils.get_data (kv_path, out raw);
            assert (raw.length == 16 + 4 * 16 + 3 * 128);
            assert (raw[0] == 'S' && raw[1] == 'K' && raw[2] == 'V' && raw[3] == 'C');
            assert (raw[5] == PrefixKvCache.SKVC_FORMAT_VERSION);

            var kv_loaded = new PrefixKvCache (KvQuantFormat.Q8_0, 128);
            assert (kv_loaded.load_from_file (kv_path));
            assert (kv_loaded.total_cached_tokens == 3);
            RadixKvNode? loaded_leaf = null;
            assert (kv_loaded.lookup_longest_prefix ({ 10, 20, 30, 40 }, out loaded_leaf) == 3);
            assert (loaded_leaf != null && loaded_leaf.kv_payload != null && loaded_leaf.kv_payload[0] == 0x11);
        } catch (GLib.Error e) {
            assert_not_reached ();
        } finally {
            GLib.FileUtils.unlink (kv_path);
        }
    }

    private static string find_sulimo_opt_bin () {
        string? env_bin = GLib.Environment.get_variable ("SULIMO_OPT_BIN");
        if (env_bin != null && GLib.FileUtils.test (env_bin, GLib.FileTest.IS_EXECUTABLE)) {
            return env_bin;
        }
        string dir = GLib.Path.get_dirname (g_test_exe);
        string cand = GLib.Path.build_filename (dir, "..", "src", "sulimo-opt", "sulimo-opt");
        if (GLib.FileUtils.test (cand, GLib.FileTest.IS_EXECUTABLE)) {
            return cand;
        }
        return "build/src/sulimo-opt/sulimo-opt";
    }

    private static void test_repack_roundtrip () {
        string in_path = "/tmp/sulimo_repack_in_%d.gguf".printf ((int) Posix.getpid ());
        string out_path = "/tmp/sulimo_repack_out_%d.sulimo.gguf".printf ((int) Posix.getpid ());

        /* Build valid GGUF v3 with 1 Q4_K tensor (256x4 = 576B) and 1 F32 tensor (256 = 1024B) */
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 2); /* n_tensors */
        append_u64 (buf, 2); /* n_kv */

        append_str (buf, "general.architecture");
        append_u32 (buf, 8);
        append_str (buf, "llama");

        append_str (buf, "llama.block_count");
        append_u32 (buf, 4);
        append_u32 (buf, 1);

        /* Tensor 0: Q4_K 256x4 (4 rows * 144B = 576B) */
        append_str (buf, "blk.0.attn_q.weight");
        append_u32 (buf, 2);
        append_u64 (buf, 256);
        append_u64 (buf, 4);
        append_u32 (buf, 12); /* Q4_K */
        append_u64 (buf, 0);

        /* Tensor 1: F32 256 (1024B), aligned to 32B -> rel_offset 576 (576 % 32 == 0) */
        append_str (buf, "blk.0.attn_norm.weight");
        append_u32 (buf, 1);
        append_u64 (buf, 256);
        append_u32 (buf, 0); /* F32 */
        append_u64 (buf, 576);

        while ((buf.len % 32) != 0) {
            uint8[] z = { 0 };
            buf.append (z);
        }

        /* Deterministic Q4_K payload: row r filled with (0x10 + r) */
        for (int r = 0; r < 4; r++) {
            uint8[] row = new uint8[144];
            GLib.Memory.set (row, (uint8) (0x10 + r), 144);
            buf.append (row);
        }

        /* Deterministic F32 payload */
        uint8[] norm_bytes = new uint8[1024];
        GLib.Memory.set (norm_bytes, 0x5A, 1024);
        buf.append (norm_bytes);

        try {
            GLib.FileUtils.set_data (in_path, buf.data);

            string opt_bin = find_sulimo_opt_bin ();
            string[] argv = { opt_bin, "repack", "--target", "haswell-avx2", in_path, out_path };
            int exit_status = -1;
            string out_str = "";
            string err_str = "";
            bool ok = GLib.Process.spawn_sync (
                null,
                argv,
                null,
                0,
                null,
                out out_str,
                out err_str,
                out exit_status
            );
            assert (ok);
            assert (GLib.Process.if_exited (exit_status));
            assert (GLib.Process.exit_status (exit_status) == 0);

            var reader = new GgufReader ();
            reader.parse_file (out_path);
            assert (reader.tensor_count == 2);
            assert (reader.layer_count == 1);
            assert (reader.alignment >= 512);

            unowned GgufTensorEntry? q4 = reader.find_tensor ("blk.0.attn_q.weight");
            unowned GgufTensorEntry? norm = reader.find_tensor ("blk.0.attn_norm.weight");
            assert (q4 != null);
            assert (norm != null);
            assert ((q4.desc.offset % reader.alignment) == 0);
            assert ((norm.desc.offset % reader.alignment) == 0);

            /* Verify Anti-4K 64-byte row stride (144 + 64 = 208B) in output file */
            uint8[] out_raw;
            GLib.FileUtils.get_data (out_path, out out_raw);
            uint64 stride = 144 + Sulimo.ANTI_4K_PAD_BYTES;
            for (int r = 0; r < 4; r++) {
                uint64 row_off = q4.desc.offset + (uint64) r * stride;
                assert (out_raw[row_off] == (uint8) (0x10 + r));
                assert (out_raw[row_off + 143] == (uint8) (0x10 + r));
                assert (out_raw[row_off + 144] == 0); /* 64B pad zeroed */
            }
            assert (out_raw[norm.desc.offset] == 0x5A);
        } catch (GLib.Error e) {
            assert_not_reached ();
        } finally {
            GLib.FileUtils.unlink (in_path);
            GLib.FileUtils.unlink (out_path);
        }
    }

    private static void test_repack_q6k_preservation () {
        string in_path = "/tmp/sulimo_repack_q6k_in_%d.gguf".printf ((int) Posix.getpid ());
        string out_path = "/tmp/sulimo_repack_q6k_out_%d.sulimo.gguf".printf ((int) Posix.getpid ());

        /* Build valid GGUF v3 with 1 Q4_K tensor (256x2 = 288B) and 1 Q6_K tensor (256x3 = 630B) */
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 2); /* n_tensors */
        append_u64 (buf, 2); /* n_kv */

        append_str (buf, "general.architecture");
        append_u32 (buf, 8);
        append_str (buf, "llama");

        append_str (buf, "llama.block_count");
        append_u32 (buf, 4);
        append_u32 (buf, 1);

        /* Tensor 0: Q4_K (type 12) 256x2 (2 * 144 = 288B) */
        append_str (buf, "blk.0.attn_q.weight");
        append_u32 (buf, 2);
        append_u64 (buf, 256);
        append_u64 (buf, 2);
        append_u32 (buf, 12); /* Q4_K */
        append_u64 (buf, 0);

        /* Tensor 1: Q6_K (type 14) 256x3 (3 * 210 = 630B) at rel_offset 288 (288 % 32 == 0) */
        append_str (buf, "output.weight");
        append_u32 (buf, 2);
        append_u64 (buf, 256);
        append_u64 (buf, 3);
        append_u32 (buf, 14); /* Q6_K */
        append_u64 (buf, 288);

        while ((buf.len % 32) != 0) {
            uint8[] z = { 0 };
            buf.append (z);
        }

        uint8[] q4_payload = new uint8[288];
        GLib.Memory.set (q4_payload, 0x22, 288);
        buf.append (q4_payload);

        uint8[] q6_payload = new uint8[630];
        for (int i = 0; i < 630; i++) {
            q6_payload[i] = (uint8) ((i * 7 + 13) & 0xFF);
        }
        buf.append (q6_payload);

        try {
            GLib.FileUtils.set_data (in_path, buf.data);

            string opt_bin = find_sulimo_opt_bin ();
            string[] argv = { opt_bin, "repack", "--target", "alder-vnni", in_path, out_path };
            int exit_status = -1;
            string out_str = "";
            string err_str = "";
            bool ok = GLib.Process.spawn_sync (
                null, argv, null, 0, null, out out_str, out err_str, out exit_status);
            assert (ok);
            assert (GLib.Process.if_exited (exit_status));
            assert (GLib.Process.exit_status (exit_status) == 0);

            var reader = new GgufReader ();
            reader.parse_file (out_path);
            assert (reader.tensor_count == 2);

            unowned GgufTensorEntry? q6 = reader.find_tensor ("output.weight");
            assert (q6 != null);
            assert (q6.raw_ggml_type == 14U);
            assert (q6.desc.size_bytes == 630ULL);

            uint8[] out_raw;
            GLib.FileUtils.get_data (out_path, out out_raw);
            for (int i = 0; i < 630; i++) {
                assert (out_raw[q6.desc.offset + (uint64) i] == q6_payload[i]);
            }
        } catch (GLib.Error e) {
            assert_not_reached ();
        } finally {
            GLib.FileUtils.unlink (in_path);
            GLib.FileUtils.unlink (out_path);
        }
    }

    private static void test_quantize_roundtrip () {
        string in_path = "/tmp/sulimo_quant_in_%d.gguf".printf ((int) Posix.getpid ());
        string out_path = "/tmp/sulimo_quant_out_%d.gguf".printf ((int) Posix.getpid ());
        string imat_path = "/tmp/sulimo_quant_imat_%d.dat".printf ((int) Posix.getpid ());

        /* Build F32 GGUF v3 with custom KV + 2D weight (256x2) + 1D norm (256x1) */
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 2); /* n_tensors */
        append_u64 (buf, 2); /* n_kv */

        append_str (buf, "general.architecture");
        append_u32 (buf, 8);
        append_str (buf, "qwen2");

        append_str (buf, "qwen2.context_length");
        append_u32 (buf, 4);
        append_u32 (buf, 8192);

        /* Tensor 0: F32 256x2 (2048B) */
        append_str (buf, "blk.0.attn_q.weight");
        append_u32 (buf, 2);
        append_u64 (buf, 256);
        append_u64 (buf, 2);
        append_u32 (buf, 0); /* F32 */
        append_u64 (buf, 0);

        /* Tensor 1: 1D F32 256 (1024B) at rel_offset 2048 */
        append_str (buf, "blk.0.attn_norm.weight");
        append_u32 (buf, 1);
        append_u64 (buf, 256);
        append_u32 (buf, 0); /* F32 */
        append_u64 (buf, 2048);

        while ((buf.len % 32) != 0) {
            uint8[] z = { 0 };
            buf.append (z);
        }

        float[] w_f32 = new float[512];
        for (int i = 0; i < 512; i++) {
            w_f32[i] = (float) Math.sin ((double) i * 0.05) * 0.5f;
        }
        uint8[] w_bytes = new uint8[512 * 4];
        GLib.Memory.copy (w_bytes, w_f32, w_bytes.length);
        buf.append (w_bytes);

        float[] norm_f32 = new float[256];
        for (int i = 0; i < 256; i++) {
            norm_f32[i] = 1.0f;
        }
        uint8[] norm_bytes = new uint8[256 * 4];
        GLib.Memory.copy (norm_bytes, norm_f32, norm_bytes.length);
        buf.append (norm_bytes);

        try {
            GLib.FileUtils.set_data (in_path, buf.data);
            GLib.FileUtils.set_contents (imat_path, "1.0 1.2 0.8 1.5\n");

            string opt_bin = find_sulimo_opt_bin ();
            string[] argv = { opt_bin, "quantize", "--imatrix", imat_path, "--type", "Q4_K_M", in_path, out_path };
            int exit_status = -1;
            string out_str = "";
            string err_str = "";
            bool ok = GLib.Process.spawn_sync (
                null, argv, null, 0, null, out out_str, out err_str, out exit_status);
            assert (ok);
            assert (GLib.Process.if_exited (exit_status));
            assert (GLib.Process.exit_status (exit_status) == 0);

            var reader = new GgufReader ();
            reader.parse_file (out_path);
            assert (reader.tensor_count == 2);
            assert (reader.architecture == "qwen2");
            assert (reader.context_length == 8192);

            unowned GgufTensorEntry? q4 = reader.find_tensor ("blk.0.attn_q.weight");
            unowned GgufTensorEntry? norm = reader.find_tensor ("blk.0.attn_norm.weight");
            assert (q4 != null);
            assert (norm != null);
            assert (q4.raw_ggml_type == 12U); /* Q4_K */
            assert (q4.desc.size_bytes == 288ULL);
            assert (norm.raw_ggml_type == 0U); /* 1D norm kept F32 */
            assert (norm.desc.size_bytes == 1024ULL);
        } catch (GLib.Error e) {
            assert_not_reached ();
        } finally {
            GLib.FileUtils.unlink (in_path);
            GLib.FileUtils.unlink (out_path);
            GLib.FileUtils.unlink (imat_path);
        }
    }

    public static int main (string[] args) {
        g_test_exe = args[0];
        GLib.Test.init (ref args);
        GLib.Test.add_func ("/storage/arena_100_cycles_rss", test_arena_100_cycles_rss);
        GLib.Test.add_func ("/storage/prefix_kv_rollback", test_prefix_kv_rollback);
        GLib.Test.add_func ("/storage/repack_roundtrip", test_repack_roundtrip);
        GLib.Test.add_func ("/storage/repack_q6k_preservation", test_repack_q6k_preservation);
        GLib.Test.add_func ("/storage/quantize_roundtrip", test_quantize_roundtrip);
        return GLib.Test.run ();
    }
}
