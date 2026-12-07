using Sulimo;

namespace SulimoTests {
    private static void write_temp_bytes (string path, uint8[] data) {
        try {
            GLib.FileUtils.set_data (path, data);
        } catch (GLib.FileError e) {
            assert_not_reached ();
        }
    }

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

    private static void expect_gguf_reject (string path, string label) {
        var reader = new GgufReader ();
        bool threw = false;
        try {
            reader.parse_file (path);
        } catch (GLib.Error e) {
            threw = true;
        }
        if (!threw) {
            GLib.Test.message ("Expected GgufReader to reject case: %s", label);
        }
        assert (threw);
    }

    private static void test_missing_file () {
        expect_gguf_reject ("/tmp/sulimo_does_not_exist_999999.gguf", "missing file");
    }

    private static void test_truncated_header () {
        string path = "/tmp/sulimo_fuzz_trunc_hdr.gguf";
        uint8[] tiny = { 'G', 'G', 'U', 'F', 3, 0, 0, 0 };
        write_temp_bytes (path, tiny);
        try {
            expect_gguf_reject (path, "truncated 8B header");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_invalid_magic () {
        string path = "/tmp/sulimo_fuzz_bad_magic.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, 0xDEADBEEFU);
        append_u32 (buf, 3);
        append_u64 (buf, 0);
        append_u64 (buf, 0);
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "invalid magic");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_unsupported_version () {
        string path = "/tmp/sulimo_fuzz_bad_ver.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 99);
        append_u64 (buf, 0);
        append_u64 (buf, 0);
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "unsupported version 99");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_header_count_overflow () {
        string path = "/tmp/sulimo_fuzz_cnt_overflow.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, uint64.MAX);
        append_u64 (buf, 0);
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "n_tensors == UINT64_MAX");
        } finally {
            GLib.FileUtils.unlink (path);
        }

        buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 0);
        append_u64 (buf, GgufReader.MAX_KV_COUNT + 1);
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "n_kv > MAX_KV_COUNT");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_string_len_overflow () {
        string path = "/tmp/sulimo_fuzz_str_overflow.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 0);
        append_u64 (buf, 1);
        append_u64 (buf, uint64.MAX); /* absurd string len */
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "KV key string len == UINT64_MAX");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_unknown_kv_type () {
        string path = "/tmp/sulimo_fuzz_kv_type.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 0);
        append_u64 (buf, 1);
        append_str (buf, "general.architecture");
        append_u32 (buf, 999); /* invalid metadata type */
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "unknown KV type 999");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_array_size_overflow () {
        string path = "/tmp/sulimo_fuzz_arr_overflow.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 0);
        append_u64 (buf, 1);
        append_str (buf, "bad.array");
        append_u32 (buf, 9); /* ARRAY */
        append_u32 (buf, 10); /* UINT64 (8 bytes each) */
        append_u64 (buf, (uint64.MAX / 8ULL) + 100ULL); /* mul overflow */
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "array byte size mul overflow");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_tensor_malformed_and_overflow () {
        /* 1. Invalid n_dims = 5 */
        string path = "/tmp/sulimo_fuzz_tensor_dims.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 1);
        append_u64 (buf, 0);
        append_str (buf, "blk.0.w");
        append_u32 (buf, 5);
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "tensor n_dims=5");
        } finally {
            GLib.FileUtils.unlink (path);
        }

        /* 2. ne[0] not divisible by Q4_K block_elems (256) */
        path = "/tmp/sulimo_fuzz_tensor_block.gguf";
        buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 1);
        append_u64 (buf, 0);
        append_str (buf, "blk.0.w");
        append_u32 (buf, 2);
        append_u64 (buf, 100);
        append_u64 (buf, 4);
        append_u32 (buf, 12); /* Q4_K */
        append_u64 (buf, 0);
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "Q4_K ne[0]=100 not divisible by 256");
        } finally {
            GLib.FileUtils.unlink (path);
        }

        /* 3. Tensor dimension mul overflow */
        path = "/tmp/sulimo_fuzz_tensor_mul_ovf.gguf";
        buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 1);
        append_u64 (buf, 0);
        append_str (buf, "blk.0.w");
        append_u32 (buf, 3);
        append_u64 (buf, 256);
        append_u64 (buf, uint64.MAX / 2ULL);
        append_u64 (buf, 4);
        append_u32 (buf, 12);
        append_u64 (buf, 0);
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "tensor ne[1]*ne[2] overflow");
        } finally {
            GLib.FileUtils.unlink (path);
        }

        /* 4. Tensor rel_offset overflow + truncated payload */
        path = "/tmp/sulimo_fuzz_tensor_off_ovf.gguf";
        buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 1);
        append_u64 (buf, 0);
        append_str (buf, "blk.0.w");
        append_u32 (buf, 1);
        append_u64 (buf, 256);
        append_u32 (buf, 12); /* 144 bytes */
        append_u64 (buf, uint64.MAX - 8ULL);
        while (buf.len < 256) {
            uint8[] z = { 0 };
            buf.append (z);
        }
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "tensor rel_offset overflow");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_truncated_tensor_payload () {
        string path = "/tmp/sulimo_fuzz_trunc_payload.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 1);
        append_u64 (buf, 0);
        append_str (buf, "blk.0.w");
        append_u32 (buf, 2);
        append_u64 (buf, 256);
        append_u64 (buf, 4);
        append_u32 (buf, 12); /* 576 bytes required */
        append_u64 (buf, 0);
        while (buf.len < 128) {
            uint8[] z = { 0 };
            buf.append (z);
        }
        write_temp_bytes (path, buf.data);
        try {
            expect_gguf_reject (path, "truncated tensor payload");
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    private static void test_valid_minimal_gguf () {
        string path = "/tmp/sulimo_fuzz_valid.gguf";
        var buf = new GLib.ByteArray ();
        append_u32 (buf, GgufReader.GGUF_MAGIC);
        append_u32 (buf, 3);
        append_u64 (buf, 1);
        append_u64 (buf, 1);
        append_str (buf, "general.architecture");
        append_u32 (buf, 8);
        append_str (buf, "qwen2");
        append_str (buf, "blk.0.attn_q.weight");
        append_u32 (buf, 2);
        append_u64 (buf, 256);
        append_u64 (buf, 2);
        append_u32 (buf, 12); /* Q4_K */
        append_u64 (buf, 0);
        while ((buf.len % 32) != 0) {
            uint8[] z = { 0 };
            buf.append (z);
        }
        for (int i = 0; i < 2 * 144; i++) {
            uint8[] z = { 0 };
            buf.append (z);
        }
        write_temp_bytes (path, buf.data);
        try {
            var reader = new GgufReader ();
            reader.parse_file (path);
            assert (reader.version == 3);
            assert (reader.architecture == "qwen2");
            assert (reader.tensor_count == 1);
            assert (reader.layer_count == 1);
            unowned GgufTensorEntry? t = reader.find_tensor ("blk.0.attn_q.weight");
            assert (t != null);
            assert (t.desc.size_bytes == 288);
        } catch (GLib.Error e) {
            assert_not_reached ();
        } finally {
            GLib.FileUtils.unlink (path);
        }
    }

    public static int main (string[] args) {
        GLib.Test.init (ref args);
        GLib.Test.add_func ("/gguf/missing_file", test_missing_file);
        GLib.Test.add_func ("/gguf/truncated_header", test_truncated_header);
        GLib.Test.add_func ("/gguf/invalid_magic", test_invalid_magic);
        GLib.Test.add_func ("/gguf/unsupported_version", test_unsupported_version);
        GLib.Test.add_func ("/gguf/header_count_overflow", test_header_count_overflow);
        GLib.Test.add_func ("/gguf/string_len_overflow", test_string_len_overflow);
        GLib.Test.add_func ("/gguf/unknown_kv_type", test_unknown_kv_type);
        GLib.Test.add_func ("/gguf/array_size_overflow", test_array_size_overflow);
        GLib.Test.add_func ("/gguf/tensor_malformed_and_overflow", test_tensor_malformed_and_overflow);
        GLib.Test.add_func ("/gguf/truncated_tensor_payload", test_truncated_tensor_payload);
        GLib.Test.add_func ("/gguf/valid_minimal", test_valid_minimal_gguf);
        return GLib.Test.run ();
    }
}
