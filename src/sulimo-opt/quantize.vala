namespace SulimoOpt {
    public class QuantizeCommand {
        public static int run (string[] args) {
            string? imatrix_path = null;
            string? qtype_str = null;
            string? input_path = null;
            string? output_path = null;

            for (int i = 2; i < args.length; i++) {
                if (args[i] == "--imatrix" && i + 1 < args.length) {
                    imatrix_path = args[++i];
                } else if (args[i].has_prefix ("--imatrix=")) {
                    imatrix_path = args[i].substring (10);
                } else if (args[i] == "--type" && i + 1 < args.length) {
                    qtype_str = args[++i];
                } else if (args[i].has_prefix ("--type=")) {
                    qtype_str = args[i].substring (7);
                } else if (!args[i].has_prefix ("-")) {
                    if (input_path == null) {
                        input_path = args[i];
                    } else if (output_path == null) {
                        output_path = args[i];
                    }
                }
            }

            if (imatrix_path == null || qtype_str == null || input_path == null || output_path == null) {
                stderr.printf ("Usage: sulimo-opt quantize --imatrix <calib.dat> --type Q4_K_M|Q8_0 <input.gguf> <output.gguf>\n");
                return 2;
            }

            Sulimo.QuantType target_type;
            if (qtype_str == "Q4_K_M") {
                target_type = Sulimo.QuantType.Q4_K_M;
            } else if (qtype_str == "Q8_0") {
                target_type = Sulimo.QuantType.Q8_0;
            } else {
                stderr.printf ("Error: unsupported --type '%s' (expected Q4_K_M or Q8_0)\n", qtype_str);
                return 2;
            }

            try {
                execute_quantize (imatrix_path, target_type, qtype_str, input_path, output_path);
                return 0;
            } catch (GLib.Error e) {
                stderr.printf ("Error: quantize failed: %s\n", e.message);
                return 1;
            }
        }

        private static float[] load_imatrix (string path) throws GLib.Error {
            uint8[] raw;
            GLib.FileUtils.get_data (path, out raw);
            if (raw.length == 0) {
                throw new GLib.IOError.INVALID_DATA ("Empty imatrix file '%s'", path);
            }

            bool looks_text = true;
            int check_len = (raw.length < 256) ? raw.length : 256;
            for (int i = 0; i < check_len; i++) {
                uint8 c = raw[i];
                if (c < 9 || (c > 13 && c < 32) || c > 126) {
                    looks_text = false;
                    break;
                }
            }

            if (looks_text) {
                string txt = (string) raw;
                string[] toks = txt.split_set (" \t\r\n,;");
                var arr = new GLib.GenericArray<float?> ();
                foreach (string t in toks) {
                    string s = t.strip ();
                    if (s == "") continue;
                    double v = 0.0;
                    if (double.try_parse (s, out v)) {
                        arr.add ((float) v);
                    }
                }
                if (arr.length > 0) {
                    float[] res = new float[arr.length];
                    for (int i = 0; i < arr.length; i++) {
                        res[i] = arr.get (i);
                    }
                    return res;
                }
            }

            if (raw.length < 4) {
                throw new GLib.IOError.INVALID_DATA ("Invalid binary imatrix file '%s'", path);
            }
            size_t count = raw.length / 4;
            float[] weights = new float[count];
            GLib.Memory.copy (weights, raw, count * 4);
            for (size_t i = 0; i < count; i++) {
                if (!weights[i].is_finite () || weights[i] <= 0.0f) {
                    weights[i] = 1.0f;
                }
            }
            return weights;
        }

        private static uint16 f32_to_f16 (float f) {
            uint32 x = 0;
            GLib.Memory.copy (&x, &f, 4);
            uint32 sign = (x >> 16) & 0x8000U;
            int32 exp = (int32) ((x >> 23) & 0xFFU) - 127 + 15;
            uint32 mant = x & 0x007FFFFFU;

            if (exp <= 0) {
                if (exp < -10) {
                    return (uint16) sign;
                }
                uint32 full_mant = mant | 0x00800000U;
                uint32 shift = (uint32) (14 - exp);
                uint32 sub = full_mant >> shift;
                uint32 rem = full_mant & ((1U << shift) - 1U);
                uint32 half = 1U << (shift - 1U);
                if (rem > half || (rem == half && (sub & 1U) != 0U)) {
                    sub++;
                }
                return (uint16) (sign | sub);
            }
            if (exp >= 31) {
                if ((x & 0x7FFFFFFFU) > 0x7F800000U) {
                    return (uint16) (sign | 0x7E00U); /* NaN */
                }
                return (uint16) (sign | 0x7C00U); /* Inf */
            }
            uint32 res = sign | ((uint32) exp << 10) | (mant >> 13);
            uint32 rem = mant & 0x1FFFU;
            if (rem > 0x1000U || (rem == 0x1000U && (res & 1U) != 0U)) {
                res++;
            }
            return (uint16) res;
        }

        private static float f16_to_f32 (uint16 h) {
            uint32 sign = (uint32) (h & 0x8000U) << 16;
            uint32 exp = (h >> 10) & 0x1FU;
            uint32 mant = h & 0x03FFU;
            uint32 bits;

            if (exp == 0U) {
                if (mant == 0U) {
                    bits = sign;
                } else {
                    exp = 127U - 14U;
                    while ((mant & 0x0400U) == 0U) {
                        mant <<= 1;
                        exp--;
                    }
                    mant &= 0x03FFU;
                    bits = sign | (exp << 23) | (mant << 13);
                }
            } else if (exp == 31U) {
                bits = sign | 0x7F800000U | (mant << 13);
            } else {
                bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
            }

            float f = 0.0f;
            GLib.Memory.copy (&f, &bits, 4);
            return f;
        }

        private static void copy_gguf_value_bytes (
            GLib.DataInputStream dis,
            uint32 vtype,
            GLib.ByteArray? dst,
            uint32 depth = 0
        ) throws GLib.Error {
            if (depth >= Sulimo.GgufReader.MAX_ARRAY_DEPTH) {
                throw new GLib.IOError.INVALID_DATA ("GGUF nested array depth exceeded");
            }
            switch (vtype) {
                case 0: /* UINT8 */
                case 1: /* INT8 */
                case 7: /* BOOL */ {
                    uint8 v = dis.read_byte ();
                    if (dst != null) GgufWriterHelper.append_u8 (dst, v);
                    break;
                }
                case 2: /* UINT16 */
                case 3: /* INT16 */ {
                    uint16 v = dis.read_uint16 ();
                    if (dst != null) GgufWriterHelper.append_u16 (dst, v);
                    break;
                }
                case 4: /* UINT32 */
                case 5: /* INT32 */
                case 6: /* FLOAT32 */ {
                    uint32 v = dis.read_uint32 ();
                    if (dst != null) GgufWriterHelper.append_u32 (dst, v);
                    break;
                }
                case 10: /* UINT64 */
                case 11: /* INT64 */
                case 12: /* FLOAT64 */ {
                    uint64 v = dis.read_uint64 ();
                    if (dst != null) GgufWriterHelper.append_u64 (dst, v);
                    break;
                }
                case 8: /* STRING */ {
                    uint64 len = dis.read_uint64 ();
                    if (len > Sulimo.GgufReader.MAX_STRING_LEN) {
                        throw new GLib.IOError.INVALID_DATA ("GGUF string length exceeds limit");
                    }
                    if (dst != null) GgufWriterHelper.append_u64 (dst, len);
                    if (len > 0) {
                        uint8[] buf = new uint8[len];
                        size_t nread = 0;
                        dis.read_all (buf, out nread);
                        if (nread != len) {
                            throw new GLib.IOError.INVALID_DATA ("Short read copying GGUF string");
                        }
                        if (dst != null) dst.append (buf);
                    }
                    break;
                }
                case 9: /* ARRAY */ {
                    uint32 elem_type = dis.read_uint32 ();
                    uint64 count = dis.read_uint64 ();
                    if (dst != null) {
                        GgufWriterHelper.append_u32 (dst, elem_type);
                        GgufWriterHelper.append_u64 (dst, count);
                    }
                    for (uint64 i = 0; i < count; i++) {
                        copy_gguf_value_bytes (dis, elem_type, dst, depth + 1);
                    }
                    break;
                }
                default:
                    throw new GLib.IOError.INVALID_DATA ("Unknown GGUF metadata type %u", vtype);
            }
        }

        private static void collect_preserved_kvs (
            string input_path,
            out uint64 out_kv_count,
            out GLib.ByteArray out_kv_bytes
        ) throws GLib.Error {
            var kv_bytes = new GLib.ByteArray ();
            uint64 preserved = 0;

            var stream = GLib.File.new_for_path (input_path).read ();
            var dis = new GLib.DataInputStream (stream);
            dis.set_byte_order (GLib.DataStreamByteOrder.LITTLE_ENDIAN);

            /* Skip magic (4), version (4), n_tensors (8) */
            dis.read_uint32 ();
            dis.read_uint32 ();
            dis.read_uint64 ();
            uint64 n_kv = dis.read_uint64 ();

            for (uint64 i = 0; i < n_kv; i++) {
                uint64 klen = dis.read_uint64 ();
                if (klen > Sulimo.GgufReader.MAX_STRING_LEN) {
                    throw new GLib.IOError.INVALID_DATA ("GGUF KV key length exceeds limit");
                }
                uint8[] kbuf = new uint8[klen + 1];
                if (klen > 0) {
                    size_t nread = 0;
                    dis.read_all (kbuf[0:(size_t) klen], out nread);
                    if (nread != klen) {
                        throw new GLib.IOError.INVALID_DATA ("Short read on GGUF KV key");
                    }
                }
                kbuf[klen] = 0;
                string key = (string) kbuf;
                uint32 vtype = dis.read_uint32 ();

                if (key == "general.alignment" || key == "sulimo.quant_type") {
                    copy_gguf_value_bytes (dis, vtype, null);
                } else {
                    GgufWriterHelper.append_u64 (kv_bytes, klen);
                    if (klen > 0) {
                        kv_bytes.append (kbuf[0:(size_t) klen]);
                    }
                    GgufWriterHelper.append_u32 (kv_bytes, vtype);
                    copy_gguf_value_bytes (dis, vtype, kv_bytes);
                    preserved++;
                }
            }

            out_kv_count = preserved;
            out_kv_bytes = kv_bytes;
        }

        public static void execute_quantize (
            string imatrix_path,
            Sulimo.QuantType target_type,
            string qtype_str,
            string input_path,
            string output_path
        ) throws GLib.Error {
            float[] imatrix = load_imatrix (imatrix_path);

            var reader = new Sulimo.GgufReader ();
            reader.parse_file (input_path);

            uint64 preserved_kv_count = 0;
            GLib.ByteArray preserved_kv_bytes;
            collect_preserved_kvs (input_path, out preserved_kv_count, out preserved_kv_bytes);

            int src_fd = Sulimo.StorageC.open_buffered (input_path, 0, 0);
            if (src_fd < 0) {
                throw new GLib.IOError.FAILED ("Failed to open input '%s' (err=%d)", input_path, src_fd);
            }
            int dst_fd = Sulimo.StorageC.open_buffered (output_path, 0x242, 0644);
            if (dst_fd < 0) {
                Sulimo.StorageC.close (src_fd);
                throw new GLib.IOError.FAILED ("Failed to open output '%s' (err=%d)", output_path, dst_fd);
            }

            try {
                Sulimo.FsType fs = Sulimo.StorageC.statfs_type (output_path);
                if (fs == Sulimo.FsType.BTRFS) {
                    Sulimo.StorageC.set_btrfs_nocow (dst_fd);
                }

                uint32 dio_align = Sulimo.StorageC.statx_dio_align (dst_fd, output_path);
                if (dio_align == 0) {
                    dio_align = 4096U;
                }

                uint32 n_tensors = reader.tensor_count;
                uint64 block_elems = (target_type == Sulimo.QuantType.Q4_K_M) ? 256ULL : 32ULL;
                uint64 block_bytes = (target_type == Sulimo.QuantType.Q4_K_M) ? 144ULL : 34ULL;

                uint32[] out_ggml_types = new uint32[n_tensors];
                uint64[] out_rel_offsets = new uint64[n_tensors];
                uint64[] out_sizes = new uint64[n_tensors];
                bool[] should_quantize = new bool[n_tensors];

                uint64 cur_rel_off = 0;
                for (uint32 i = 0; i < n_tensors; i++) {
                    unowned Sulimo.GgufTensorEntry? entry = reader.get_tensor (i);
                    if (entry == null) continue;

                    cur_rel_off = GgufWriterHelper.align_up (cur_rel_off, dio_align);
                    out_rel_offsets[i] = cur_rel_off;

                    /* Skip 1D norm tensors (ne[1] == 1) from quantization */
                    bool can_quant = (entry.desc.quant_type == Sulimo.QuantType.F32 ||
                                      entry.desc.quant_type == Sulimo.QuantType.F16) &&
                                     (entry.desc.ne[1] > 1) &&
                                     (entry.desc.ne[0] % block_elems == 0);

                    if (can_quant) {
                        should_quantize[i] = true;
                        out_ggml_types[i] = GgufWriterHelper.quant_type_to_ggml (target_type);
                        uint64 rows = entry.desc.ne[1] * entry.desc.ne[2] * entry.desc.ne[3];
                        out_sizes[i] = rows * (entry.desc.ne[0] / block_elems) * block_bytes;
                    } else {
                        should_quantize[i] = false;
                        out_ggml_types[i] = entry.raw_ggml_type;
                        out_sizes[i] = entry.desc.size_bytes;
                    }
                    cur_rel_off += out_sizes[i];
                }

                var hdr = new GLib.ByteArray ();
                GgufWriterHelper.append_u32 (hdr, Sulimo.GgufReader.GGUF_MAGIC);
                GgufWriterHelper.append_u32 (hdr, 3);
                GgufWriterHelper.append_u64 (hdr, (uint64) n_tensors);
                GgufWriterHelper.append_u64 (hdr, preserved_kv_count + 2ULL);

                if (preserved_kv_bytes.len > 0) {
                    hdr.append (preserved_kv_bytes.data);
                }
                GgufWriterHelper.append_kv_u32 (hdr, "general.alignment", dio_align);
                GgufWriterHelper.append_kv_string (hdr, "sulimo.quant_type", qtype_str);

                for (uint32 i = 0; i < n_tensors; i++) {
                    unowned Sulimo.GgufTensorEntry? entry = reader.get_tensor (i);
                    if (entry == null) continue;
                    GgufWriterHelper.append_str (hdr, entry.name);
                    uint32 n_dims = 4;
                    while (n_dims > 1 && entry.desc.ne[n_dims - 1] <= 1) {
                        n_dims--;
                    }
                    GgufWriterHelper.append_u32 (hdr, n_dims);
                    for (uint32 d = 0; d < n_dims; d++) {
                        GgufWriterHelper.append_u64 (hdr, entry.desc.ne[d]);
                    }
                    GgufWriterHelper.append_u32 (hdr, out_ggml_types[i]);
                    GgufWriterHelper.append_u64 (hdr, out_rel_offsets[i]);
                }

                uint64 tensor_data_offset = GgufWriterHelper.align_up ((uint64) hdr.len, dio_align);
                uint64 total_out_size = tensor_data_offset + GgufWriterHelper.align_up (cur_rel_off, dio_align);
                if (fs == Sulimo.FsType.EXT4 && total_out_size > 0) {
                    Sulimo.StorageC.fallocate_contiguous (dst_fd, 0, total_out_size);
                } else if (total_out_size > 0) {
                    Sulimo.StorageC.ftruncate (dst_fd, total_out_size);
                }

                while ((uint64) hdr.len < tensor_data_offset) {
                    GgufWriterHelper.append_u8 (hdr, 0);
                }
                ssize_t hw = Sulimo.StorageC.pwrite_exact (dst_fd, hdr.data, hdr.len, 0);
                if (hw != (ssize_t) hdr.len) {
                    throw new GLib.IOError.FAILED ("Failed writing quantized GGUF header");
                }

                uint32 quantized_count = 0;
                for (uint32 i = 0; i < n_tensors; i++) {
                    unowned Sulimo.GgufTensorEntry? entry = reader.get_tensor (i);
                    if (entry == null || entry.desc.size_bytes == 0) continue;

                    uint64 dst_abs_off = tensor_data_offset + out_rel_offsets[i];
                    if (should_quantize[i]) {
                        uint64 cols = entry.desc.ne[0];
                        uint64 rows = entry.desc.ne[1] * entry.desc.ne[2] * entry.desc.ne[3];
                        uint64 in_elem_sz = (entry.desc.quant_type == Sulimo.QuantType.F32) ? 4ULL : 2ULL;
                        uint64 in_row_bytes = cols * in_elem_sz;
                        uint64 out_row_bytes = (cols / block_elems) * block_bytes;

                        uint8[] raw_row = new uint8[in_row_bytes];
                        float[] f_row = new float[cols];
                        uint8[] q_row = new uint8[out_row_bytes];
                        float[] row_imatrix = new float[cols];
                        for (uint64 c = 0; c < cols; c++) {
                            row_imatrix[c] = imatrix[c % imatrix.length];
                        }

                        int8[] q8_quants = (target_type == Sulimo.QuantType.Q8_0) ? new int8[cols] : new int8[0];
                        float[] q8_scales = (target_type == Sulimo.QuantType.Q8_0) ? new float[cols / 32ULL] : new float[0];

                        for (uint64 r = 0; r < rows; r++) {
                            ssize_t nr = Sulimo.StorageC.pread_exact (
                                src_fd, raw_row, (size_t) in_row_bytes, entry.desc.offset + r * in_row_bytes);
                            if (nr != (ssize_t) in_row_bytes) {
                                throw new GLib.IOError.FAILED ("Short read quantizing '%s'", entry.name);
                            }
                            if (entry.desc.quant_type == Sulimo.QuantType.F32) {
                                GLib.Memory.copy (f_row, raw_row, (size_t) in_row_bytes);
                            } else {
                                for (uint64 c = 0; c < cols; c++) {
                                    uint16 h = (uint16) raw_row[c * 2] | ((uint16) raw_row[c * 2 + 1] << 8);
                                    f_row[c] = f16_to_f32 (h);
                                }
                            }

                            if (target_type == Sulimo.QuantType.Q8_0) {
                                Sulimo.quantize_q8_0_row_imatrix (
                                    f_row, q8_quants, q8_scales, (uint32) cols, row_imatrix);
                                uint64 nb = cols / 32ULL;
                                for (uint64 b = 0; b < nb; b++) {
                                    uint16 d16 = f32_to_f16 (q8_scales[b]);
                                    size_t boff = (size_t) b * 34;
                                    q_row[boff] = (uint8) (d16 & 0xFF);
                                    q_row[boff + 1] = (uint8) ((d16 >> 8) & 0xFF);
                                    GLib.Memory.copy (&q_row[boff + 2], &q8_quants[b * 32], 32);
                                }
                            } else {
                                Sulimo.quantize_q4_k_row (f_row, q_row, (uint32) cols, row_imatrix);
                            }

                            ssize_t nw = Sulimo.StorageC.pwrite_exact (
                                dst_fd, q_row, (size_t) out_row_bytes, dst_abs_off + r * out_row_bytes);
                            if (nw != (ssize_t) out_row_bytes) {
                                throw new GLib.IOError.FAILED ("Short write quantizing '%s'", entry.name);
                            }
                        }
                        quantized_count++;
                    } else {
                        GgufWriterHelper.copy_span (
                            src_fd, entry.desc.offset, dst_fd, dst_abs_off, entry.desc.size_bytes);
                    }
                }

                stdout.printf (
                    "Quantized '%s' -> '%s' (type=%s, imatrix_elems=%d, tensors_quantized=%u/%u)\n",
                    input_path,
                    output_path,
                    qtype_str,
                    imatrix.length,
                    quantized_count,
                    n_tensors
                );
            } finally {
                Sulimo.StorageC.close (src_fd);
                Sulimo.StorageC.close (dst_fd);
            }
        }
    }
}
