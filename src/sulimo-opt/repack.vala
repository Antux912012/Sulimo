namespace SulimoOpt {
    public class GgufWriterHelper {
        public static void append_u8 (GLib.ByteArray buf, uint8 v) {
            uint8 b[1] = { v };
            buf.append (b);
        }

        public static void append_u16 (GLib.ByteArray buf, uint16 v) {
            uint8 b[2] = {
                (uint8) (v & 0xFF),
                (uint8) ((v >> 8) & 0xFF)
            };
            buf.append (b);
        }

        public static void append_u32 (GLib.ByteArray buf, uint32 v) {
            uint8 b[4] = {
                (uint8) (v & 0xFF),
                (uint8) ((v >> 8) & 0xFF),
                (uint8) ((v >> 16) & 0xFF),
                (uint8) ((v >> 24) & 0xFF)
            };
            buf.append (b);
        }

        public static void append_u64 (GLib.ByteArray buf, uint64 v) {
            uint8 b[8];
            for (int i = 0; i < 8; i++) {
                b[i] = (uint8) ((v >> (i * 8)) & 0xFF);
            }
            buf.append (b);
        }

        public static void append_str (GLib.ByteArray buf, string s) {
            uint8[] raw = s.data;
            append_u64 (buf, (uint64) raw.length);
            if (raw.length > 0) {
                buf.append (raw);
            }
        }

        public static void append_kv_string (GLib.ByteArray buf, string key, string val) {
            append_str (buf, key);
            append_u32 (buf, 8); /* GGUF_TYPE_STRING */
            append_str (buf, val);
        }

        public static void append_kv_u32 (GLib.ByteArray buf, string key, uint32 val) {
            append_str (buf, key);
            append_u32 (buf, 4); /* GGUF_TYPE_UINT32 */
            append_u32 (buf, val);
        }

        public static void append_kv_bool (GLib.ByteArray buf, string key, bool val) {
            append_str (buf, key);
            append_u32 (buf, 7); /* GGUF_TYPE_BOOL */
            append_u8 (buf, val ? 1 : 0);
        }

        public static uint32 quant_type_to_ggml (Sulimo.QuantType qt) {
            switch (qt) {
                case Sulimo.QuantType.F32: return 0;
                case Sulimo.QuantType.F16: return 1;
                case Sulimo.QuantType.Q8_0: return 8;
                case Sulimo.QuantType.Q4_K_M: return 12;
                case Sulimo.QuantType.Q5_K_M: return 13;
                case Sulimo.QuantType.IQ4_XS: return 29;
                case Sulimo.QuantType.COLIBRI_NIBBLE_SPLIT_Q4: return 12;
                default: return 12;
            }
        }

        public static uint64 align_up (uint64 val, uint64 align) {
            if (align <= 1) {
                return val;
            }
            uint64 rem = val % align;
            return (rem == 0) ? val : (val + (align - rem));
        }

        public static void copy_span (
            int src_fd,
            uint64 src_off,
            int dst_fd,
            uint64 dst_off,
            uint64 len
        ) throws GLib.Error {
            const size_t CHUNK = 1048576;
            uint8[] buf = new uint8[CHUNK];
            uint64 rem = len;
            uint64 off = 0;

            while (rem > 0) {
                size_t to_copy = (rem > CHUNK) ? CHUNK : (size_t) rem;
                ssize_t nr = Sulimo.StorageC.pread_exact (src_fd, buf, to_copy, src_off + off);
                if (nr != (ssize_t) to_copy) {
                    throw new GLib.IOError.FAILED ("Short read during tensor copy");
                }
                ssize_t nw = Sulimo.StorageC.pwrite_exact (dst_fd, buf, to_copy, dst_off + off);
                if (nw != (ssize_t) to_copy) {
                    throw new GLib.IOError.FAILED ("Short write during tensor copy");
                }
                rem -= to_copy;
                off += to_copy;
            }
        }
    }

    public class RepackCommand {
        public static int run (string[] args) {
            string? target = null;
            string? input_path = null;
            string? output_path = null;

            for (int i = 2; i < args.length; i++) {
                if (args[i] == "--target" && i + 1 < args.length) {
                    target = args[++i];
                } else if (args[i].has_prefix ("--target=")) {
                    target = args[i].substring (9);
                } else if (!args[i].has_prefix ("-")) {
                    if (input_path == null) {
                        input_path = args[i];
                    } else if (output_path == null) {
                        output_path = args[i];
                    }
                }
            }

            if (target == null || input_path == null || output_path == null) {
                stderr.printf ("Usage: sulimo-opt repack --target haswell-avx2|alder-vnni <input.gguf> <output.sulimo.gguf>\n");
                return 2;
            }

            if (target != "haswell-avx2" && target != "alder-vnni") {
                stderr.printf ("Error: invalid --target '%s' (expected haswell-avx2 or alder-vnni)\n", target);
                return 2;
            }

            try {
                execute_repack (target, input_path, output_path);
                return 0;
            } catch (GLib.Error e) {
                stderr.printf ("Error: repack failed: %s\n", e.message);
                return 1;
            }
        }

        public static void execute_repack (string target, string input_path, string output_path) throws GLib.Error {
            var reader = new Sulimo.GgufReader ();
            reader.parse_file (input_path);

            int src_fd = Sulimo.StorageC.open_buffered (input_path, 0 /* O_RDONLY */, 0);
            if (src_fd < 0) {
                throw new GLib.IOError.FAILED ("Failed to open input '%s' (err=%d)", input_path, src_fd);
            }

            /* O_RDWR | O_CREAT | O_TRUNC = 0x242 */
            int dst_fd = Sulimo.StorageC.open_buffered (output_path, 0x242, 0644);
            if (dst_fd < 0) {
                Sulimo.StorageC.close (src_fd);
                throw new GLib.IOError.FAILED ("Failed to open output '%s' (err=%d)", output_path, dst_fd);
            }

            try {
                /* Do NOT set FS_NOCOW_FL on BTRFS: it disables CoW/reflinking and breaks FICLONERANGE */
                Sulimo.FsType fs = Sulimo.StorageC.statfs_type (output_path);

                uint32 dio_align = Sulimo.StorageC.statx_dio_align (dst_fd, output_path);
                if (dio_align == 0) {
                    dio_align = 4096U;
                }

                uint32 n_tensors = reader.tensor_count;
                uint64[] out_rel_offsets = new uint64[n_tensors];
                uint64[] out_alloc_sizes = new uint64[n_tensors];
                uint32[] out_row_strides = new uint32[n_tensors];
                bool[] is_q4k_repack = new bool[n_tensors];

                uint64 cur_rel_off = 0;
                for (uint32 i = 0; i < n_tensors; i++) {
                    unowned Sulimo.GgufTensorEntry? entry = reader.get_tensor (i);
                    if (entry == null) {
                        continue;
                    }
                    cur_rel_off = GgufWriterHelper.align_up (cur_rel_off, dio_align);
                    out_rel_offsets[i] = cur_rel_off;

                    if (entry.raw_ggml_type == 12U && entry.desc.ne[0] >= 256) {
                        is_q4k_repack[i] = true;
                        uint64 blocks_per_row = entry.desc.ne[0] / 256ULL;
                        uint64 raw_row_bytes = blocks_per_row * 144ULL;
                        uint64 padded_row_bytes = raw_row_bytes + Sulimo.ANTI_4K_PAD_BYTES;
                        uint64 rows = entry.desc.ne[1] * entry.desc.ne[2] * entry.desc.ne[3];
                        out_row_strides[i] = (uint32) padded_row_bytes;
                        out_alloc_sizes[i] = rows * padded_row_bytes;
                    } else {
                        is_q4k_repack[i] = false;
                        out_row_strides[i] = 0;
                        out_alloc_sizes[i] = entry.desc.size_bytes;
                    }

                    cur_rel_off += out_alloc_sizes[i];
                }

                /* Build GGUF v3 header + preserved KV metadata + Sulimo KV + tensor info table */
                var hdr = new GLib.ByteArray ();
                GgufWriterHelper.append_u32 (hdr, Sulimo.GgufReader.GGUF_MAGIC);
                GgufWriterHelper.append_u32 (hdr, 3); /* GGUF v3 */
                GgufWriterHelper.append_u64 (hdr, (uint64) n_tensors);

                uint64 orig_kv_bytes_len = (reader.kv_end_offset > 24ULL) ? (reader.kv_end_offset - 24ULL) : 0ULL;
                uint64 extra_kv = 2ULL; /* sulimo.repack_target + sulimo.anti4k_pad_bytes */
                bool has_align_kv = false;
                uint8[]? orig_kv_buf = null;
                if (orig_kv_bytes_len > 0ULL && orig_kv_bytes_len <= 256ULL * 1024ULL * 1024ULL) {
                    orig_kv_buf = new uint8[orig_kv_bytes_len];
                    ssize_t kvr = Sulimo.StorageC.pread_exact (src_fd, orig_kv_buf, (size_t) orig_kv_bytes_len, 24ULL);
                    if (kvr == (ssize_t) orig_kv_bytes_len) {
                        /* Patch general.alignment u32 if present so GgufReader uses dio_align */
                        uint8[] needle = "general.alignment".data;
                        for (size_t p = 0; p + 8 + needle.length + 8 <= orig_kv_buf.length; p++) {
                            if (orig_kv_buf[p] == (uint8) needle.length &&
                                GLib.Memory.cmp (&orig_kv_buf[p + 8], needle, needle.length) == 0) {
                                size_t val_off = p + 8 + needle.length + 4;
                                orig_kv_buf[val_off + 0] = (uint8) (dio_align & 0xFF);
                                orig_kv_buf[val_off + 1] = (uint8) ((dio_align >> 8) & 0xFF);
                                orig_kv_buf[val_off + 2] = (uint8) ((dio_align >> 16) & 0xFF);
                                orig_kv_buf[val_off + 3] = (uint8) ((dio_align >> 24) & 0xFF);
                                has_align_kv = true;
                                break;
                            }
                        }
                    } else {
                        orig_kv_buf = null;
                    }
                }
                if (!has_align_kv) {
                    extra_kv++;
                }

                if (orig_kv_buf != null) {
                    GgufWriterHelper.append_u64 (hdr, reader.kv_count_raw + extra_kv);
                    hdr.append (orig_kv_buf);
                    if (!has_align_kv) {
                        GgufWriterHelper.append_kv_u32 (hdr, "general.alignment", dio_align);
                    }
                    GgufWriterHelper.append_kv_string (hdr, "sulimo.repack_target", target);
                    GgufWriterHelper.append_kv_u32 (hdr, "sulimo.anti4k_pad_bytes", Sulimo.ANTI_4K_PAD_BYTES);
                } else {
                    uint64 kv_count = 4;
                    if (reader.layer_count > 0) kv_count++;
                    if (reader.context_length > 0) kv_count++;
                    if (reader.embedding_length > 0) kv_count++;
                    if (reader.head_count > 0) kv_count++;
                    if (reader.head_count_kv > 0) kv_count++;
                    GgufWriterHelper.append_u64 (hdr, kv_count);

                    string arch = (reader.architecture != "") ? reader.architecture : "llama";
                    GgufWriterHelper.append_kv_string (hdr, "general.architecture", arch);
                    GgufWriterHelper.append_kv_u32 (hdr, "general.alignment", dio_align);
                    GgufWriterHelper.append_kv_string (hdr, "sulimo.repack_target", target);
                    GgufWriterHelper.append_kv_u32 (hdr, "sulimo.anti4k_pad_bytes", Sulimo.ANTI_4K_PAD_BYTES);

                    if (reader.layer_count > 0) {
                        GgufWriterHelper.append_kv_u32 (hdr, "%s.block_count".printf (arch), reader.layer_count);
                    }
                    if (reader.context_length > 0) {
                        GgufWriterHelper.append_kv_u32 (hdr, "%s.context_length".printf (arch), reader.context_length);
                    }
                    if (reader.embedding_length > 0) {
                        GgufWriterHelper.append_kv_u32 (hdr, "%s.embedding_length".printf (arch), reader.embedding_length);
                    }
                    if (reader.head_count > 0) {
                        GgufWriterHelper.append_kv_u32 (hdr, "%s.attention.head_count".printf (arch), reader.head_count);
                    }
                    if (reader.head_count_kv > 0) {
                        GgufWriterHelper.append_kv_u32 (hdr, "%s.attention.head_count_kv".printf (arch), reader.head_count_kv);
                    }
                }

                for (uint32 i = 0; i < n_tensors; i++) {
                    unowned Sulimo.GgufTensorEntry? entry = reader.get_tensor (i);
                    if (entry == null) {
                        continue;
                    }
                    GgufWriterHelper.append_str (hdr, entry.name);
                    uint32 n_dims = 4;
                    while (n_dims > 1 && entry.desc.ne[n_dims - 1] <= 1) {
                        n_dims--;
                    }
                    GgufWriterHelper.append_u32 (hdr, n_dims);
                    for (uint32 d = 0; d < n_dims; d++) {
                        GgufWriterHelper.append_u64 (hdr, entry.desc.ne[d]);
                    }
                    GgufWriterHelper.append_u32 (hdr, entry.raw_ggml_type);
                    GgufWriterHelper.append_u64 (hdr, out_rel_offsets[i]);
                }

                uint64 tensor_data_offset = GgufWriterHelper.align_up ((uint64) hdr.len, dio_align);
                uint64 total_out_size = tensor_data_offset + GgufWriterHelper.align_up (cur_rel_off, dio_align);

                if (fs == Sulimo.FsType.EXT4 && total_out_size > 0) {
                    Sulimo.StorageC.fallocate_contiguous (dst_fd, 0, total_out_size);
                } else if (total_out_size > 0) {
                    Sulimo.StorageC.ftruncate (dst_fd, total_out_size);
                }

                /* Pad header to tensor_data_offset */
                while ((uint64) hdr.len < tensor_data_offset) {
                    GgufWriterHelper.append_u8 (hdr, 0);
                }

                ssize_t hw = Sulimo.StorageC.pwrite_exact (dst_fd, hdr.data, hdr.len, 0);
                if (hw != (ssize_t) hdr.len) {
                    throw new GLib.IOError.FAILED ("Failed writing GGUF header to '%s'", output_path);
                }

                uint64 q4k_repacked_count = 0;
                uint64 reflinked_bytes = 0;

                for (uint32 i = 0; i < n_tensors; i++) {
                    unowned Sulimo.GgufTensorEntry? entry = reader.get_tensor (i);
                    if (entry == null || entry.desc.size_bytes == 0) {
                        continue;
                    }

                    uint64 dst_abs_off = tensor_data_offset + out_rel_offsets[i];

                    if (is_q4k_repack[i]) {
                        uint64 rows = entry.desc.ne[1] * entry.desc.ne[2] * entry.desc.ne[3];
                        uint64 raw_row_bytes = (entry.desc.ne[0] / 256ULL) * 144ULL;
                        uint64 stride_bytes = (uint64) out_row_strides[i];
                        uint8[] row_buf = new uint8[stride_bytes];

                        for (uint64 r = 0; r < rows; r++) {
                            ssize_t nr = Sulimo.StorageC.pread_exact (
                                src_fd,
                                row_buf,
                                (size_t) raw_row_bytes,
                                entry.desc.offset + r * raw_row_bytes
                            );
                            if (nr != (ssize_t) raw_row_bytes) {
                                throw new GLib.IOError.FAILED ("Short read repacking tensor '%s'", entry.name);
                            }
                            GLib.Memory.set (&row_buf[raw_row_bytes], 0, Sulimo.ANTI_4K_PAD_BYTES);
                            ssize_t nw = Sulimo.StorageC.pwrite_exact (
                                dst_fd,
                                row_buf,
                                (size_t) stride_bytes,
                                dst_abs_off + r * stride_bytes
                            );
                            if (nw != (ssize_t) stride_bytes) {
                                throw new GLib.IOError.FAILED ("Short write repacking tensor '%s'", entry.name);
                            }
                        }
                        q4k_repacked_count++;
                    } else {
                        /* On BTRFS, try zero-copy FICLONERANGE for 4K-aligned unchanged tensors */
                        bool cloned = false;
                        if (fs == Sulimo.FsType.BTRFS &&
                            (entry.desc.offset % dio_align) == 0 &&
                            (dst_abs_off % dio_align) == 0 &&
                            (entry.desc.size_bytes % dio_align) == 0) {
                            if (Sulimo.StorageC.ficlonerange (
                                    src_fd, entry.desc.offset,
                                    dst_fd, dst_abs_off,
                                    entry.desc.size_bytes) == 0) {
                                cloned = true;
                                reflinked_bytes += entry.desc.size_bytes;
                            }
                        }

                        if (!cloned) {
                            GgufWriterHelper.copy_span (src_fd, entry.desc.offset, dst_fd, dst_abs_off, entry.desc.size_bytes);
                        }
                    }
                }

                stdout.printf (
                    "Repacked '%s' -> '%s' (target=%s, tensors=%u, q4k_anti4k=%llu, dio_align=%u, fs=%s, reflinked=%llu B)\n",
                    input_path,
                    output_path,
                    target,
                    n_tensors,
                    q4k_repacked_count,
                    dio_align,
                    fs.to_string (),
                    reflinked_bytes
                );
            } finally {
                Sulimo.StorageC.close (src_fd);
                Sulimo.StorageC.close (dst_fd);
            }
        }
    }
}
