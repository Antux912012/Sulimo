namespace Sulimo {
    public errordomain GgufError {
        IO_ERROR,
        INVALID_MAGIC,
        UNSUPPORTED_VERSION,
        OVERFLOW,
        OUT_OF_BOUNDS,
        MALFORMED
    }

    public class GgufTensorEntry : GLib.Object {
        public string name;
        public TensorDesc desc;
        public uint32 raw_ggml_type;
        public uint64 block_elems;
        public uint64 type_bytes;

        public GgufTensorEntry (
            string name,
            TensorDesc desc,
            uint32 raw_ggml_type = 0,
            uint64 block_elems = 1,
            uint64 type_bytes = 4
        ) {
            this.name = name;
            this.desc = desc;
            this.raw_ggml_type = raw_ggml_type;
            this.block_elems = block_elems;
            this.type_bytes = type_bytes;
        }
    }

    /**
     * GGUF v2/v3 parser with strict bounds and integer-overflow validation
     * before any mmap or tensor read.
     */
    public class GgufReader : GLib.Object {
        public const uint32 GGUF_MAGIC = 0x46554747U; /* "GGUF" LE */
        public const uint64 MAX_TENSOR_COUNT = 1000000ULL;
        public const uint64 MAX_KV_COUNT = 1000000ULL;
        public const uint64 MAX_STRING_LEN = 65536ULL;
        public const uint32 MAX_ARRAY_DEPTH = 16U;

        public string file_path { get; private set; default = ""; }
        public uint64 file_size { get; private set; default = 0; }
        public uint32 version { get; private set; default = 0; }
        public uint32 alignment { get; private set; default = 32; }
        public uint64 kv_count_raw { get; private set; default = 0; }
        public uint64 kv_end_offset { get; private set; default = 24; }
        public uint64 tensor_data_offset { get; private set; default = 0; }
        public uint32 anti4k_pad_bytes { get; private set; default = 0; }

        public string architecture { get; private set; default = "unknown"; }
        public uint32 layer_count { get; private set; default = 0; }
        public uint32 expert_count { get; private set; default = 0; }
        public uint32 active_expert_count { get; private set; default = 0; }
        public uint32 context_length { get; private set; default = 0; }
        public uint32 embedding_length { get; private set; default = 0; }
        public uint32 head_count { get; private set; default = 0; }
        public uint32 head_count_kv { get; private set; default = 0; }
        public uint32 feed_forward_length { get; private set; default = 0; }
        public float rope_freq_base { get; private set; default = 10000.0f; }
        public float rms_norm_eps { get; private set; default = 1e-5f; }
        public uint32 vocab_size { get; private set; default = 0; }

        public string[] tokens { get; private set; default = {}; }
        public string[] merges { get; private set; default = {}; }
        public uint32 bos_token_id { get; private set; default = 0; }
        public uint32 eos_token_id { get; private set; default = 0; }
        public string chat_template { get; private set; default = ""; }

        private GLib.GenericArray<GgufTensorEntry> _tensors;
        private GLib.HashTable<string, int> _name_index;

        public uint32 tensor_count {
            get { return (uint32) _tensors.length; }
        }

        public GgufReader () {
            _tensors = new GLib.GenericArray<GgufTensorEntry> ();
            _name_index = new GLib.HashTable<string, int> (GLib.str_hash, GLib.str_equal);
        }

        public static bool checked_add_u64 (uint64 a, uint64 b, out uint64 res) {
            if (a > uint64.MAX - b) {
                res = 0;
                return false;
            }
            res = a + b;
            return true;
        }

        public static bool checked_mul_u64 (uint64 a, uint64 b, out uint64 res) {
            if (a != 0 && b > uint64.MAX / a) {
                res = 0;
                return false;
            }
            res = a * b;
            return true;
        }

        public unowned GgufTensorEntry? get_tensor (uint32 idx) {
            if (idx >= _tensors.length) {
                return null;
            }
            return _tensors.get ((uint) idx);
        }

        public unowned GgufTensorEntry? find_tensor (string name) {
            if (!_name_index.contains (name)) {
                return null;
            }
            int idx = _name_index.lookup (name);
            return _tensors.get ((uint) idx);
        }

        public void parse_file (string path) throws GLib.Error {
            _tensors.remove_range (0, _tensors.length);
            _name_index.remove_all ();
            file_path = path;
            alignment = 32;
            anti4k_pad_bytes = 0;
            architecture = "unknown";
            layer_count = 0;
            expert_count = 0;
            active_expert_count = 0;
            context_length = 0;
            embedding_length = 0;
            head_count = 0;
            head_count_kv = 0;
            feed_forward_length = 0;
            rope_freq_base = 10000.0f;
            rms_norm_eps = 1e-5f;
            vocab_size = 0;
            tokens = {};
            merges = {};
            bos_token_id = 0;
            eos_token_id = 0;
            chat_template = "";

            GLib.FileInputStream stream;
            try {
                stream = GLib.File.new_for_path (path).read ();
            } catch (GLib.Error e) {
                throw new GgufError.IO_ERROR ("Failed to open GGUF file '%s': %s", path, e.message);
            }

            var info = stream.query_info (GLib.FileAttribute.STANDARD_SIZE, null);
            int64 signed_size = info.get_size ();
            if (signed_size < 24) {
                throw new GgufError.OUT_OF_BOUNDS ("File too small for GGUF header");
            }
            file_size = (uint64) signed_size;

            var dis = new GLib.DataInputStream (stream);
            dis.set_byte_order (GLib.DataStreamByteOrder.LITTLE_ENDIAN);

            uint64 cursor = 0;

            uint32 magic = read_u32 (dis, ref cursor);
            if (magic != GGUF_MAGIC) {
                throw new GgufError.INVALID_MAGIC ("Invalid GGUF magic: 0x%08x", magic);
            }

            uint32 ver = read_u32 (dis, ref cursor);
            if (ver != 2 && ver != 3) {
                throw new GgufError.UNSUPPORTED_VERSION ("Unsupported GGUF version: %u", ver);
            }
            version = ver;

            uint64 n_tensors = read_u64 (dis, ref cursor);
            uint64 n_kv = read_u64 (dis, ref cursor);
            kv_count_raw = n_kv;
            if (n_tensors > MAX_TENSOR_COUNT || n_kv > MAX_KV_COUNT) {
                throw new GgufError.OUT_OF_BOUNDS ("GGUF header counts exceed safety limits");
            }

            for (uint64 i = 0; i < n_kv; i++) {
                string key = read_gguf_string (dis, ref cursor);
                uint32 vtype = read_u32 (dis, ref cursor);
                parse_metadata_value (dis, ref cursor, key, vtype);
            }
            kv_end_offset = cursor;

            /* Validate n_tensors against remaining file_size before allocating arrays
             * (minimum 32 bytes per tensor entry: 8B name_len + 4B n_dims + 8B ne[0] + 4B type + 8B offset) */
            uint64 min_tensor_bytes = 0;
            if (!checked_mul_u64 (n_tensors, 32ULL, out min_tensor_bytes) ||
                min_tensor_bytes > file_size - cursor) {
                throw new GgufError.OUT_OF_BOUNDS ("GGUF n_tensors %llu exceeds remaining file size", n_tensors);
            }

            /* Parse tensor info table before computing tensor_data_offset */
            var raw_names = new string[n_tensors];
            var raw_descs = new TensorDesc[n_tensors];
            var raw_ggml_types = new uint32[n_tensors];
            var raw_block_elems = new uint64[n_tensors];
            var raw_type_bytes = new uint64[n_tensors];

            for (uint64 i = 0; i < n_tensors; i++) {
                string tname = read_gguf_string (dis, ref cursor);
                uint32 n_dims = read_u32 (dis, ref cursor);
                if (n_dims == 0 || n_dims > 4) {
                    throw new GgufError.MALFORMED ("Invalid tensor n_dims=%u for '%s'", n_dims, tname);
                }

                TensorDesc desc = TensorDesc ();
                for (uint32 d = 0; d < 4; d++) {
                    if (d < n_dims) {
                        uint64 dim = read_u64 (dis, ref cursor);
                        if (dim == 0) {
                            throw new GgufError.MALFORMED ("Tensor '%s' has zero dimension at axis %u", tname, d);
                        }
                        desc.ne[d] = dim;
                    } else {
                        desc.ne[d] = 1ULL;
                    }
                }

                uint32 ggml_type = read_u32 (dis, ref cursor);
                uint64 rel_offset = read_u64 (dis, ref cursor);

                uint64 b_elems = 1;
                uint64 t_bytes = 4;
                desc.quant_type = map_ggml_type (ggml_type, out b_elems, out t_bytes);
                desc.offset = rel_offset;
                parse_layer_and_expert (tname, ref desc);

                uint32 row_pad = 0;
                if (ggml_type == 12U && anti4k_pad_bytes > 0U && desc.ne[0] >= b_elems) {
                    row_pad = anti4k_pad_bytes;
                    desc.flags |= TensorFlags.ANTI_4K_PADDED;
                }

                desc.size_bytes = compute_tensor_bytes_checked (b_elems, t_bytes, row_pad, desc);
                compute_strides (ref desc, b_elems, t_bytes, row_pad);

                raw_names[i] = tname;
                raw_descs[i] = desc;
                raw_ggml_types[i] = ggml_type;
                raw_block_elems[i] = b_elems;
                raw_type_bytes[i] = t_bytes;
            }

            /* Align tensor_data_offset */
            uint64 align_val = (alignment > 0) ? (uint64) alignment : 32ULL;
            uint64 rem = cursor % align_val;
            uint64 data_off = cursor;
            if (rem != 0) {
                if (!checked_add_u64 (cursor, align_val - rem, out data_off)) {
                    throw new GgufError.OVERFLOW ("Overflow aligning tensor_data_offset");
                }
            }
            if (data_off > file_size) {
                throw new GgufError.OUT_OF_BOUNDS ("tensor_data_offset exceeds file_size");
            }
            tensor_data_offset = data_off;

            /* Strict bounds & overflow validation for every tensor */
            for (uint64 i = 0; i < n_tensors; i++) {
                TensorDesc desc = raw_descs[i];
                uint64 abs_off = 0;
                if (!checked_add_u64 (tensor_data_offset, desc.offset, out abs_off)) {
                    throw new GgufError.OVERFLOW ("Tensor '%s' offset overflow", raw_names[i]);
                }
                uint64 end_off = 0;
                if (!checked_add_u64 (abs_off, desc.size_bytes, out end_off)) {
                    throw new GgufError.OVERFLOW ("Tensor '%s' size overflow", raw_names[i]);
                }
                if (end_off > file_size) {
                    throw new GgufError.OUT_OF_BOUNDS (
                        "Tensor '%s' [%llu..%llu] exceeds file_size %llu",
                        raw_names[i],
                        abs_off,
                        end_off,
                        file_size
                    );
                }
                desc.offset = abs_off;

                int idx = (int) _tensors.length;
                _tensors.add (new GgufTensorEntry (
                    raw_names[i],
                    desc,
                    raw_ggml_types[i],
                    raw_block_elems[i],
                    raw_type_bytes[i]
                ));
                _name_index.insert (raw_names[i], idx);

                if (desc.layer_idx >= 0 && (uint32) (desc.layer_idx + 1) > layer_count) {
                    layer_count = (uint32) (desc.layer_idx + 1);
                }
            }
        }

        private void advance_checked (ref uint64 cursor, uint64 bytes) throws GLib.Error {
            uint64 next = 0;
            if (!checked_add_u64 (cursor, bytes, out next) || next > file_size) {
                throw new GgufError.OUT_OF_BOUNDS ("Unexpected EOF while parsing GGUF");
            }
            cursor = next;
        }

        private uint8 read_u8 (GLib.DataInputStream dis, ref uint64 cursor) throws GLib.Error {
            advance_checked (ref cursor, 1);
            return dis.read_byte ();
        }

        private uint16 read_u16 (GLib.DataInputStream dis, ref uint64 cursor) throws GLib.Error {
            advance_checked (ref cursor, 2);
            return dis.read_uint16 ();
        }

        private uint32 read_u32 (GLib.DataInputStream dis, ref uint64 cursor) throws GLib.Error {
            advance_checked (ref cursor, 4);
            return dis.read_uint32 ();
        }

        private uint64 read_u64 (GLib.DataInputStream dis, ref uint64 cursor) throws GLib.Error {
            advance_checked (ref cursor, 8);
            return dis.read_uint64 ();
        }

        private void skip_bytes_checked (GLib.DataInputStream dis, ref uint64 cursor, uint64 len) throws GLib.Error {
            advance_checked (ref cursor, len);
            uint64 remaining = len;
            uint8[] scratch = new uint8[4096];
            while (remaining > 0) {
                size_t chunk = (remaining > 4096) ? 4096 : (size_t) remaining;
                size_t nread = 0;
                dis.read_all (scratch[0:chunk], out nread);
                if (nread != chunk) {
                    throw new GgufError.OUT_OF_BOUNDS ("Short read skipping GGUF bytes");
                }
                remaining -= nread;
            }
        }

        private string read_gguf_string (GLib.DataInputStream dis, ref uint64 cursor) throws GLib.Error {
            uint64 len = read_u64 (dis, ref cursor);
            if (len > MAX_STRING_LEN) {
                throw new GgufError.OUT_OF_BOUNDS ("GGUF string length %llu exceeds limit", len);
            }
            advance_checked (ref cursor, len);
            if (len == 0) {
                return "";
            }
            uint8[] buf = new uint8[len + 1];
            size_t nread = 0;
            dis.read_all (buf[0:(size_t) len], out nread);
            if (nread != len) {
                throw new GgufError.OUT_OF_BOUNDS ("Short read on GGUF string");
            }
            buf[len] = 0;
            return (string) buf;
        }

        private string[] read_gguf_string_array (
            GLib.DataInputStream dis,
            ref uint64 cursor,
            uint64 count
        ) throws GLib.Error {
            if (count > MAX_KV_COUNT) {
                throw new GgufError.OUT_OF_BOUNDS ("GGUF string array count %llu exceeds limit", count);
            }
            uint64 min_bytes = 0;
            if (!checked_mul_u64 (count, 8ULL, out min_bytes) || min_bytes > file_size - cursor) {
                throw new GgufError.OUT_OF_BOUNDS ("GGUF string array exceeds remaining file size");
            }
            var arr = new string[count];
            for (uint64 i = 0; i < count; i++) {
                arr[i] = read_gguf_string (dis, ref cursor);
            }
            return arr;
        }

        private void parse_metadata_value (
            GLib.DataInputStream dis,
            ref uint64 cursor,
            string key,
            uint32 vtype
        ) throws GLib.Error {
            switch (vtype) {
                case 0: /* UINT8 */
                case 1: /* INT8 */
                case 7: /* BOOL */
                    read_u8 (dis, ref cursor);
                    break;
                case 2: /* UINT16 */
                case 3: /* INT16 */
                    read_u16 (dis, ref cursor);
                    break;
                case 4: /* UINT32 */
                case 5: /* INT32 */ {
                    uint32 v = read_u32 (dis, ref cursor);
                    apply_u32_meta (key, v);
                    break;
                }
                case 6: /* FLOAT32 */ {
                    uint32 raw = read_u32 (dis, ref cursor);
                    float fv = 0.0f;
                    GLib.Memory.copy (&fv, &raw, 4);
                    apply_f32_meta (key, fv);
                    break;
                }
                case 8: /* STRING */ {
                    string s = read_gguf_string (dis, ref cursor);
                    if (key == "general.architecture") {
                        architecture = s;
                    } else if (key == "tokenizer.chat_template") {
                        chat_template = s;
                    }
                    break;
                }
                case 9: /* ARRAY */ {
                    uint32 elem_type = read_u32 (dis, ref cursor);
                    uint64 count = read_u64 (dis, ref cursor);
                    if (key == "tokenizer.ggml.tokens" && elem_type == 8) {
                        tokens = read_gguf_string_array (dis, ref cursor, count);
                        vocab_size = (uint32) tokens.length;
                    } else if (key == "tokenizer.ggml.merges" && elem_type == 8) {
                        merges = read_gguf_string_array (dis, ref cursor, count);
                    } else {
                        if (key == "tokenizer.ggml.tokens" && count <= uint32.MAX) {
                            vocab_size = (uint32) count;
                        }
                        skip_array_elements (dis, ref cursor, elem_type, count, 0);
                    }
                    break;
                }
                case 10: /* UINT64 */
                case 11: /* INT64 */ {
                    uint64 v64 = read_u64 (dis, ref cursor);
                    if (v64 <= uint32.MAX) {
                        apply_u32_meta (key, (uint32) v64);
                    }
                    break;
                }
                case 12: /* FLOAT64 */ {
                    uint64 raw64 = read_u64 (dis, ref cursor);
                    double dv = 0.0;
                    GLib.Memory.copy (&dv, &raw64, 8);
                    apply_f32_meta (key, (float) dv);
                    break;
                }
                default:
                    throw new GgufError.MALFORMED ("Unknown GGUF metadata type %u", vtype);
            }
        }

        private void skip_array_elements (
            GLib.DataInputStream dis,
            ref uint64 cursor,
            uint32 elem_type,
            uint64 count,
            uint32 depth = 0
        ) throws GLib.Error {
            if (depth >= MAX_ARRAY_DEPTH) {
                throw new GgufError.MALFORMED ("GGUF nested array depth exceeds limit %u", MAX_ARRAY_DEPTH);
            }
            uint64 elem_sz = 0;
            switch (elem_type) {
                case 0:
                case 1:
                case 7:
                    elem_sz = 1;
                    break;
                case 2:
                case 3:
                    elem_sz = 2;
                    break;
                case 4:
                case 5:
                case 6:
                    elem_sz = 4;
                    break;
                case 10:
                case 11:
                case 12:
                    elem_sz = 8;
                    break;
                case 8:
                    for (uint64 i = 0; i < count; i++) {
                        uint64 slen = read_u64 (dis, ref cursor);
                        if (slen > MAX_STRING_LEN) {
                            throw new GgufError.OUT_OF_BOUNDS ("Array string exceeds limit");
                        }
                        skip_bytes_checked (dis, ref cursor, slen);
                    }
                    return;
                case 9:
                    for (uint64 i = 0; i < count; i++) {
                        uint32 sub_t = read_u32 (dis, ref cursor);
                        uint64 sub_c = read_u64 (dis, ref cursor);
                        skip_array_elements (dis, ref cursor, sub_t, sub_c, depth + 1);
                    }
                    return;
                default:
                    throw new GgufError.MALFORMED ("Unknown GGUF array element type %u", elem_type);
            }

            uint64 total_bytes = 0;
            if (!checked_mul_u64 (count, elem_sz, out total_bytes)) {
                throw new GgufError.OVERFLOW ("Array byte size overflow");
            }
            skip_bytes_checked (dis, ref cursor, total_bytes);
        }

        private void apply_u32_meta (string key, uint32 val) {
            if (key == "general.alignment" && val > 0) {
                alignment = val;
            } else if (key == "sulimo.anti4k_pad_bytes") {
                anti4k_pad_bytes = val;
            } else if (key == "tokenizer.ggml.bos_token_id") {
                bos_token_id = val;
            } else if (key == "tokenizer.ggml.eos_token_id") {
                eos_token_id = val;
            } else if (key.has_suffix (".block_count")) {
                layer_count = val;
            } else if (key.has_suffix (".expert_count")) {
                expert_count = val;
            } else if (key.has_suffix (".expert_used_count")) {
                active_expert_count = val;
            } else if (key.has_suffix (".context_length")) {
                context_length = val;
            } else if (key.has_suffix (".embedding_length")) {
                embedding_length = val;
            } else if (key.has_suffix (".attention.head_count")) {
                head_count = val;
            } else if (key.has_suffix (".attention.head_count_kv")) {
                head_count_kv = val;
            } else if (key.has_suffix (".feed_forward_length")) {
                feed_forward_length = val;
            }
        }

        private void apply_f32_meta (string key, float val) {
            if (key.has_suffix (".rope.freq_base")) {
                rope_freq_base = val;
            } else if (key.has_suffix (".attention.layer_norm_rms_epsilon")) {
                rms_norm_eps = val;
            }
        }

        private static QuantType map_ggml_type (
            uint32 ggml_type,
            out uint64 block_elems,
            out uint64 type_bytes
        ) throws GLib.Error {
            switch (ggml_type) {
                case 0:  /* F32 */
                    block_elems = 1;   type_bytes = 4;   return QuantType.F32;
                case 1:  /* F16 */
                    block_elems = 1;   type_bytes = 2;   return QuantType.F16;
                case 2:  /* Q4_0 */
                    block_elems = 32;  type_bytes = 18;  return (QuantType) (0x10000U + ggml_type);
                case 3:  /* Q4_1 */
                    block_elems = 32;  type_bytes = 20;  return (QuantType) (0x10000U + ggml_type);
                case 6:  /* Q5_0 */
                    block_elems = 32;  type_bytes = 22;  return (QuantType) (0x10000U + ggml_type);
                case 7:  /* Q5_1 */
                    block_elems = 32;  type_bytes = 24;  return (QuantType) (0x10000U + ggml_type);
                case 8:  /* Q8_0 */
                    block_elems = 32;  type_bytes = 34;  return QuantType.Q8_0;
                case 10: /* Q2_K */
                    block_elems = 256; type_bytes = 84;  return (QuantType) (0x10000U + ggml_type);
                case 11: /* Q3_K */
                    block_elems = 256; type_bytes = 110; return (QuantType) (0x10000U + ggml_type);
                case 12: /* Q4_K */
                    block_elems = 256; type_bytes = 144; return QuantType.Q4_K_M;
                case 13: /* Q5_K */
                    block_elems = 256; type_bytes = 176; return QuantType.Q5_K_M;
                case 14: /* Q6_K */
                    block_elems = 256; type_bytes = 210; return (QuantType) (0x10000U + ggml_type);
                case 29: /* IQ4_XS */
                    block_elems = 256; type_bytes = 136; return QuantType.IQ4_XS;
                default:
                    throw new GgufError.MALFORMED ("Unsupported GGML tensor type %u", ggml_type);
            }
        }

        private static uint64 compute_tensor_bytes_checked (
            uint64 block_elems,
            uint64 type_bytes,
            uint32 row_pad_bytes,
            TensorDesc desc
        ) throws GLib.Error {
            if (desc.ne[0] % block_elems != 0) {
                throw new GgufError.MALFORMED (
                    "Tensor dim[0]=%llu is not divisible by block_elems=%llu",
                    desc.ne[0],
                    block_elems
                );
            }

            uint64 blocks_row = desc.ne[0] / block_elems;
            uint64 raw_row_bytes = 0;
            if (!checked_mul_u64 (blocks_row, type_bytes, out raw_row_bytes)) {
                throw new GgufError.OVERFLOW ("Tensor row_bytes overflow");
            }
            uint64 row_bytes = 0;
            if (!checked_add_u64 (raw_row_bytes, (uint64) row_pad_bytes, out row_bytes)) {
                throw new GgufError.OVERFLOW ("Tensor padded row_bytes overflow");
            }

            uint64 rows_12 = 0;
            if (!checked_mul_u64 (desc.ne[1], desc.ne[2], out rows_12)) {
                throw new GgufError.OVERFLOW ("Tensor ne[1]*ne[2] overflow");
            }

            uint64 total_rows = 0;
            if (!checked_mul_u64 (rows_12, desc.ne[3], out total_rows)) {
                throw new GgufError.OVERFLOW ("Tensor total_rows overflow");
            }

            uint64 total_bytes = 0;
            if (!checked_mul_u64 (row_bytes, total_rows, out total_bytes)) {
                throw new GgufError.OVERFLOW ("Tensor total_bytes overflow");
            }
            return total_bytes;
        }

        private static void compute_strides (
            ref TensorDesc desc,
            uint64 block_elems,
            uint64 type_bytes,
            uint32 row_pad_bytes
        ) throws GLib.Error {
            uint64 blocks_row = desc.ne[0] / block_elems;
            uint64 raw_nb1 = 0;
            if (!checked_mul_u64 (blocks_row, type_bytes, out raw_nb1)) {
                throw new GgufError.OVERFLOW ("Tensor nb[1] overflow");
            }
            uint64 nb1 = 0;
            if (!checked_add_u64 (raw_nb1, (uint64) row_pad_bytes, out nb1)) {
                throw new GgufError.OVERFLOW ("Tensor padded nb[1] overflow");
            }
            uint64 nb2 = 0;
            if (!checked_mul_u64 (nb1, desc.ne[1], out nb2)) {
                throw new GgufError.OVERFLOW ("Tensor nb[2] overflow");
            }
            uint64 nb3 = 0;
            if (!checked_mul_u64 (nb2, desc.ne[2], out nb3)) {
                throw new GgufError.OVERFLOW ("Tensor nb[3] overflow");
            }

            desc.nb[0] = type_bytes;
            desc.nb[1] = nb1;
            desc.nb[2] = nb2;
            desc.nb[3] = nb3;
        }

        private static void parse_layer_and_expert (string name, ref TensorDesc desc) {
            desc.layer_idx = -1;
            desc.expert_idx = -1;
            desc.flags = TensorFlags.NONE;

            if (name.has_prefix ("blk.")) {
                string rest = name.substring (4);
                int dot = rest.index_of_char ('.');
                if (dot > 0) {
                    int64 lidx = 0;
                    if (int64.try_parse (rest.substring (0, dot), out lidx) && lidx >= 0 && lidx <= int32.MAX) {
                        desc.layer_idx = (int32) lidx;
                    }
                }
            }

            if (name.contains ("exps") || name.contains ("expert")) {
                desc.flags |= TensorFlags.MOE_EXPERT;
                string[] parts = name.split (".");
                for (int i = 0; i < parts.length - 1; i++) {
                    if (parts[i].contains ("expert") || parts[i].has_suffix ("exps")) {
                        int64 eidx = 0;
                        if (int64.try_parse (parts[i + 1], out eidx) && eidx >= 0 && eidx <= int32.MAX) {
                            desc.expert_idx = (int32) eidx;
                            break;
                        }
                    }
                }
            }
        }
    }
}
