namespace Sulimo {
    public enum KvQuantFormat {
        Q8_0,
        Q4_0
    }

    public class RadixKvNode : GLib.Object {
        public int32 token_id;
        public uint32 kv_slot_offset;
        public uint64 last_access_ns;
        public uint8[]? kv_payload;
        public RadixKvNode? parent;
        public GLib.HashTable<int, RadixKvNode> children;

        public RadixKvNode (int32 token_id, uint32 slot_offset, RadixKvNode? parent) {
            this.token_id = token_id;
            this.kv_slot_offset = slot_offset;
            this.last_access_ns = StorageC.monotonic_ns ();
            this.parent = parent;
            this.children = new GLib.HashTable<int, RadixKvNode> (GLib.direct_hash, GLib.direct_equal);
        }
    }

    /**
     * Radix Tree KV-Cache (Q8_0 / Q4_0) with Token-Level Prefix Rollback
     * and filesystem-aware persistence (fallocate on EXT4, FS_NOCOW_FL + FICLONERANGE on BTRFS).
     */
    public class PrefixKvCache : GLib.Object {
        public const uint8 SKVC_FORMAT_VERSION = 2;

        public KvQuantFormat quant_format { get; private set; }
        public uint32 bytes_per_token_kv { get; private set; }
        public uint32 max_context_tokens { get; private set; default = 32768; }
        public uint32 total_cached_tokens { get; private set; default = 0; }
        public uint32 free_slot_count {
            get { return (uint32) _free_slots.length; }
        }

        private RadixKvNode _root;
        private uint32 _next_slot = 0;
        private GLib.Array<uint32> _free_slots;

        public PrefixKvCache (
            KvQuantFormat format = KvQuantFormat.Q8_0,
            uint32 bytes_per_token = 4096,
            uint32 max_context = 32768
        ) {
            this.quant_format = format;
            this.bytes_per_token_kv = (bytes_per_token > 0) ? bytes_per_token : 4096U;
            this.max_context_tokens = (max_context > 0) ? max_context : 32768U;
            this._root = new RadixKvNode (-1, 0, null);
            this._free_slots = new GLib.Array<uint32> (false, false, sizeof (uint32));
        }

        private uint32 alloc_slot () {
            if (_free_slots.length > 0) {
                uint last = _free_slots.length - 1;
                uint32 slot = _free_slots.index (last);
                _free_slots.remove_index (last);
                return slot;
            }
            return _next_slot++;
        }

        public uint32 insert_prefix (int32[] tokens, uint8[]? kv_data = null) {
            RadixKvNode cur = _root;
            uint32 matched = 0;
            size_t payload_off = 0;

            for (int i = 0; i < tokens.length; i++) {
                int key = (int) tokens[i];
                unowned RadixKvNode? child = cur.children.lookup (key);
                if (child != null) {
                    child.last_access_ns = StorageC.monotonic_ns ();
                    cur = child;
                    matched++;
                } else {
                    var node = new RadixKvNode (tokens[i], alloc_slot (), cur);
                    if (kv_data != null && payload_off + bytes_per_token_kv <= kv_data.length) {
                        node.kv_payload = kv_data[payload_off : payload_off + bytes_per_token_kv];
                    }
                    cur.children.insert (key, node);
                    cur = node;
                    total_cached_tokens++;
                }
                payload_off += bytes_per_token_kv;
            }
            return matched;
        }

        public uint32 lookup_longest_prefix (int32[] tokens, out RadixKvNode? out_leaf) {
            RadixKvNode cur = _root;
            uint32 matched = 0;
            for (int i = 0; i < tokens.length; i++) {
                unowned RadixKvNode? child = cur.children.lookup ((int) tokens[i]);
                if (child == null) {
                    break;
                }
                child.last_access_ns = StorageC.monotonic_ns ();
                cur = child;
                matched++;
            }
            out_leaf = cur;
            return matched;
        }

        /**
         * Token-Level Prefix Rollback: preserves the longest matching prefix of `tokens`
         * and prunes divergent suffix branches beneath the divergence point.
         */
        public uint32 rollback_to_prefix (int32[] tokens) {
            RadixKvNode? branch_root = null;
            uint32 matched = lookup_longest_prefix (tokens, out branch_root);
            if (branch_root != null) {
                uint32 pruned = reclaim_children_recursive (branch_root);
                branch_root.children.remove_all ();
                if (total_cached_tokens >= pruned) {
                    total_cached_tokens -= pruned;
                } else {
                    total_cached_tokens = 0;
                }
            }
            return matched;
        }

        public void clear () {
            _root.children.remove_all ();
            total_cached_tokens = 0;
            _next_slot = 0;
            if (_free_slots.length > 0) {
                _free_slots.remove_range (0, _free_slots.length);
            }
        }

        /**
         * Persists KV cache (header + Radix tree structure + token IDs + payloads)
         * to disk using buffered I/O with fallocate (EXT4) or FS_NOCOW_FL (BTRFS).
         */
        public bool save_to_file (string path, FsType fs_hint = FsType.UNKNOWN) throws GLib.Error {
            FsType fs = (fs_hint != FsType.UNKNOWN) ? fs_hint : StorageC.statfs_type (path);

            /* O_WRONLY | O_CREAT | O_TRUNC = 0x241 */
            int fd = StorageC.open_buffered (path, 0x241, 0644);
            if (fd < 0) {
                throw new GLib.IOError.FAILED ("Failed to open KV cache file '%s' (err=%d)", path, fd);
            }

            try {
                if (fs == FsType.BTRFS) {
                    StorageC.set_btrfs_nocow (fd);
                }

                uint64 header_bytes = 16ULL;
                uint64 node_meta_bytes = ((uint64) total_cached_tokens + 1ULL) * 16ULL;
                uint64 payload_bytes = (uint64) total_cached_tokens * (uint64) bytes_per_token_kv;
                uint64 total_bytes = header_bytes + node_meta_bytes + payload_bytes;

                if (fs == FsType.EXT4 && total_bytes > 0) {
                    StorageC.fallocate_contiguous (fd, 0, total_bytes);
                }

                uint8[] hdr = new uint8[16];
                /* Magic "SKVC" */
                hdr[0] = 'S'; hdr[1] = 'K'; hdr[2] = 'V'; hdr[3] = 'C';
                hdr[4] = (uint8) quant_format;
                hdr[5] = SKVC_FORMAT_VERSION;
                uint32 count = total_cached_tokens;
                GLib.Memory.copy (&hdr[8], &count, 4);
                uint32 bpt = bytes_per_token_kv;
                GLib.Memory.copy (&hdr[12], &bpt, 4);

                ssize_t w = StorageC.pwrite_exact (fd, hdr, 16, 0);
                if (w != 16) {
                    throw new GLib.IOError.FAILED ("Failed writing KV cache header");
                }

                uint64 offset = 16;
                write_subtree_recursive (_root, fd, ref offset);
                return true;
            } finally {
                StorageC.close (fd);
            }
        }

        /**
         * Restores a persisted Radix KV-cache tree from a "SKVC" file.
         */
        public bool load_from_file (string path) throws GLib.Error {
            int fd = StorageC.open_buffered (path, 0 /* O_RDONLY */, 0);
            if (fd < 0) {
                throw new GLib.IOError.FAILED ("Failed to open KV cache file '%s' (err=%d)", path, fd);
            }

            try {
                uint64 fsize = StorageC.file_size (fd);
                if (fsize < 32) {
                    throw new GLib.IOError.INVALID_DATA ("KV cache file too small");
                }

                uint8[] hdr = new uint8[16];
                ssize_t r = StorageC.pread_exact (fd, hdr, 16, 0);
                if (r != 16) {
                    throw new GLib.IOError.FAILED ("Failed reading KV cache header");
                }
                if (hdr[0] != 'S' || hdr[1] != 'K' || hdr[2] != 'V' || hdr[3] != 'C') {
                    throw new GLib.IOError.INVALID_DATA ("Invalid KV cache magic");
                }
                if (hdr[5] != SKVC_FORMAT_VERSION) {
                    throw new GLib.IOError.INVALID_DATA ("Unsupported KV cache version %u", hdr[5]);
                }

                KvQuantFormat fmt = (hdr[4] == (uint8) KvQuantFormat.Q4_0)
                    ? KvQuantFormat.Q4_0
                    : KvQuantFormat.Q8_0;
                uint32 expected_tokens = 0;
                uint32 bpt = 0;
                GLib.Memory.copy (&expected_tokens, &hdr[8], 4);
                GLib.Memory.copy (&bpt, &hdr[12], 4);
                if (bpt == 0 || bpt > 16U * 1024U * 1024U) {
                    throw new GLib.IOError.INVALID_DATA ("Invalid bytes_per_token_kv=%u", bpt);
                }

                clear ();
                quant_format = fmt;
                bytes_per_token_kv = bpt;

                uint64 offset = 16;
                uint32 loaded_tokens = 0;
                uint32 max_slot = 0;
                _root = read_subtree_recursive (fd, fsize, ref offset, null, 0, ref loaded_tokens, ref max_slot);
                total_cached_tokens = loaded_tokens;
                _next_slot = (loaded_tokens > 0) ? (max_slot + 1) : 0;
                return true;
            } finally {
                StorageC.close (fd);
            }
        }

        /**
         * Zero-copy BTRFS reflink snapshot of a persisted KV cache branch.
         */
        public static bool clone_branch (string src_path, string dst_path) {
            int src_fd = StorageC.open_direct (src_path, 0 /* O_RDONLY */, 0);
            if (src_fd < 0) {
                return false;
            }
            uint64 fsize = StorageC.file_size (src_fd);
            int dst_fd = StorageC.open_direct (dst_path, 0x241 /* O_WRONLY|O_CREAT|O_TRUNC */, 0644);
            if (dst_fd < 0) {
                StorageC.close (src_fd);
                return false;
            }
            int rc = StorageC.ficlonerange (src_fd, 0, dst_fd, 0, fsize);
            StorageC.close (dst_fd);
            StorageC.close (src_fd);
            return rc == 0;
        }

        private void write_subtree_recursive (RadixKvNode node, int fd, ref uint64 offset) throws GLib.Error {
            uint32 payload_len = (node.kv_payload != null) ? (uint32) node.kv_payload.length : 0U;
            uint32 child_count = (uint32) node.children.size ();

            uint8[] rec = new uint8[16];
            GLib.Memory.copy (&rec[0], &node.token_id, 4);
            GLib.Memory.copy (&rec[4], &node.kv_slot_offset, 4);
            GLib.Memory.copy (&rec[8], &payload_len, 4);
            GLib.Memory.copy (&rec[12], &child_count, 4);

            ssize_t rw = StorageC.pwrite_exact (fd, rec, 16, offset);
            if (rw != 16) {
                throw new GLib.IOError.FAILED ("Failed writing KV node record");
            }
            offset += 16;

            if (payload_len > 0 && node.kv_payload != null) {
                ssize_t pw = StorageC.pwrite_exact (fd, node.kv_payload, payload_len, offset);
                if (pw != (ssize_t) payload_len) {
                    throw new GLib.IOError.FAILED ("Failed writing KV node payload");
                }
                offset += (uint64) payload_len;
            }

            var iter = GLib.HashTableIter<int, RadixKvNode> (node.children);
            unowned RadixKvNode? child = null;
            while (iter.next (null, out child)) {
                if (child != null) {
                    write_subtree_recursive (child, fd, ref offset);
                }
            }
        }

        private RadixKvNode read_subtree_recursive (
            int fd,
            uint64 fsize,
            ref uint64 offset,
            RadixKvNode? parent,
            uint32 depth,
            ref uint32 loaded_tokens,
            ref uint32 max_slot
        ) throws GLib.Error {
            if (depth > 65536U) {
                throw new GLib.IOError.INVALID_DATA ("KV cache tree depth exceeds limit");
            }
            if (offset + 16ULL > fsize) {
                throw new GLib.IOError.INVALID_DATA ("Truncated KV cache node record");
            }

            uint8[] rec = new uint8[16];
            ssize_t rr = StorageC.pread_exact (fd, rec, 16, offset);
            if (rr != 16) {
                throw new GLib.IOError.FAILED ("Failed reading KV node record");
            }
            offset += 16;

            int32 tok_id = 0;
            uint32 slot_off = 0;
            uint32 payload_len = 0;
            uint32 child_count = 0;
            GLib.Memory.copy (&tok_id, &rec[0], 4);
            GLib.Memory.copy (&slot_off, &rec[4], 4);
            GLib.Memory.copy (&payload_len, &rec[8], 4);
            GLib.Memory.copy (&child_count, &rec[12], 4);

            if (payload_len > bytes_per_token_kv || offset + (uint64) payload_len > fsize) {
                throw new GLib.IOError.INVALID_DATA ("Invalid KV node payload length");
            }

            var node = new RadixKvNode (tok_id, slot_off, parent);
            if (payload_len > 0) {
                uint8[] payload = new uint8[payload_len];
                ssize_t pr = StorageC.pread_exact (fd, payload, payload_len, offset);
                if (pr != (ssize_t) payload_len) {
                    throw new GLib.IOError.FAILED ("Failed reading KV node payload");
                }
                offset += (uint64) payload_len;
                node.kv_payload = payload;
            }

            if (parent != null) {
                loaded_tokens++;
                if (slot_off > max_slot) {
                    max_slot = slot_off;
                }
            }

            for (uint32 c = 0; c < child_count; c++) {
                RadixKvNode child = read_subtree_recursive (
                    fd,
                    fsize,
                    ref offset,
                    node,
                    depth + 1,
                    ref loaded_tokens,
                    ref max_slot
                );
                node.children.insert ((int) child.token_id, child);
            }
            return node;
        }

        private uint32 reclaim_children_recursive (RadixKvNode node) {
            uint32 count = 0;
            var iter = GLib.HashTableIter<int, RadixKvNode> (node.children);
            unowned RadixKvNode? child = null;
            while (iter.next (null, out child)) {
                if (child != null) {
                    uint32 slot = child.kv_slot_offset;
                    _free_slots.append_val (slot);
                    count += 1 + reclaim_children_recursive (child);
                }
            }
            return count;
        }
    }
}
