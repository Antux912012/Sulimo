namespace SulimoOpt {
    public class MainCli {
        private static string intel_gen_name (Sulimo.IntelGen gen) {
            switch (gen) {
                case Sulimo.IntelGen.HASWELL_BROADWELL: return "Haswell/Broadwell";
                case Sulimo.IntelGen.SKYLAKE_KABY: return "Skylake/Kaby Lake";
                case Sulimo.IntelGen.COFFEE_WHISKEY: return "Coffee/Whiskey Lake";
                case Sulimo.IntelGen.ICE_TIGER: return "Ice/Tiger Lake";
                case Sulimo.IntelGen.ALDER_RAPTOR: return "Alder/Raptor Lake";
                default: return "Unknown";
            }
        }

        private static string dram_type_name (Sulimo.DramType dt) {
            switch (dt) {
                case Sulimo.DramType.UDIMM_DUAL: return "DDR4 UDIMM Dual-Channel";
                case Sulimo.DramType.UDIMM_SINGLE: return "DDR4 UDIMM Single-Channel";
                case Sulimo.DramType.SODIMM_DUAL: return "DDR4 SODIMM Dual-Channel";
                case Sulimo.DramType.SODIMM_SINGLE: return "DDR4 SODIMM Single-Channel";
                case Sulimo.DramType.DDR5_DUAL: return "DDR5 Dual-Channel";
                default: return "Unknown";
            }
        }

        private static string fs_type_name (Sulimo.FsType fs) {
            switch (fs) {
                case Sulimo.FsType.EXT4: return "EXT4";
                case Sulimo.FsType.BTRFS: return "BTRFS";
                case Sulimo.FsType.OTHER: return "OTHER";
                default: return "UNKNOWN";
            }
        }

        private static string format_simd_flags (uint32 flags) {
            var list = new GLib.GenericArray<string> ();
            if ((flags & Sulimo.SimdFlags.AVX2) != 0) list.add ("AVX2");
            if ((flags & Sulimo.SimdFlags.FMA3) != 0) list.add ("FMA3");
            if ((flags & Sulimo.SimdFlags.BMI2) != 0) list.add ("BMI2");
            if ((flags & Sulimo.SimdFlags.AVX_VNNI) != 0) list.add ("AVX-VNNI");
            if ((flags & Sulimo.SimdFlags.F16C) != 0) list.add ("F16C");
            if (list.length == 0) return "NONE";
            var sb = new GLib.StringBuilder ();
            for (int i = 0; i < list.length; i++) {
                if (i > 0) sb.append (" ");
                sb.append (list.get (i));
            }
            return sb.str;
        }

        private static string format_cpu_mask (uint64[] mask) {
            var sb = new GLib.StringBuilder ();
            bool any = false;
            for (int w = 0; w < mask.length; w++) {
                if (mask[w] != 0) {
                    if (any) sb.append (",");
                    sb.append_printf ("w%d:0x%016llx", w, mask[w]);
                    any = true;
                }
            }
            return any ? sb.str : "0x0";
        }

        private static int run_sysinfo (string? path) {
            string probe_path = (path != null && path != "") ? path : ".";
            Sulimo.HwProfile prof;
            if (Sulimo.hal_probe (probe_path, out prof) != 0) {
                stderr.printf ("Error: sulimo_hal_probe('%s') failed\n", probe_path);
                return 1;
            }

            uint8[] vk_name = new uint8[256];
            bool vk_ok = Sulimo.vk_probe (vk_name);
            vk_name[255] = 0;
            string vk_dev = vk_ok ? (string) vk_name : "unavailable";

            stdout.printf ("=== Sulimo Zero-Root Hardware & Storage Report ===\n");
            stdout.printf ("ABI Version                 : 0x%08x\n", prof.abi_version);
            stdout.printf ("Probe Path                  : %s\n", probe_path);
            stdout.printf ("Intel Generation            : %s\n", intel_gen_name (prof.intel_gen));
            stdout.printf ("SIMD Flags                  : %s (0x%02x)\n", format_simd_flags (prof.simd_flags), prof.simd_flags);
            stdout.printf ("P-Cores / E-Cores           : %u P / %u E\n", prof.p_core_count, prof.e_core_count);
            stdout.printf ("P-Core Mask                 : %s\n", format_cpu_mask (prof.p_core_mask));
            stdout.printf ("E-Core Mask                 : %s\n", format_cpu_mask (prof.e_core_mask));
            stdout.printf ("Recommended Compute Threads : %u\n", prof.recommended_compute_threads);
            stdout.printf ("DRAM Topology               : %s\n", dram_type_name (prof.dram_type));
            stdout.printf ("DRAM Bandwidth              : %.2f GB/s (%s)\n",
                           prof.dram_bandwidth_gbps,
                           prof.dram_probe_used ? "15ms probe" : "DMI");
            stdout.printf ("Filesystem                  : %s\n", fs_type_name (prof.fs_type));
            stdout.printf ("STATX_DIOALIGN              : %u bytes\n", prof.dio_align_bytes);
            stdout.printf ("io_uring                    : %s\n", prof.io_uring_available ? "available" : "fallback (preadv2)");
            stdout.printf ("FIEMAP                      : %s\n", prof.fiemap_available ? "available" : "unavailable");
            stdout.printf ("FICLONERANGE                : %s\n", prof.ficlonerange_available ? "available" : "unavailable");
            if (prof.nvme_temp_mc >= 0) {
                stdout.printf ("NVMe Temperature            : %.1f C (%d mC)\n",
                               (double) prof.nvme_temp_mc / 1000.0, prof.nvme_temp_mc);
            } else {
                stdout.printf ("NVMe Temperature            : unavailable\n");
            }
            if (prof.rapl_power_uw > 0) {
                stdout.printf ("RAPL Power                  : %.2f W (%llu uW)\n",
                               (double) prof.rapl_power_uw / 1000000.0, prof.rapl_power_uw);
            } else {
                stdout.printf ("RAPL Power                  : unavailable\n");
            }
            stdout.printf ("Vulkan ANV Eligible         : %s (%s)\n",
                           prof.igpu_vulkan_eligible ? "yes" : "no", vk_dev);
            return 0;
        }

        private static int run_bench () {
            Sulimo.HwProfile prof;
            if (Sulimo.hal_probe (".", out prof) != 0) {
                stderr.printf ("Error: hal_probe failed\n");
                return 1;
            }
            Sulimo.pin_thread_mask (prof.p_core_mask);

            stdout.printf ("=== Sulimo Micro-Benchmark Suite ===\n");
            stdout.printf ("HAL: gen=%s simd=0x%02x dram=%.2f GB/s threads=%u\n",
                           intel_gen_name (prof.intel_gen), prof.simd_flags,
                           prof.dram_bandwidth_gbps, prof.recommended_compute_threads);

            const uint32 ROWS = 1024;
            const uint32 COLS = 2048; /* 8 Q4_K super-blocks, 64 Q8_0 blocks */
            const uint32 Q4_NB = COLS / 256;
            const uint32 STRIDE_BYTES = Q4_NB * 144 + Sulimo.ANTI_4K_PAD_BYTES;
            const int ITERS = 20;

            uint8[] w_q4k = new uint8[(size_t) ROWS * STRIDE_BYTES];
            for (size_t i = 0; i < w_q4k.length; i++) {
                w_q4k[i] = (uint8) ((i * 17 + 3) & 0xFF);
            }
            float[] x = new float[COLS];
            for (uint32 c = 0; c < COLS; c++) {
                x[c] = (float) Math.sin ((double) c * 0.013);
            }
            float[] y = new float[ROWS];

            /* 1. Q4_K Anti-4K GEMV */
            uint64 t0 = Sulimo.StorageC.monotonic_ns ();
            for (int it = 0; it < ITERS; it++) {
                Sulimo.gemv_q4_k_anti4k (w_q4k, x, y, ROWS, COLS, STRIDE_BYTES);
            }
            uint64 t1 = Sulimo.StorageC.monotonic_ns ();
            double q4k_ms = (double) (t1 - t0) / 1e6 / ITERS;
            double q4k_toks = (q4k_ms > 0.0) ? (1000.0 / (q4k_ms * 32.0)) : 0.0;
            stdout.printf ("Q4_K Anti-4K GEMV (%ux%u, stride=%uB): %.3f ms/iter (est %.1f tok/s @ 32L)\n",
                           ROWS, COLS, STRIDE_BYTES, q4k_ms, q4k_toks);

            /* 2. AVX-VNNI Q4_K GEMV */
            int8[] x_q8 = new int8[COLS];
            float[] x_scales = new float[COLS / 32];
            for (uint32 c = 0; c < COLS; c++) {
                x_q8[c] = (int8) ((c % 127) - 63);
            }
            for (uint32 b = 0; b < COLS / 32; b++) {
                x_scales[b] = 0.02f;
            }
            t0 = Sulimo.StorageC.monotonic_ns ();
            for (int it = 0; it < ITERS; it++) {
                Sulimo.gemv_vnni_q4_k (w_q4k, x_q8, x_scales, y, ROWS, COLS, STRIDE_BYTES);
            }
            t1 = Sulimo.StorageC.monotonic_ns ();
            double vnni_ms = (double) (t1 - t0) / 1e6 / ITERS;
            double vnni_toks = (vnni_ms > 0.0) ? (1000.0 / (vnni_ms * 32.0)) : 0.0;
            stdout.printf ("AVX-VNNI Q4_K GEMV (%ux%u, stride=%uB): %.3f ms/iter (est %.1f tok/s @ 32L)\n",
                           ROWS, COLS, STRIDE_BYTES, vnni_ms, vnni_toks);

            /* 3. Q8_0 GEMV */
            uint8[] w_q8 = new uint8[(size_t) ROWS * (COLS / 32) * 34];
            for (size_t i = 0; i < w_q8.length; i++) {
                w_q8[i] = (uint8) ((i * 11 + 5) & 0xFF);
            }
            t0 = Sulimo.StorageC.monotonic_ns ();
            for (int it = 0; it < ITERS; it++) {
                Sulimo.gemv_q8_0 (w_q8, x, y, ROWS, COLS);
            }
            t1 = Sulimo.StorageC.monotonic_ns ();
            double q8_ms = (double) (t1 - t0) / 1e6 / ITERS;
            double q8_toks = (q8_ms > 0.0) ? (1000.0 / (q8_ms * 32.0)) : 0.0;
            stdout.printf ("Q8_0 GEMV (%ux%u): %.3f ms/iter (est %.1f tok/s @ 32L)\n",
                           ROWS, COLS, q8_ms, q8_toks);

            /* 4. 152k Vocabulary Sampler */
            const uint32 VOCAB = 152000;
            float[] logits = new float[VOCAB];
            for (uint32 i = 0; i < VOCAB; i++) {
                logits[i] = (float) Math.sin ((double) i * 0.1) * 3.0f;
            }
            Sulimo.SamplerParams sp = Sulimo.SamplerParams ();
            sp.temperature = 0.7f;
            sp.top_p = 0.9f;
            sp.min_p = 0.05f;
            sp.repeat_penalty = 1.1f;
            sp.top_k = 40;
            sp.vocab_size = VOCAB;
            sp.seed = 0x123456789ABCDEF0ULL;
            int32[] recent = { 42, 7, 13 };

            t0 = Sulimo.StorageC.monotonic_ns ();
            int32 tok = Sulimo.sample_logits (logits, &sp, recent);
            t1 = Sulimo.StorageC.monotonic_ns ();
            double samp_ms = (double) (t1 - t0) / 1e6;
            double samp_toks = (samp_ms > 0.0) ? (1000.0 / samp_ms) : 0.0;
            stdout.printf ("152k Sampler (vocab=%u, tok=%d): %.3f ms (%.1f tok/s)\n",
                           VOCAB, tok, samp_ms, samp_toks);

            return 0;
        }

        private static int run_infer (string[] args) {
            string? model_path = null;
            string prompt = "What is 2+2? Answer in one short sentence.";
            int max_tokens = 64;

            for (int i = 2; i < args.length; i++) {
                if ((args[i] == "--model" || args[i] == "-m") && i + 1 < args.length) {
                    model_path = args[++i];
                } else if ((args[i] == "--prompt" || args[i] == "-p") && i + 1 < args.length) {
                    prompt = args[++i];
                } else if ((args[i] == "--max-tokens" || args[i] == "-n") && i + 1 < args.length) {
                    max_tokens = int.parse (args[++i]);
                }
            }

            if (model_path == null) {
                stderr.printf ("Usage: sulimo-opt infer --model <model.gguf> [--prompt <text>] [--max-tokens N]\n");
                return 2;
            }

            try {
                var eng = new Sulimo.Engine ();
                eng.load_model (model_path, 0);
                var sp = Sulimo.SamplerParams ();
                sp.temperature = 0.2f;
                sp.top_p = 0.9f;
                sp.min_p = 0.05f;
                sp.repeat_penalty = 1.1f;
                sp.top_k = 40;
                sp.seed = 42;

                eng.generate_sync (null, prompt, sp, max_tokens, null, (piece) => {
                    stdout.printf ("%s", piece);
                    stdout.flush ();
                });
                stdout.printf ("\n");
                var perf = eng.get_perf_stats ();
                stderr.printf ("[Sulimo] TTFT=%.1f ms | %.2f tok/s | pinned=%u/%u\n",
                               perf.ttft_ms, perf.tok_per_sec, perf.pinned_layers, perf.total_layers);
                eng.unload ();
                return 0;
            } catch (GLib.Error e) {
                stderr.printf ("Inference error: %s\n", e.message);
                return 1;
            }
        }

        private static void print_usage () {
            stdout.printf (
                "Usage: sulimo-opt <command> [options]\n" +
                "Commands:\n" +
                "  --sysinfo [path]                                            Print hardware/DDR4/storage report\n" +
                "  repack --target haswell-avx2|alder-vnni <in.gguf> <out>     Repack Q4_K with Anti-4K padding & O_DIRECT alignment\n" +
                "  quantize --imatrix <calib.dat> --type Q4_K_M|Q8_0 <in> <out> Imatrix-weighted quantization\n" +
                "  bench                                                       Run HAL, GEMV, and 152k sampler micro-benchmarks\n" +
                "  infer --model <m.gguf> [--prompt <p>] [--max-tokens N]      Run real CPU/AirLLM inference\n"
            );
        }

        public static int main (string[] args) {
            if (args.length < 2 || args[1] == "--help" || args[1] == "-h") {
                print_usage ();
                return (args.length < 2) ? 2 : 0;
            }

            string cmd = args[1];
            if (cmd == "--sysinfo" || cmd == "sysinfo") {
                string? path = (args.length >= 3) ? args[2] : null;
                return run_sysinfo (path);
            } else if (cmd == "repack") {
                return RepackCommand.run (args);
            } else if (cmd == "quantize") {
                return QuantizeCommand.run (args);
            } else if (cmd == "bench") {
                return run_bench ();
            } else if (cmd == "infer") {
                return run_infer (args);
            } else {
                stderr.printf ("Unknown command: %s\n", cmd);
                print_usage ();
                return 2;
            }
        }
    }
}
