using Sulimo;

namespace SulimoTests {
    private static string g_self_exe;

    private static int run_child_loop (string shm_name) {
        try {
            var ch = new SpscChannel.open_existing (shm_name);
            ch.set_status (SpscStatus.RUNNING);
            for (int i = 0; i < 600; i++) {
                ch.touch_heartbeat ();
                GLib.Thread.usleep (50000);
            }
            return 0;
        } catch (GLib.Error e) {
            stderr.printf ("Child failed to open shm '%s': %s\n", shm_name, e.message);
            return 1;
        }
    }

    private static GLib.Pid spawn_child (string shm_name) {
        string[] argv = { g_self_exe, "--child-loop", shm_name };
        GLib.Pid child_pid = 0;
        try {
            bool ok = GLib.Process.spawn_async (
                null,
                argv,
                null,
                GLib.SpawnFlags.DO_NOT_REAP_CHILD,
                null,
                out child_pid
            );
            assert (ok);
        } catch (GLib.SpawnError e) {
            assert_not_reached ();
        }
        return child_pid;
    }

    private static void wait_for_running (SpscChannel ch) {
        for (int i = 0; i < 100; i++) {
            if ((ch.get_status () & SpscStatus.RUNNING) != 0) {
                return;
            }
            GLib.Thread.usleep (20000);
        }
        assert_not_reached ();
    }

    private static void assert_shm_unlinked (string shm_name) {
        string path = "/dev/shm" + (shm_name.has_prefix ("/") ? shm_name : "/" + shm_name);
        assert (!GLib.FileUtils.test (path, GLib.FileTest.EXISTS));
    }

    private static void test_spsc_ring () {
        string shm_name = "/sulimo_test_spsc_%d".printf ((int) Posix.getpid ());
        try {
            var prod = new SpscChannel.create (shm_name, 4, 64, (int32) Posix.getpid ());
            var cons = new SpscChannel.open_existing (shm_name);

            uint8[] msg1 = { 1, 2, 3, 4, 5 };
            uint8[] msg2 = { 10, 20, 30 };
            assert (prod.try_push (msg1));
            assert (prod.try_push (msg2));

            uint8[] out_buf = new uint8[64];
            size_t n = 0;
            assert (cons.try_pop (out_buf, out n));
            assert (n == 5);
            assert (out_buf[0] == 1 && out_buf[4] == 5);

            assert (cons.try_pop (out_buf, out n));
            assert (n == 3);
            assert (out_buf[0] == 10 && out_buf[2] == 30);

            assert (!cons.try_pop (out_buf, out n));

            cons.close ();
            prod.close ();
            assert_shm_unlinked (shm_name);
        } catch (GLib.Error e) {
            assert_not_reached ();
        }
    }

    private static void test_watchdog_sigkill () {
        string shm_name = "/sulimo_test_wd_kill_%d".printf ((int) Posix.getpid ());
        SpscChannel ch;
        try {
            ch = new SpscChannel.create (shm_name, 8, 128);
        } catch (GLib.Error e) {
            assert_not_reached ();
            return;
        }

        GLib.Pid child_pid = spawn_child (shm_name);
        ch.set_worker_pid ((int32) child_pid);
        wait_for_running (ch);

        var loop = new GLib.MainLoop ();
        var wd = new WorkerWatchdog (ch, (int) child_pid);
        bool failed_fired = false;
        string failure_reason = "";

        wd.worker_failed.connect ((reason) => {
            failed_fired = true;
            failure_reason = reason;
            loop.quit ();
        });
        wd.worker_exited_cleanly.connect (() => {
            loop.quit ();
        });

        assert (wd.start (loop.get_context ()));

        GLib.Timeout.add (50, () => {
            StorageC.kill_sigkill ((int) child_pid);
            return GLib.Source.REMOVE;
        });

        uint safety_id = GLib.Timeout.add (5000, () => {
            loop.quit ();
            return GLib.Source.REMOVE;
        });

        loop.run ();
        GLib.Source.remove (safety_id);
        wd.stop ();

        /* Verify WorkerWatchdog already reaped the zombie child via waitpid */
        int status = 0;
        Posix.pid_t wrc = Posix.waitpid ((Posix.pid_t) child_pid, out status, Posix.WNOHANG);
        assert (wrc == -1 && Posix.errno == Posix.ECHILD);

        assert (failed_fired);
        assert_shm_unlinked (shm_name);
        ch.close ();
    }

    private static void test_watchdog_sigstop () {
        string shm_name = "/sulimo_test_wd_stop_%d".printf ((int) Posix.getpid ());
        SpscChannel ch;
        try {
            ch = new SpscChannel.create (shm_name, 8, 128);
        } catch (GLib.Error e) {
            assert_not_reached ();
            return;
        }

        GLib.Pid child_pid = spawn_child (shm_name);
        ch.set_worker_pid ((int32) child_pid);
        wait_for_running (ch);

        /* Freeze child process so heartbeat_ns goes stale */
        int krc = Posix.kill ((Posix.pid_t) child_pid, Posix.Signal.STOP);
        assert (krc == 0);

        var loop = new GLib.MainLoop ();
        var wd = new WorkerWatchdog (ch, (int) child_pid);
        bool failed_fired = false;
        string failure_reason = "";

        wd.worker_failed.connect ((reason) => {
            failed_fired = true;
            failure_reason = reason;
            loop.quit ();
        });
        wd.worker_exited_cleanly.connect (() => {
            loop.quit ();
        });

        assert (wd.start (loop.get_context ()));

        uint safety_id = GLib.Timeout.add (20000, () => {
            StorageC.kill_sigkill ((int) child_pid);
            loop.quit ();
            return GLib.Source.REMOVE;
        });

        loop.run ();
        GLib.Source.remove (safety_id);
        wd.stop ();

        int status = 0;
        Posix.waitpid ((Posix.pid_t) child_pid, out status, 0);

        assert (failed_fired);
        assert (failure_reason.contains ("heartbeat timeout"));
        assert_shm_unlinked (shm_name);
        ch.close ();
    }

    public static int main (string[] args) {
        g_self_exe = args[0];
        if (args.length >= 3 && args[1] == "--child-loop") {
            return run_child_loop (args[2]);
        }

        GLib.Test.init (ref args);
        GLib.Test.add_func ("/ipc/spsc_ring", test_spsc_ring);
        GLib.Test.add_func ("/ipc/watchdog_sigkill", test_watchdog_sigkill);
        GLib.Test.add_func ("/ipc/watchdog_sigstop", test_watchdog_sigstop);
        return GLib.Test.run ();
    }
}
