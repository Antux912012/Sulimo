[CCode (cheader_filename = "sulimo-core.h")]
namespace Sulimo.Core {
    public static uint32 abi_version () {
        return Sulimo.abi_get_version ();
    }
}
