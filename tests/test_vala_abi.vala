int main () {
    assert (Sulimo.abi_get_version () == Sulimo.ABI_VERSION);

    Sulimo.HwProfile prof;
    assert (Sulimo.hal_probe (null, out prof) == 0);
    assert (prof.abi_version == Sulimo.ABI_VERSION);

    Sulimo.TensorDesc desc = Sulimo.TensorDesc ();
    desc.quant_type = Sulimo.QuantType.COLIBRI_NIBBLE_SPLIT_Q4;
    desc.flags = Sulimo.TensorFlags.PINNED | Sulimo.TensorFlags.ANTI_4K_PADDED;
    assert (desc.quant_type == Sulimo.QuantType.COLIBRI_NIBBLE_SPLIT_Q4);

    Sulimo.SpscHeader hdr = Sulimo.SpscHeader ();
    hdr.magic = Sulimo.SPSC_MAGIC;
    hdr.abi_version = Sulimo.ABI_VERSION;
    assert (hdr.magic == 0x53554C49U);

    stdout.printf ("test_vala_abi PASSED (ABI 0x%08x)\n", Sulimo.ABI_VERSION);
    return 0;
}
