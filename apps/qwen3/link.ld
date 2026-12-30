ENTRY(_start)

SECTIONS
{
    . = 0x80000000;
    .text : { *(.text.crt0) *(.text*) }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss : ALIGN(32) {
        __bss_start = .;
        *(.sbss*)
        *(.bss.scalar)
        /* Scalar state must not share a dirty cache line with NPU tensors. */
        . = ALIGN(32);
        *(.bss*)
        *(COMMON)
        . = ALIGN(32);
        __bss_end = .;
    }
    ASSERT(__bss_end <= 0x80B00000, "image overlaps the snapshot region")
    /DISCARD/ : { *(.note*) *(.comment*) *(.eh_frame*) *(.riscv.attributes) }
}
