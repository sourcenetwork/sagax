https://github.com/torvalds/linux/blob/master/arch/arm64/include/uapi/asm/mman.h and arch/arm64/include/asm/mman.h; https://www.kernel.org/doc/html/latest/arch/arm64/elf_hwcaps.html

- #define PROT_BTI 0x10 /* BTI guarded page */; PROT_MTE 0x20 (uapi/asm/mman.h).
- arch_calc_vm_prot_bits sets VM_ARM64_BTI only if system_supports_bti() && (prot & PROT_BTI); arch_validate_prot accepts PROT_BTI only when the system supports BTI (asm/mman.h).
- HWCAP2_BTI: 'Functionality implied by ID_AA64PFR1_EL1.BT == 0b0001'; HWCAP_PACA / HWCAP_PACG for pointer authentication (elf_hwcaps).
