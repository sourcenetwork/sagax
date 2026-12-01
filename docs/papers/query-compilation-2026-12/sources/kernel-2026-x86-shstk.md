https://docs.kernel.org/arch/x86/shstk.html

- 'Today in the 64-bit kernel, only userspace shadow stack and kernel IBT are supported.' (Overview).
- Shadow stack is enabled per thread via arch_prctl(ARCH_SHSTK_ENABLE), typically by the dynamic loader as in glibc (Enabling).
- On exec, shadow stack features are disabled by the kernel (Enabling).
