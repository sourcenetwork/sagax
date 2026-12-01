https://developer.android.com/guide/practices/page-sizes

- 'Beginning with Android 15, AOSP supports devices that are configured to use a page size of 16 KB' (intro).
- Apps targeting Android 15+ must support 16 KB pages on 64-bit devices on Google Play; updates without it cannot be released from February 1, 2027 (Google Play compatibility requirement).
- Use getpagesize() or sysconf(_SC_PAGESIZE), not PAGE_SIZE; review mmap() calls that need page-aligned arguments; PAGE_SIZE is undefined in 16 KB mode on NDK r27+ (Fix code and resolve runtime issues).
- Pixel 8/8a/9 series can boot in 16 KB mode via a developer option (Enable 16 KB mode).
