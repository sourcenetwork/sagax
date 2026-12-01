https://developer.apple.com/documentation/apple-silicon/addressing-architectural-differences-in-your-macos-code

- 'Virtual memory page sizes are different. Fetch the value from the vm_page_size global variable.'
- 'Cache line sizes are different. Fetch the hw.cachelinesize setting using sysctl.'
