https://developer.android.com/about/versions/10/behavior-changes-10

- 'Execution of files from the writable app home directory is a W^X violation. Apps should load only the binary code that's embedded within an app's APK file.' (Removed execute permission for app home directory).
- 'Untrusted apps that target Android 10 cannot invoke execve() directly on files within the app's home directory.' (same section).
- Apps targeting 29 cannot modify dlopen'ed code expecting write-through, 'because the library cannot have been mapped PROT_EXEC through a writable file descriptor'; covers text relocations (same section).
