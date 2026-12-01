https://android.googlesource.com/platform/system/sepolicy/+/refs/heads/main/private/ (app.te, untrusted_app_all.te, untrusted_app_25.te, untrusted_app_27.te, app_neverallows.te, public/global_macros)

- '# WebView and other application-specific JIT compilers' allow appdomain self:process execmem; (app.te ~189).
- allow untrusted_app_all app_data_file:file { r_file_perms execute }; auditallow untrusted_app_all app_data_file:file execute; comment: apps 'write out to their sandbox directory and then execute' (untrusted_app_all.te ~26-28).
- r_file_perms = { getattr open read ioctl lock map watch watch_reads } (global_macros).
- neverallow all untrusted apps except untrusted_app_25/_27 and runas_app { app_data_file privapp_data_file }:file execute_no_trans; comment 'Block calling execve() on files in an apps home directory ... allow for targetApi <= 28. b/112357170' (app_neverallows.te ~66-73).
- execmod on app_data_file is allowed only to untrusted_app_25 and untrusted_app_27 (untrusted_app_25.te, untrusted_app_27.te).
- Sensitive domains (isolated_app_all, sdk_sandbox_all, system_app, ...) may not execute from /data (app.te ~729).
