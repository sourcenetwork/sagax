https://developer.android.com/about/versions/14/behavior-changes-14

- Apps targeting 34+ using dynamic code loading: 'all dynamically-loaded files must be marked as read-only. Otherwise, the system throws an exception.'; examples are DEX, JAR, APK via class loaders (Safer dynamic code loading).
