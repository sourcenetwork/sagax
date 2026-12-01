https://developer.apple.com/documentation/foundation/optimizing-your-app-s-data-for-icloud-backup and .../filemanager/searchpathdirectory/cachesdirectory

- cachesDirectory: 'Discardable cache files (Library/Caches)'; iOS 2.0+, macOS 10.0+, tvOS, visionOS, watchOS (cachesDirectory).
- '/tmp' and '/Library/Caches': 'The system periodically purges these directories, so iCloud Backup excludes them by default.' (Exclude Purgeable Data).
