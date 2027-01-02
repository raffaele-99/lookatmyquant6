import Foundation

extension VolumeInspector {
    /// Validate a selection without creating files or folders during setup.
    public static func folderIssue(at path: String) -> String? {
        let expanded = AnvilPaths.expandPath(path)
        guard !expanded.isEmpty else { return "Choose a folder." }

        var folder = URL(fileURLWithPath: expanded, isDirectory: true).resolvingSymlinksInPath()
        if let drive = externalVolumeRoot(for: folder.path), !isMountPointMounted(drive.mountRoot) {
            return "Reconnect “\(drive.volumeName)” or choose a different folder."
        }

        // A drive shortcut proposes an Anvil subfolder that may not exist yet.
        let manager = FileManager.default
        var isDirectory: ObjCBool = false
        while !manager.fileExists(atPath: folder.path, isDirectory: &isDirectory) {
            guard folder.path != "/" else { return "Choose an available folder." }
            folder.deleteLastPathComponent()
        }
        guard isDirectory.boolValue, manager.isWritableFile(atPath: folder.path) else {
            return "Choose a folder where Anvil can save files."
        }
        return nil
    }

    /// Check before both enabling and clearing the disk prompt cache.
    public static func cacheFolderIssue(at path: String) -> String? {
        if let issue = folderIssue(at: path) { return issue }
        let url = URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true).resolvingSymlinksInPath()
        let message = "Choose a separate folder for the disk prompt cache."
        guard url.path != "/", url.path != AnvilPaths.homeDirectory().path,
              externalVolumeRoot(for: url.path)?.mountRoot != url.path else { return message }

        let manager = FileManager.default
        guard manager.fileExists(atPath: url.path) else { return nil }
        guard let names = try? manager.contentsOfDirectory(atPath: url.path) else {
            return "Choose a folder that Anvil can open."
        }
        let files = Set(names)
        let modelFiles = [ModelCatalog.glimmerManifestFile, "manifest.json", "config.json", "tokenizer.json"]
        guard files.isDisjoint(with: modelFiles) else { return message }

        // Legacy snapshots have a metadata companion. Native snapshots have a model-specific prefix.
        let native = ["anvil_glimmer_v1-", "anvil_mistral5_v1-", "anvil_qwen4_v1-"]
        var hasLegacySnapshots = false
        for name in names {
            if name.hasSuffix(".safetensors") {
                let metadata = String(name.dropLast(".safetensors".count)) + ".meta.json"
                guard native.contains(where: name.hasPrefix) || files.contains(metadata) else { return message }
            } else if name.hasSuffix(".meta.json") {
                let snapshot = String(name.dropLast(".meta.json".count)) + ".safetensors"
                guard files.contains(snapshot) else { return message }
                hasLegacySnapshots = true
            }
        }
        if files.contains("index.json"), !hasLegacySnapshots { return message }
        return nil
    }
}
