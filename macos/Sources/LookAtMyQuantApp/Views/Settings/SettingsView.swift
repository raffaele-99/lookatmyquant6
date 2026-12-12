import LookAtMyQuantCore
import SwiftUI

public enum SettingsTab: String, CaseIterable, Identifiable, Sendable {
    case general
    case models
    case storage
    case clients
    case logs

    public var id: String { rawValue }

    var title: String {
        switch self {
        case .general: return "General"
        case .models: return "Models"
        case .storage: return "Storage & Cache"
        case .clients: return "Connect Clients"
        case .logs: return "Logs"
        }
    }

    var systemImage: String {
        switch self {
        case .general: return "gearshape"
        case .models: return "square.stack.3d.up"
        case .storage: return "externaldrive"
        case .clients: return "cable.connector"
        case .logs: return "doc.plaintext"
        }
    }
}

@MainActor
final class SettingsNavigationModel: ObservableObject {
    @Published var selectedTab: SettingsTab = .general
}

struct SettingsView: View {
    @ObservedObject var serverManager: ServerManager
    @ObservedObject var loginItemManager: LoginItemManager
    @ObservedObject var navModel: SettingsNavigationModel
    let openOnboarding: () -> Void

    var body: some View {
        TabView(selection: $navModel.selectedTab) {
            GeneralTab(
                serverManager: serverManager,
                loginItemManager: loginItemManager,
                openOnboarding: openOnboarding
            )
            .tabItem { Label(SettingsTab.general.title, systemImage: SettingsTab.general.systemImage) }
            .tag(SettingsTab.general)

            ModelsTab(serverManager: serverManager)
                .tabItem { Label(SettingsTab.models.title, systemImage: SettingsTab.models.systemImage) }
                .tag(SettingsTab.models)

            StorageTab(serverManager: serverManager)
                .tabItem { Label(SettingsTab.storage.title, systemImage: SettingsTab.storage.systemImage) }
                .tag(SettingsTab.storage)

            ClientsTab(serverManager: serverManager)
                .tabItem { Label(SettingsTab.clients.title, systemImage: SettingsTab.clients.systemImage) }
                .tag(SettingsTab.clients)

            LogsTab(serverManager: serverManager)
                .tabItem { Label(SettingsTab.logs.title, systemImage: SettingsTab.logs.systemImage) }
                .tag(SettingsTab.logs)
        }
        .frame(width: 680, height: 540)
        .onAppear {
            loginItemManager.refresh()
            serverManager.refreshEnvironment()
        }
    }
}
