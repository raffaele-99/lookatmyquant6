import SwiftUI

/// Centres the detail column while leaving the scroll indicator at the window edge.
struct AnvilPage<Content: View>: View {
    let title: String?
    let subtitle: String?
    let content: Content

    init(title: String? = nil, subtitle: String? = nil, @ViewBuilder content: () -> Content) {
        self.title = title
        self.subtitle = subtitle
        self.content = content()
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: AnvilTheme.sectionSpacing) {
                if let title {
                    AnvilPageHeading(title: title, subtitle: subtitle)
                }
                content
            }
            .frame(maxWidth: 940, alignment: .leading)
            .padding(AnvilTheme.contentPadding)
            .frame(maxWidth: .infinity)
        }
    }
}

struct AnvilPageHeading: View {
    let title: String
    var subtitle: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 30, weight: .bold))
                .accessibilityAddTraits(.isHeader)
            if let subtitle {
                Text(subtitle)
                    .font(.title3)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

extension View {
    func anvilReadingCard(padding: CGFloat = 20, elevated: Bool = false) -> some View {
        self.padding(padding)
            .background {
                RoundedRectangle(cornerRadius: AnvilTheme.cardRadius, style: .continuous)
                    .fill(elevated ? AnvilTheme.surfaceElevated : AnvilTheme.surface)
                    .shadow(color: .black.opacity(elevated ? 0 : 0.035), radius: 7, y: 3)
            }
            .modifier(ContrastBorder())
    }
}

struct ContrastBorder: ViewModifier {
    @Environment(\.colorSchemeContrast) private var contrast

    func body(content: Content) -> some View {
        content.overlay {
            if contrast == .increased {
                RoundedRectangle(cornerRadius: AnvilTheme.cardRadius, style: .continuous)
                    .strokeBorder(AnvilTheme.steel, lineWidth: 1)
                    .allowsHitTesting(false)
            }
        }
    }
}

struct AnvilSectionHeader<Trailing: View>: View {
    let title: String
    let systemImage: String?
    let trailing: Trailing

    init(_ title: String, systemImage: String? = nil, @ViewBuilder trailing: () -> Trailing = { EmptyView() }) {
        self.title = title
        self.systemImage = systemImage
        self.trailing = trailing()
    }

    var body: some View {
        HStack(spacing: 9) {
            if let systemImage {
                Image(systemName: systemImage)
                    .font(.title3.weight(.medium))
                    .foregroundStyle(.tint)
                    .accessibilityHidden(true)
            }
            Text(title)
                .font(.title3.weight(.semibold))
                .accessibilityAddTraits(.isHeader)
            Spacer(minLength: 0)
            trailing
        }
    }
}
