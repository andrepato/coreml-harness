import SwiftUI
import UIKit

final class AppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        // Create the background download session early so the system can
        // deliver events for transfers that finished while the app was
        // dead, and re-register the BGContinuedProcessingTask handler in
        // case the system relaunches us for a pending continued task.
        DownloadManager.shared.bootstrap()
        ContinuedDownload.registerPersisted()
        return true
    }

    func application(_ application: UIApplication,
                     handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        if identifier == DownloadManager.sessionIdentifier {
            // DownloadManager invokes and clears this from
            // urlSessionDidFinishEvents(forBackgroundURLSession:).
            DownloadManager.shared.backgroundCompletionHandler = completionHandler
        } else {
            completionHandler()
        }
    }
}

@main
struct CoreMLHarnessApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
