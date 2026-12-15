import Foundation
import XCTest
@testable import LookAtMyQuantCore

final class TailscaleServiceTests: XCTestCase {
    func testParseStatusJSONRunningWithDNSName() {
        let json = """
        {
          "BackendState": "Running",
          "Self": {
            "DNSName": "mac-mini.tail1234.ts.net."
          }
        }
        """
        let parsed = TailscaleService.parseStatusJSON(Data(json.utf8))
        XCTAssertTrue(parsed.running)
        XCTAssertEqual(parsed.dnsName, "mac-mini.tail1234.ts.net")
    }

    func testParseStatusJSONStopped() {
        let json = #"{"BackendState": "Stopped", "Self": {"DNSName": ""}}"#
        let parsed = TailscaleService.parseStatusJSON(Data(json.utf8))
        XCTAssertFalse(parsed.running)
        XCTAssertNil(parsed.dnsName)
    }

    func testParseServeStatusDetectsActiveProxyOn443() {
        let json = """
        {
          "TCP": {"443": {"HTTPS": true}},
          "Web": {
            "mac-mini.tail1234.ts.net:443": {
              "Handlers": {
                "/": {"Proxy": "http://127.0.0.1:5267"}
              }
            }
          }
        }
        """
        let parsed = TailscaleService.parseServeStatusJSON(Data(json.utf8), targetPort: 5267)
        XCTAssertTrue(parsed.isServing)
        XCTAssertEqual(parsed.activeHTTPSPort, 443)
        XCTAssertEqual(parsed.serveURL, "https://mac-mini.tail1234.ts.net")
        XCTAssertEqual(parsed.occupiedHTTPSPorts, [443])
    }

    func testParseServeStatusIgnoresOtherServiceAndAvoidsPort443Collision() {
        let json = """
        {
          "Web": {
            "mac-mini.tail1234.ts.net:443": {
              "Handlers": {
                "/": {"Proxy": "http://127.0.0.1:8080"}
              }
            }
          }
        }
        """
        let parsed = TailscaleService.parseServeStatusJSON(Data(json.utf8), targetPort: 5267)
        XCTAssertFalse(parsed.isServing)
        XCTAssertNil(parsed.activeHTTPSPort)
        XCTAssertEqual(parsed.occupiedHTTPSPorts, [443])
        XCTAssertEqual(
            TailscaleService.enableArguments(localPort: 5267, occupiedHTTPSPorts: parsed.occupiedHTTPSPorts),
            ["serve", "--bg", "--https=8443", "http://127.0.0.1:5267"]
        )
    }

    func testEnableAndDisableArgumentsDefaultTo443() {
        XCTAssertEqual(
            TailscaleService.enableArguments(localPort: 5267),
            ["serve", "--bg", "5267"]
        )
        XCTAssertEqual(
            TailscaleService.disableArguments(httpsPort: 443),
            ["serve", "--https=443", "off"]
        )
    }
}
