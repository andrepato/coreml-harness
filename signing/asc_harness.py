#!/usr/bin/env python3
"""App Store Connect API helper for RenderSpike (adapted from PersonaSpike's asc_persona.py).

Usage: python3 asc_harness.py <command> [args]
  commands: apps, bundle, create-bundle, add-capability <bundle-resource-id>,
            create-app <bundle-resource-id>, certs,
            create-profile <bundle-resource-id> <cert-id>,
            save-profile <profile-id> <out-path>
Credentials: ASC_KEY_ID / ASC_ISSUER_ID / ASC_P8_PATH from the environment
(wired from the perotta-v2 helper for the same account; never printed).
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request

KEY_ID = os.environ.get("ASC_KEY_ID", "")
ISSUER_ID = os.environ.get("ASC_ISSUER_ID", "")
P8_PATH = os.environ.get("ASC_P8_PATH", "")
BASE = "https://api.appstoreconnect.apple.com"
BUNDLE_ID = "com.andrepato.coremlharness"
APP_NAME = "CoreML Harness"


def _require_asc_env() -> None:
    missing = [n for n, v in (("ASC_KEY_ID", KEY_ID), ("ASC_ISSUER_ID", ISSUER_ID), ("ASC_P8_PATH", P8_PATH)) if not v]
    if missing:
        raise SystemExit("Missing required environment variable(s): " + ", ".join(missing))


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def jwt() -> str:
    _require_asc_env()
    header = b64url(json.dumps({"alg": "ES256", "kid": KEY_ID, "typ": "JWT"}).encode())
    now = int(time.time())
    payload = b64url(json.dumps({
        "iss": ISSUER_ID, "iat": now, "exp": now + 1200, "aud": "appstoreconnect-v1",
    }).encode())
    signing_input = f"{header}.{payload}".encode()
    der = subprocess.check_output(
        ["openssl", "dgst", "-sha256", "-sign", P8_PATH],
        input=signing_input)
    assert der[0] == 0x30
    idx = 2
    if der[idx] & 0x80:
        idx += 1 + (der[idx] & 0x7F)
    assert der[idx] == 0x02
    idx += 1
    rlen = der[idx]
    idx += 1
    r = der[idx:idx + rlen]
    idx += rlen
    assert der[idx] == 0x02
    idx += 1
    slen = der[idx]
    idx += 1
    s = der[idx:idx + slen]
    r = r.lstrip(b"\x00").rjust(32, b"\x00")
    s = s.lstrip(b"\x00").rjust(32, b"\x00")
    return f"{header}.{payload}.{b64url(r + s)}"


def req(method: str, path: str, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method)
    r.add_header("Authorization", f"Bearer {jwt()}")
    r.add_header("Content-Type", "application/json")
    r.add_header("Accept", "application/json")
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "apps"
    if cmd == "apps":
        print(req("GET", "/v1/apps?limit=50"))
    elif cmd == "bundle":
        print(req("GET", f"/v1/bundleIds?filter[identifier]={BUNDLE_ID}"))
    elif cmd == "create-bundle":
        print(req("POST", "/v1/bundleIds", {"data": {"type": "bundleIds", "attributes": {
            "identifier": BUNDLE_ID, "name": APP_NAME, "platform": "IOS"}}}))
    elif cmd == "add-capability":
        bundle_resource_id = sys.argv[2]
        print(req("POST", "/v1/bundleIdCapabilities", {"data": {"type": "bundleIdCapabilities",
            "attributes": {"capabilityType": "INCREASED_MEMORY_LIMIT"},
            "relationships": {"bundleId": {"data": {"type": "bundleIds", "id": bundle_resource_id}}}}}))
    elif cmd == "create-app":
        bundle_resource_id = sys.argv[2]
        print(req("POST", "/v1/apps", {"data": {"type": "apps", "attributes": {
            "name": APP_NAME, "primaryLocale": "en-US", "sku": "COREMLHARNESS"},
            "relationships": {"bundleId": {"data": {"type": "bundleIds", "id": bundle_resource_id}}}}}))
    elif cmd == "certs":
        print(req("GET", "/v1/certificates?filter[certificateType]=DISTRIBUTION&limit=20"))
    elif cmd == "create-profile":
        bundle_resource_id, cert_id = sys.argv[2], sys.argv[3]
        print(req("POST", "/v1/profiles", {"data": {"type": "profiles", "attributes": {
            "name": "CoreML Harness App Store", "profileType": "IOS_APP_STORE"},
            "relationships": {
                "bundleId": {"data": {"type": "bundleIds", "id": bundle_resource_id}},
                "certificates": {"data": [{"type": "certificates", "id": cert_id}]}}}}))
    elif cmd == "save-profile":
        profile_id, out_path = sys.argv[2], sys.argv[3]
        st, r = req("GET", f"/v1/profiles/{profile_id}")
        content = r["data"]["attributes"]["profileContent"]
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(content))
        print("saved profile", profile_id, "->", out_path,
              "state:", r["data"]["attributes"].get("profileState"),
              "uuid:", r["data"]["attributes"].get("uuid"))
    else:
        print("unknown command", cmd)


if __name__ == "__main__":
    main()
