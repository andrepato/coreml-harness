"""Verify a zsign-signed .app's code seal, slot by slot.

Born from the Build 3 rejection 90034: zsign produced a CodeDirectory
whose special slot -1 did not equal sha256(Info.plist). This checks,
for the app's main executable:
  - special slot 1  == sha256(Info.plist)
  - special slot 3  == sha256(_CodeSignature/CodeResources)
  - special slot 5  == sha256(entitlements blob in the superblob)
  - special slot 7  == sha256(DER entitlements blob) when present
  - every code slot == sha256 of the corresponding executable page
  - every file hash in CodeResources (files2/files) matches the file
Usage: verify_seal.py <path-to-.app>
Exit 0 = seal fully valid; exit 1 = mismatch (details printed).
"""
import hashlib
import os
import plistlib
import struct
import sys

APP = sys.argv[1]
_info = plistlib.load(open(os.path.join(APP, "Info.plist"), "rb"))
EXE = os.path.join(APP, _info["CFBundleExecutable"])
assert os.path.isfile(EXE), f"main executable not found: {EXE}"

data = open(EXE, "rb").read()
assert struct.unpack("<I", data[:4])[0] == 0xFEEDFACF, "expected thin 64-bit Mach-O"
ncmds = struct.unpack("<I", data[16:20])[0]
off = 32
sig_off = sig_size = None
for _ in range(ncmds):
    cmd, cmdsize = struct.unpack("<II", data[off:off + 8])
    if cmd == 0x1D:  # LC_CODE_SIGNATURE
        sig_off, sig_size = struct.unpack("<II", data[off + 8:off + 16])
    off += cmdsize
assert sig_off, "no LC_CODE_SIGNATURE"

blob = data[sig_off:sig_off + sig_size]
magic, blen, count = struct.unpack(">III", blob[:12])
assert magic == 0xFADE0CC0, "not a superblob"
index = {}
for i in range(count):
    btype, boff = struct.unpack(">II", blob[12 + i * 8:20 + i * 8])
    index[btype] = boff

cd_off = index[0]  # CSMAGIC_CODEDIRECTORY
cd = blob[cd_off:]
(magic, length, version, flags, hash_off, ident_off, n_special, n_code,
 code_limit, hash_size, hash_type) = struct.unpack(">IIIIIIIII BB", cd[:38])
page_size = cd[39] if version >= 0x20100 else 12
page_size = 1 << page_size if page_size < 32 else page_size
assert hash_type == 2, f"expected sha256 CodeDirectory, got hashType {hash_type}"

def special(i):
    start = hash_off - i * hash_size
    return cd[start:start + hash_size]

def sha256(b):
    return hashlib.sha256(b).digest()

failures = []

def check(name, got, want):
    ok = got == want
    print(f"{'OK ' if ok else 'BAD'} {name}")
    if not ok:
        failures.append(name)

info = open(os.path.join(APP, "Info.plist"), "rb").read()
check("slot -1 Info.plist", special(1), sha256(info))

cr_path = os.path.join(APP, "_CodeSignature", "CodeResources")
cr = open(cr_path, "rb").read()
check("slot -3 CodeResources", special(3), sha256(cr))

if 5 in index:
    e_off = index[5]
    e_len = struct.unpack(">I", blob[e_off + 4:e_off + 8])[0]
    check("slot -5 entitlements", special(5), sha256(blob[e_off:e_off + e_len]))
if 7 in index and n_special >= 7:
    e_off = index[7]
    e_len = struct.unpack(">I", blob[e_off + 4:e_off + 8])[0]
    check("slot -7 DER entitlements", special(7), sha256(blob[e_off:e_off + e_len]))

bad_pages = 0
for i in range(n_code):
    # The final page is hashed only up to codeLimit (the bytes beyond it
    # are the signature blob itself) — zsign computes it this way and
    # Apple's validator accepts it (Builds 1-3 all VALID).
    page = data[i * page_size:min((i + 1) * page_size, code_limit)]
    want = cd[hash_off + i * hash_size:hash_off + (i + 1) * hash_size]
    if sha256(page) != want:
        bad_pages += 1
print(f"{'OK ' if bad_pages == 0 else 'BAD'} code slots ({n_code} pages, {bad_pages} bad)")
if bad_pages:
    failures.append("code slots")

# CodeResources file hashes
plist = plistlib.loads(cr)
files = plist.get("files2") or plist.get("files") or {}
bad_files = 0
checked = 0
for rel, entry in files.items():
    if not isinstance(entry, dict) or "hash" not in entry:
        continue
    p = os.path.join(APP, rel)
    if not os.path.isfile(p) or os.path.islink(p):
        continue
    h = entry["hash"]
    got = hashlib.sha1(open(p, "rb").read()).digest() if len(h) == 20 else sha256(open(p, "rb").read())
    checked += 1
    if got != h:
        bad_files += 1
        print(f"BAD CodeResources hash: {rel}")
print(f"{'OK ' if bad_files == 0 else 'BAD'} CodeResources file hashes ({checked} files, {bad_files} bad)")
if bad_files:
    failures.append("CodeResources files")

print("SEAL VALID" if not failures else f"SEAL BROKEN: {failures}")
sys.exit(0 if not failures else 1)
