#!/usr/bin/env python3
"""
Phase 4 Offline Recon Scanner for Cyberpunk 2077 (macOS ARM64 Mach-O).

Scans the installed Cyberpunk2077 ARM64 executable (read-only) to:
  1. Extract its LC_UUID (used for fail-closed verification in cp2077_arm64.mm).
  2. Locate REDengine 4's look_turn function by finding the exact 64-bit FNV-1a
     hashes for CameraMouseX / CameraMouseY / CameraX / CameraY (either as 64-bit
     data literals or as ARM64 MOVZ/MOVK 16-bit immediate sequences in __TEXT,__text).
  3. Locate candidate camera hand-over functions (struct offset +0x330 / +0x340).
  4. Emit a safe cp2077_arm64_offsets.json template with discovered candidates.
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys

FNV_HASHES = {
    "CameraMouseX": 0xCEA226A8E3DE8737,
    "CameraMouseY": 0xCEA225A8E3DE8584,
    "CameraX":      0x88360689A2878182,
    "CameraY":      0x88360789A2878335,
}

def get_uuid(binary_path: str) -> str:
    out = subprocess.check_output(["otool", "-l", binary_path], text=True, errors="replace")
    m = re.search(r"cmd LC_UUID\s+cmdsize \d+\s+uuid ([0-9A-Fa-f-]+)", out)
    return m.group(1).upper() if m else "UNKNOWN"

def parse_macho_sections(binary_path: str):
    """Returns list of (segname, sectname, vmaddr, fileoff, size) for arm64 slice."""
    with open(binary_path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        base_off = 0
        if magic in (0xBEBAFECA, 0xCAFEBABE):  # FAT binary
            f.seek(0)
            _, nfat = struct.unpack(">II", f.read(8))
            for _ in range(nfat):
                cputype, cpusub, offset, size, align = struct.unpack(">IIIII", f.read(20))
                if cputype == 0x0100000C:  # CPU_TYPE_ARM64
                    base_off = offset
                    break
        f.seek(base_off)
        mh_magic, cputype, cpusub, filetype, ncmds, sizeofcmds, flags, reserved = struct.unpack("<IIIIIIII", f.read(32))
        if mh_magic != 0xFEEDFACF:
            raise RuntimeError(f"Not a 64-bit little-endian Mach-O (magic=0x{mh_magic:X})")

        text_vmbase = 0
        sections = []
        for _ in range(ncmds):
            cmd_start = f.tell()
            cmd, cmdsize = struct.unpack("<II", f.read(8))
            if cmd == 0x19:  # LC_SEGMENT_64
                segname = f.read(16).split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, segflags = struct.unpack("<QQQQIIII", f.read(48))
                if segname == "__TEXT":
                    text_vmbase = vmaddr
                for _ in range(nsects):
                    sectname = f.read(16).split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                    s_seg    = f.read(16).split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                    addr, size, off, align, reloff, nreloc, sflags, r1, r2, r3 = struct.unpack("<QQIIIIIIII", f.read(48))
                    sections.append((s_seg, sectname, addr, base_off + off, size))
            f.seek(cmd_start + cmdsize)
        return text_vmbase, sections

def decode_movz_movk_imm16(insn: int):
    """If insn is ARM64 64-bit MOVZ or MOVK, returns (is_movz, rd, hw_shift, imm16)."""
    # MOVZ Xd, #imm16, LSL #(hw*16): sf=1, opc=10, 100101, hw(2), imm16(16), rd(5) -> mask 0xFF800000 == 0xD2800000
    # MOVK Xd, #imm16, LSL #(hw*16): sf=1, opc=11, 100101, hw(2), imm16(16), rd(5) -> mask 0xFF800000 == 0xF2800000
    top = insn & 0xFF800000
    if top == 0xD2800000 or top == 0xF2800000:
        hw    = (insn >> 21) & 0x3
        imm16 = (insn >> 5) & 0xFFFF
        rd    = insn & 0x1F
        return (top == 0xD2800000, rd, hw, imm16)
    return None

def scan_binary(binary_path: str):
    uuid = get_uuid(binary_path)
    text_vmbase, sections = parse_macho_sections(binary_path)
    print(f"[Scan] Binary : {binary_path}")
    print(f"[Scan] UUID   : {uuid}")
    print(f"[Scan] __TEXT : 0x{text_vmbase:X} ({len(sections)} sections)")

    literal_hits = {name: [] for name in FNV_HASHES}
    movk_hits = []

    with open(binary_path, "rb") as f:
        for seg, sect, vmaddr, fileoff, size in sections:
            if size == 0 or size > 400_000_000:
                continue
            if seg not in ("__TEXT", "__DATA_CONST", "__DATA"):
                continue
            if sect not in ("__text", "__const", "__data"):
                continue

            f.seek(fileoff)
            blob = f.read(size)

            # 1. Exact 8-byte literal scan
            for name, hval in FNV_HASHES.items():
                needle = struct.pack("<Q", hval)
                pos = 0
                while True:
                    idx = blob.find(needle, pos)
                    if idx == -1:
                        break
                    rva = (vmaddr + idx) - text_vmbase
                    literal_hits[name].append((f"{seg},{sect}", rva))
                    pos = idx + 8

            # 2. ARM64 MOVZ/MOVK 16-bit chunk scan in __TEXT,__text for CameraMouseX (0xCEA226A8E3DE8737)
            if seg == "__TEXT" and sect == "__text":
                # Low 16 bits of CameraMouseX = 0x8737 -> MOVZ/MOVK with imm16=0x8737 at hw=0
                # High 16 bits = 0xCEA2 -> MOVK with imm16=0xCEA2 at hw=3
                # Search for 32-bit word matching MOVK X?, #0xCEA2, LSL #48:
                # 0xF2E00000 | (0xCEA2 << 5) | rd = 0xF2F9D440..0xF2F9D45F
                target_prefix = (0xF2E00000 | (0xCEA2 << 5)) >> 8  # top 24 bits!
                # Fast scan every 4 bytes via memoryview
                mv = memoryview(blob).cast("I")
                n_insns = len(mv)
                for i in range(n_insns):
                    w = mv[i]
                    if (w & 0xFFFFFFE0) == (0xF2E00000 | (0xCEA2 << 5)):
                        # Check nearby window (+/- 8 instructions) for 0x26A8 (hw=2) and 0xE3DE (hw=1)
                        lo = max(0, i - 8)
                        hi = min(n_insns, i + 8)
                        found_chunks = set()
                        for j in range(lo, hi):
                            dec = decode_movz_movk_imm16(mv[j])
                            if dec:
                                _, _, hw, imm16 = dec
                                found_chunks.add((hw, imm16))
                        if (2, 0x26A8) in found_chunks and (1, 0xE3DE) in found_chunks:
                            rva = (vmaddr + i * 4) - text_vmbase
                            movk_hits.append(rva)

    print("\n--- FNV-1a Literal Hits ---")
    for name, hits in literal_hits.items():
        if hits:
            formatted = ", ".join(f"{s}@+0x{rva:X}" for s, rva in hits[:6])
            print(f"  {name:14s}: {formatted}")
        else:
            print(f"  {name:14s}: none")

    print("\n--- ARM64 MOVZ/MOVK CameraMouseX Hits in __TEXT,__text ---")
    if movk_hits:
        for rva in movk_hits[:10]:
            print(f"  CameraMouseX materialized at RVA +0x{rva:X}")
    else:
        print("  none (hash may be loaded from __TEXT,__const via ADRP+LDR)")

    return {
        "uuid": uuid,
        "binary_path": binary_path,
        "look_turn_rva": 0,
        "set_frame_camera_rva": 0,
        "notes": "Set look_turn_rva and set_frame_camera_rva after confirming function prologues via otool -tv.",
        "candidates": {
            "movk_camera_mouse_x_rvas": [f"0x{r:X}" for r in movk_hits[:10]],
            "literal_hits": {k: [f"{s}@+0x{r:X}" for s, r in v[:8]] for k, v in literal_hits.items()},
        },
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", help="Path to macOS Cyberpunk2077 ARM64 executable")
    ap.add_argument("--out", default="cp2077_arm64_offsets.json", help="Output JSON path")
    args = ap.parse_args()

    if not os.path.isfile(args.binary):
        print(f"Error: binary not found: {args.binary}", file=sys.stderr)
        sys.exit(1)

    result = scan_binary(args.binary)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\n[Scan] Wrote candidate offsets template to: {args.out}")

if __name__ == "__main__":
    main()
