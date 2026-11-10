"""
Is the cubic.ai front end still exactly as it was locked?   python verify_ui_lock.py

UI_LOCK.txt holds a fingerprint (SHA-256) of every locked file. This compares them with the files on disk and
says which, if any, changed. It changes nothing.
"""
import hashlib
import os
import sys

bad, count = [], 0
for line in open("UI_LOCK.txt", encoding="utf-8"):
    parts = line.split()
    if len(parts) == 2 and len(parts[0]) == 64:
        digest, path = parts
        count += 1
        if not os.path.exists(path):
            bad.append(f"MISSING  {path}")
        elif hashlib.sha256(open(path, "rb").read()).hexdigest() != digest:
            bad.append(f"CHANGED  {path}")
print(f"{count} locked files checked.")
print("\n".join(bad) if bad else "The UI is exactly as locked.")
sys.exit(1 if bad else 0)
