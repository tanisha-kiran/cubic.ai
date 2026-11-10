import sys
import os
import subprocess
from datetime import datetime

def main():
    if len(sys.argv) < 3:
        print("Usage: python log_run.py <stage_name> \"<command>\"")
        sys.exit(1)

    stage = sys.argv[1]
    command = sys.argv[2]

    # Set up directory structure
    raw_log_dir = os.path.join("logs", "raw")
    stage_log_dir = os.path.join("logs", stage)
    os.makedirs(raw_log_dir, exist_ok=True)
    os.makedirs(stage_log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    raw_log_file = os.path.join(raw_log_dir, f"{timestamp}_{stage}.txt")
    summary_file = os.path.join(stage_log_dir, "summary.md")

    print(f"[+] Running: {command}")

    # Execute command
    process = subprocess.Popen(
        command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )

    output = []
    for line in process.stdout:
        print(line, end="")
        output.append(line)

    process.wait()
    exit_code = process.returncode
    full_output = "".join(output)

    # Write raw log
    with open(raw_log_file, "w", encoding="utf-8") as f:
        f.write(f"Command: {command}\n")
        f.write(f"Exit Code: {exit_code}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write("-" * 40 + "\n")
        f.write(full_output)

    # Append to summary log
    status = "PASS" if exit_code == 0 else "FAIL"
    with open(summary_file, "a", encoding="utf-8") as f:
        f.write(f"### Run {timestamp} [{status}]\n")
        f.write(f"- **Command:** `{command}`\n")
        f.write(f"- **Exit Code:** `{exit_code}`\n")
        f.write(f"- **Raw Log:** `{raw_log_file}`\n\n")

    if exit_code == 0:
        print(f"\n[✓] Logged successfully to {raw_log_file}")
    else:
        print(f"\n[FAIL] Exit code: {exit_code}")
        print(f"[✓] Logged failure to {raw_log_file}")

if __name__ == "__main__":
    main()