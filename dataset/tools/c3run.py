"""corpus3 runner: builds the corpus3 DATABASE_URL without printing it, holds the machine awake.

Modes:
  backup <label>                 pg_dump to data/backups/general_war_corpus3_<date>_<label>.dump
  pipe <log> <orchestrator args> run pipeline.orchestrator, append to log
  mod <module> <args>            run python -m <module>
  py <script> <args>             run a python script
"""
import ctypes
import datetime
import os
import subprocess
import sys
import winreg

# Two levels up from dataset/tools/, so the script works wherever the repo is cloned.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PG_BIN = r"C:\Program Files\PostgreSQL\15\bin"


def db_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            url, _ = winreg.QueryValueEx(k, "DATABASE_URL")
    base, _, _ = url.rpartition("/")
    url = f"{base}/general_war_corpus3"
    if "+psycopg" not in url:
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def env() -> dict:
    e = dict(os.environ)
    e["DATABASE_URL"] = db_url()
    e["GENERAL_WAR_DATA_ROOT"] = "data/corpus3"
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def main() -> int:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    mode, args = sys.argv[1], sys.argv[2:]
    e = env()
    if mode == "backup":
        out = os.path.join(REPO, "data", "backups",
                           f"general_war_corpus3_{datetime.date.today():%Y%m%d}_{args[0]}.dump")
        plain = e["DATABASE_URL"].replace("+psycopg", "")
        cmd = [os.path.join(PG_BIN, "pg_dump"), "-Fc", "-f", out, "-d", plain]
        rc = subprocess.call(cmd, cwd=REPO, env=e)
        print(f"backup rc={rc} -> {out}")
        return rc
    if mode == "pipe":
        log = args[0]
        cmd = [sys.executable, "-m", "pipeline.orchestrator", *args[1:]]
        with open(os.path.join(REPO, log), "a", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=REPO, env=e, stdout=fh, stderr=subprocess.STDOUT)
            fh.write(f"\npipe rc={rc}\n")
        print(f"pipe rc={rc}")
        return rc
    if mode == "mod":
        return subprocess.call([sys.executable, "-m", *args], cwd=REPO, env=e)
    if mode == "py":
        return subprocess.call([sys.executable, *args], cwd=REPO, env=e)
    print(f"unknown mode {mode}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
