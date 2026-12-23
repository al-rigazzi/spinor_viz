"""Fail-closed wrapper around blue_verification_B1a_B3b.py (Blue's script, left
byte-identical).  Runs it, requires a nonzero number of printed True checks and
zero printed False checks, and propagates that to the exit code (r28)."""
import subprocess, sys, os, re
here=os.path.dirname(os.path.abspath(__file__)); script=os.path.join(here,"..","blue_verification_B1a_B3b.py")
r=subprocess.run([sys.executable,script],capture_output=True,text=True,cwd=os.path.dirname(script))
out=r.stdout; nT=len(re.findall(r"\bTrue\b",out)); nF=len(re.findall(r"\bFalse\b",out))
ok=(r.returncode==0) and nT>0 and nF==0
print(out.rstrip()); print("="*70)
print(f"SUMMARY blue_checks_gate: True={nT} False={nF} script_exit={r.returncode} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
