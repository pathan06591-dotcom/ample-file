import pathlib, subprocess, sys
for s in sorted(pathlib.Path(__file__).parent.glob("*/analysis.py")):
    print("\n=====", s.parent.name, "=====", flush=True)
    subprocess.run([sys.executable, str(s)], check=True)
