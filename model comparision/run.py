"""One command to simulate, verify, export panel data and recreate both figures."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for script in ['simulate.py','verify.py','source_data.py','plot.py']:
    subprocess.run([sys.executable,str(root/script)],cwd=root,check=True)
