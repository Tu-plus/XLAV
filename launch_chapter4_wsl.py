"""Keep the Windows host awake while its chosen WSL CUDA job runs."""
import ctypes
import json
import subprocess
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LOG=ROOT/'setup_wsl_launcher.log'
STATUS=ROOT/'results'/'chapter4_main'/'status.json'
def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        linux_script=subprocess.check_output(['wsl.exe','--exec','wslpath','-a',str(ROOT/'launch_chapter4_wsl.sh')],text=True).strip()
        with LOG.open('a',encoding='utf-8') as log:
            result=subprocess.run(['wsl.exe','--exec','bash',
                linux_script,'--wait-download'],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            info=json.loads(STATUS.read_text(encoding='utf-8-sig')) if STATUS.exists() else {}
            info.update(state='failed',launcher_exit_code=result.returncode,log=str(LOG),updated_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            STATUS.write_text(json.dumps(info),encoding='utf-8')
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':main()
