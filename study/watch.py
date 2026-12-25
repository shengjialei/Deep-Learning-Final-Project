"""只读已提交的终点，增量离线核验。进度与数值分开写，避免训练按测试表现选模。"""
import time,subprocess,sys
from .run import ROOT,config


def watch():
    c=config('formal')
    tasks={(s,g) for s in c.seeds for g in c.groups}
    running={}
    deadline=time.monotonic()+4*3600
    while tasks or running:
        for key,proc in list(running.items()):
            if proc.poll() is not None:
                if proc.returncode:raise RuntimeError(key)
                del running[key]
        for s,g in sorted(tasks):
            if len(running)>=2:break
            if (ROOT/'analysis'/f'{s}-{g}.json').exists():
                tasks.remove((s,g))
            elif (ROOT/'formal'/str(s)/g/'024.pt').exists():
                running[s,g]=subprocess.Popen([sys.executable,'-m','study.offline',str(s),g])
                tasks.remove((s,g))
        if time.monotonic()>deadline:raise TimeoutError(tasks)
        if tasks or running:time.sleep(12)
    print('AUDIT_OK',flush=True)


if __name__=='__main__':watch()
