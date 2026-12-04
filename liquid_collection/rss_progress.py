"""Host-only evaluation progress; no simulator queries, device transfers or files."""
import time
import sys
import shutil


def duration(seconds):
    if seconds is None:return '--:--:--'
    seconds=max(0,round(seconds));hours,seconds=divmod(seconds,3600);minutes,seconds=divmod(seconds,60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class EpisodeProgress:
    def __init__(self,label,total,capacity,episode_steps,dt,interval=10.,clock=time.monotonic,stream=None):
        self.label=label;self.total=total;self.limit=episode_steps;self.dt=dt
        self.ages=[0]*capacity;self.completed=0;self.exposure=0.;self.controls=0
        self.clock=clock;self.started=clock();self.last=self.started;self.interval=interval
        self.stream=sys.stdout if stream is None else stream
        self.interactive=self.stream.isatty()

    def advance(self,active,finished):
        # Existing host-side episode ownership and terminal slot list only.
        self.controls+=1
        for i,on in enumerate(active):
            if on:self.ages[i]+=1;self.exposure+=self.dt
        for i in finished:self.ages[i]=0;self.completed+=1

    def line(self):
        elapsed=self.clock()-self.started
        work=min(self.total*self.limit,self.completed*self.limit+sum(self.ages))
        fraction=work/(self.total*self.limit)
        eta=elapsed*(1-fraction)/fraction if fraction>0 else None
        bar='#'*int(24*fraction)+'-'*(24-int(24*fraction))
        return (f'PROGRESS {self.label} [{bar}] {100*fraction:5.1f}% '
                f'episodes={self.completed}/{self.total} controls={self.controls} '
                f'exposure={self.exposure:.1f} env-s elapsed={duration(elapsed)} '
                f'cohort_ETA~{duration(eta)}')

    def emit(self,force=False):
        now=self.clock()
        if force or now-self.last>=self.interval:
            line=self.line()
            if self.interactive:
                # Leave one column free to avoid terminal autowrap creating new rows.
                width=max(10,shutil.get_terminal_size().columns-1)
                if len(line)>width:
                    tail=width//2
                    line=line[:width-tail-3]+'...'+line[-tail:]
                print('\r\033[2K'+line,end='\n' if self.completed==self.total else '',
                      file=self.stream,flush=True)
            else:
                print(line,file=self.stream,flush=True)
            self.last=now
