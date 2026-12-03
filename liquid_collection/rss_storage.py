"""Evaluation-only fixed GPU blocks, pinned D2H staging and bounded writer."""
import queue
import os
import threading
import time
from pathlib import Path
import numpy as np
import torch
from .rss_scenarios import atomic_json, sha
SCHEMA_VERSION='rss_tensor_chunks_v3'

class TensorChunkWriter:
    def __init__(self,path,block=64,slots=3,max_bytes=128*1024**2):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=False)
        if min(block,slots,max_bytes)<1: raise ValueError('Positive buffer limits required')
        self.block,self.slot_count,self.max_bytes=block,slots,max_bytes
        self.free=queue.Queue(slots);self.pending=queue.Queue(slots)
        self.schema=None;self.error=None;self.chunks=[];self.index=0;self.used=0
        self.write_seconds=0.;self.backpressure_seconds=0.;self.copy_gpu_ms=0.;self.copy_stream=None
        self.thread=threading.Thread(target=self._worker,daemon=True);self.thread.start()

    def _get(self):
        start=time.perf_counter()
        while True:
            if self.error: raise RuntimeError('Background recording failed') from self.error
            try: slot=self.free.get(timeout=.1);break
            except queue.Empty: pass
        self.backpressure_seconds+=time.perf_counter()-start
        return slot

    def append(self,row):
        row={k:v.detach() for k,v in row.items()}
        schema={k:(list(v.shape),str(v.dtype)) for k,v in row.items()}
        if self.schema is None:
            self.schema=schema
            byte_count=sum(v.numel()*v.element_size() for v in row.values())*self.block*self.slot_count*2
            if byte_count>self.max_bytes: raise ValueError(f'Recording needs {byte_count} bytes above explicit cap')
            for _ in range(self.slot_count):
                gpu={k:torch.empty((self.block,*v.shape),device=v.device,dtype=v.dtype) for k,v in row.items()}
                host={k:torch.empty_like(v,device='cpu',pin_memory=v.is_cuda) for k,v in gpu.items()}
                self.free.put((gpu,host))
            self.slot=self._get();self.cuda=next(iter(row.values())).is_cuda
            if self.cuda:self.copy_stream=torch.cuda.Stream(device=next(iter(row.values())).device)
            atomic_json(self.path/'schema.json',dict(version=SCHEMA_VERSION,fields=schema,
                invalid='floating unavailable values are NaN plus explicit valid masks',
                max_buffer_bytes=byte_count,block=self.block,slots=self.slot_count))
        if schema!=self.schema: raise ValueError('Telemetry shape/dtype changed')
        for k,v in row.items():self.slot[0][k][self.used].copy_(v)
        self.used+=1
        if self.used==self.block:self.flush()

    def flush(self):
        if not self.used:return
        gpu,host=self.slot
        if self.cuda:
            self.copy_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.copy_stream):
                start=torch.cuda.Event(enable_timing=True);start.record(self.copy_stream)
                for k in gpu:host[k][:self.used].copy_(gpu[k][:self.used],non_blocking=True)
                end=torch.cuda.Event(enable_timing=True);end.record(self.copy_stream)
                event=(start,end)
        else:
            for k in gpu:host[k][:self.used].copy_(gpu[k][:self.used])
            event=None
        self.pending.put((self.index,self.used,self.slot,event));self.index+=1;self.used=0
        self.slot=self._get()

    def _worker(self):
        try:
            while True:
                item=self.pending.get()
                if item is None:return
                index,count,slot,event=item
                if event is not None:
                    event[1].synchronize();self.copy_gpu_ms+=event[0].elapsed_time(event[1])
                start=time.perf_counter();name=f'chunk-{index:06d}.npz'
                path=self.path/name;temp=path.with_suffix('.npz.tmp')
                with temp.open('wb') as f:
                    np.savez_compressed(f,**{k:v[:count].numpy() for k,v in slot[1].items()})
                    f.flush();os.fsync(f.fileno())
                temp.replace(path)
                self.chunks.append(dict(file=name,samples=count,sha256=sha(path)))
                atomic_json(self.path/'chunks.json',self.chunks)
                self.write_seconds+=time.perf_counter()-start;self.free.put(slot)
        except BaseException as e:self.error=e

    def finish(self,metadata=None):
        if self.error:raise RuntimeError('Writer failed; no completion marker') from self.error
        self.flush();self.pending.put(None);self.thread.join()
        if self.error:raise RuntimeError('Writer failed; no completion marker') from self.error
        atomic_json(self.path/'complete.json',dict(status='complete',chunks=self.chunks,
            schema_sha256=sha(self.path/'schema.json'),
            write_seconds=self.write_seconds,backpressure_seconds=self.backpressure_seconds,**(metadata or {})))

def verified(path):
    import json
    path=Path(path)
    if not (path/'complete.json').exists():return False
    d=json.loads((path/'complete.json').read_text())
    schema=json.loads((path/'schema.json').read_text())
    if schema['version']!=SCHEMA_VERSION or d.get('schema_sha256')!=sha(path/'schema.json'):
        raise ValueError('Incompatible/corrupt recording schema')
    for c in d['chunks']:
        if sha(path/c['file'])!=c['sha256']:raise ValueError('Corrupt recorded chunk')
    return d['status']=='complete'


def durable_chunks(path, partial=False):
    """Read only atomically indexed, hash-verified chunks after a crash."""
    import json
    path=Path(path)
    schema=json.loads((path/'schema.json').read_text())
    if schema['version']!=SCHEMA_VERSION:raise ValueError('Incompatible recording schema')
    marker=path/'complete.json'
    if marker.exists():
        completed=json.loads(marker.read_text())
        if completed.get('schema_sha256')!=sha(path/'schema.json'):raise ValueError('Corrupt recording schema')
        specs=completed['chunks']
    elif partial and (path/'chunks.json').exists():specs=json.loads((path/'chunks.json').read_text())
    else:raise ValueError(f'No durable chunk index: {path}')
    for spec in specs:
        if sha(path/spec['file'])!=spec['sha256']:raise ValueError(f'Corrupt chunk: {path/spec["file"]}')
        with np.load(path/spec['file'],allow_pickle=False) as data:
            if set(data.files)!=set(schema['fields']):raise ValueError('Chunk field/schema mismatch')
            for key,value in data.items():
                shape,dtype=schema['fields'][key]
                if list(value.shape)!=[spec['samples'],*shape] or 'torch.'+str(value.dtype)!=dtype:
                    raise ValueError(f'Chunk shape/dtype mismatch: {key}')
            yield dict(data)


def recoverable_episodes(path, decimation):
    """An episode is durable only if terminal control AND physics are on disk.

    GPU-only tails are explicitly interrupted episodes and must be restarted.
    This scans offline, never adds per-step synchronization to collection.
    """
    path=Path(path);terminal={};last={}
    if not (path/'control/chunks.json').exists() or not (path/'physics/chunks.json').exists():return []
    for block in durable_chunks(path/'control',partial=True):
        mask=block['terminal'] & block['valid_episode'] & (block['episode_id']>=0)
        for eid,tick in zip(block['episode_id'][mask],block['control_id'][mask]):terminal[int(eid)]=int(tick)
    for block in durable_chunks(path/'physics',partial=True):
        mask=block['valid_episode'] & (block['episode_id']>=0) & (block['substep_id']==decimation-1)
        for eid,tick in zip(block['episode_id'][mask],block['control_id'][mask]):last[int(eid)]=int(tick)
    return sorted(eid for eid,tick in terminal.items() if last.get(eid,-1)>=tick)
