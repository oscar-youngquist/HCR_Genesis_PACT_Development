"""Use the production opt-in solver snapshot hook, without new solves."""
import torch

class SolverTelemetry:
    def __init__(self,n,device):
        self.status=torch.full((n,2),-999,device=device,dtype=torch.int64)
        self.iterations=torch.full_like(self.status,-1)
        self.status_valid=torch.zeros_like(self.status,dtype=torch.bool)
        self.iterations_valid=torch.zeros_like(self.status,dtype=torch.bool)
        self.owners=torch.arange(n,device=device)
    def begin(self,owners):
        self.owners=owners
        self.status.fill_(-999);self.iterations.fill_(-1)
        self.status_valid.zero_();self.iterations_valid.zero_()
    def before(self,qp,problem,data,stage,rows):
        for backend in qp._backend_instances.values():backend.capture_details_enabled=True
        return self.owners[rows],0 if stage=='primary' else 1
    def after(self,packet,result=None,accepted=None,error=None):
        if result is None or result.snapshot is None:return
        rows,column=packet
        for key,target,valid in (('status',self.status,self.status_valid),('iter',self.iterations,self.iterations_valid)):
            value=result.snapshot.get(key)
            if value is not None:
                # Native snapshot owns its data; discard padded capacity rows.
                value=value.reshape(-1)[:len(rows)].to(device=target.device,dtype=target.dtype,non_blocking=True)
                if value.numel()!=len(rows):continue
                target[rows,column]=value;valid[rows,column]=True
    def fields(self):
        return dict(qp_backend_status=self.status.clone(),qp_backend_status_valid=self.status_valid.clone(),
                    qp_backend_iterations=self.iterations.clone(),qp_backend_iterations_valid=self.iterations_valid.clone())
