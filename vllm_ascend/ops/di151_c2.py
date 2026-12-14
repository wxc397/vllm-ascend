import os
import torch
from vllm_ascend.ops.deepgemm import load_deepgemm

@torch.library.custom_op("di151::c2", mutates_args=())
def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((64,1024),dtype=torch.float32)
    load_deepgemm().bf16_gemm_nt(x,weight,out)
    return out

@project.register_fake
def fake(x,weight):
    return x.new_empty((64,1024),dtype=torch.float32)

@torch.no_grad()
def prepare(model):
    if os.getenv("DI151_C2") != "1":
        return
    if load_deepgemm().get_num_sms()!=28:
        raise RuntimeError("DI151_C2 experiment requires 28 cores")
    count=0
    for mod in model.modules():
        if getattr(mod,'ratio',None)!=2 or not hasattr(mod,'wgate') or not hasattr(mod,'wkv'):
            continue
        g,k=mod.wgate,mod.wkv
        if not all(isinstance(m,torch.nn.Linear) and m.bias is None and
                   m.weight.shape==(512,5120) and m.weight.dtype==torch.float32
                   and m.weight.device.type=='npu' for m in (g,k)):
            raise RuntimeError('Unsupported C2 weight geometry or placement')
        packed=torch.cat((g.weight,k.weight)).to(torch.bfloat16).contiguous()
        x=torch.randn((64,5120),device=packed.device,dtype=torch.bfloat16)
        y=project(x,packed)
        ref=x.float() @ packed.float().T
        torch.testing.assert_close(y,ref,rtol=0.005,atol=0.005)
        original=torch.cat((g(x.float()),k(x.float())),dim=-1)
        rel=(y-original).norm()/original.norm().clamp_min(1e-12)
        if not torch.isfinite(rel) or rel.item()>0.01:
            raise RuntimeError(f'C2 packing relative L2 {rel.item()}')
        mod.register_buffer('_di151_packed',packed,persistent=False)
        count+=1
    if not count:
        raise RuntimeError('No C2 weights prepared')
    print('DI151 C2 packed modules',count,flush=True)
