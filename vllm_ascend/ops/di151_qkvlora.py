import torch
from vllm_ascend.ops.deepgemm import load_deepgemm

@torch.library.custom_op('di151::qkv_lora',mutates_args=())
def project(x:torch.Tensor,wa:torch.Tensor,sa:torch.Tensor,wb:torch.Tensor,sb:torch.Tensor,
            qw:torch.Tensor,kw:torch.Tensor,rope:torch.Tensor,eps:float,actual_n:int,activation:torch.Tensor | None,scale:torch.Tensor | None)->tuple[torch.Tensor,torch.Tensor]:
    from tile_kernels.quant import per_token_cast
    m=x.shape[0]
    a=(activation,scale) if activation is not None else per_token_cast(x,fmt='e4m3',num_per_channels=32,round_sf=True,use_packed_ue8m0=True,use_tma_aligned_col_major_sf=True)
    q=x.new_empty((m,wb.shape[0]))
    cache=torch.empty(((m+127)//128,128,1,528),device=x.device,dtype=torch.uint8)
    pos=torch.arange(m,device=x.device,dtype=torch.int32)
    load_deepgemm().experimental.v41f_qkv_lora(a,(wa,sa),(wb,sb),qw,kw,pos,rope.contiguous(),pos,q,cache,eps)
    return q[:,:actual_n].contiguous(),cache.reshape(-1,528)[:m].contiguous()

@project.register_fake
def fake(x,wa,sa,wb,sb,qw,kw,rope,eps,actual_n,activation,scale):
    return x.new_empty((x.shape[0],actual_n)),x.new_empty((x.shape[0],528),dtype=torch.uint8)

def prepare(attn,module_key,weights_dir,weight_map):
    from safetensors import safe_open
    from pathlib import Path
    n=attn.wq_b.weight.shape[0]
    if n not in (32768,36864):return
    with safe_open(Path(weights_dir)/weight_map[f'{module_key}.attn.wq_b.scale'],framework='pt',device='cpu') as f:
        raw=f.get_tensor(f'{module_key}.attn.wq_b.scale')
    sf=raw.view(torch.uint8).repeat_interleave(32,0).to(attn.wq_b.weight.device)
    padded=((n+3583)//3584)*3584
    w=torch.zeros((padded,1280),device=attn.wq_b.weight.device,dtype=torch.float8_e4m3fn)
    w[:n].copy_(attn.wq_b.weight)
    scales=torch.full((padded,40),127,device=w.device,dtype=torch.uint8);scales[:n].copy_(sf)
    attn.register_buffer('_di_qb',w,persistent=False)
    attn.register_buffer('_di_sb',scales.view(torch.int16).T.contiguous().T,persistent=False)
    attn.register_buffer('_di_qw',(attn.q_norm.weight*0.5).contiguous(),persistent=False)
    attn._di_qb_n=n
