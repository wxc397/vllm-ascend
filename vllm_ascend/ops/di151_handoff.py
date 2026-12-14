import os
import torch
_pending={}

@torch.library.custom_op('di151::mhc_fp8',mutates_args=())
def handoff(x:torch.Tensor,residual:torch.Tensor,pre:torch.Tensor,post:torch.Tensor,comb:torch.Tensor,
            projection:torch.Tensor,scale:torch.Tensor,base:torch.Tensor,gamma:torch.Tensor,
            norm_eps:float,hc_eps:float,iterations:int)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    from vllm_ascend.ops.dsv41_deepgemm_mhc import mega_mhc_into
    if os.getenv('DI151_FP8_HANDOFF')!='1':
        return mega_mhc_into(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations)
    fp8=torch.empty_like(x,dtype=torch.float8_e4m3fn)
    sf=torch.empty((x.shape[0],x.shape[1]//64),device=x.device,dtype=torch.int16)
    outputs=mega_mhc_into(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations,out_fp8=fp8,out_scale=sf)
    _pending[outputs[1].data_ptr()]=(fp8,sf)
    return outputs

@handoff.register_fake
def fake(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations):
    return tuple(torch.empty_like(v,memory_format=torch.contiguous_format) for v in (residual,x,post,comb,pre))

def take(hidden):
    return _pending.pop(hidden.data_ptr(),None)

@torch.library.custom_op('di151::front_mhc',mutates_args=())
def front_mhc(x:torch.Tensor,residual:torch.Tensor,pre:torch.Tensor,post:torch.Tensor,comb:torch.Tensor,
            projection:torch.Tensor,scale:torch.Tensor,base:torch.Tensor,gamma:torch.Tensor,
            norm_eps:float,hc_eps:float,iterations:int)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    from vllm_ascend.ops.dsv41_deepgemm_mhc import mega_mhc_into
    a=torch.empty_like(x,dtype=torch.float8_e4m3fn)
    sf=torch.empty_strided((x.shape[0],x.shape[1]//64),(1,((x.shape[0]+31)//32)*32),device=x.device,dtype=torch.int16)
    outputs=mega_mhc_into(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations,out_fp8=a,out_gemm_scale=sf)
    return (*outputs,a,sf)

@front_mhc.register_fake
def fake_front(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations):
    a=torch.empty_like(x,dtype=torch.float8_e4m3fn)
    sf=torch.empty_strided((x.shape[0],x.shape[1]//64),(1,((x.shape[0]+31)//32)*32),device=x.device,dtype=torch.int16)
    return (*fake(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations),a,sf)
