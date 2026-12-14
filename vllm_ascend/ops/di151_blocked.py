import torch
_pages={}
def write(cache,slots,key):
    from vllm_ascend.ops.triton.quantize_mxfp4_indexer import write_mxfp4_indexer_cache
    data,scale=cache
    address=data.data_ptr()
    if address not in _pages:
        _pages[address]=torch.zeros((data.shape[0],64,1,68),device=data.device,dtype=torch.uint8)
    write_mxfp4_indexer_cache(key,slots,data,scale,blocked=_pages[address])
def get(cache):
    return _pages.get(cache[0].data_ptr())
