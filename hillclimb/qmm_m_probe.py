import time, mlx.core as mx, sys
from mlx_dspark import skinny_qmm as sk
print("nax_available", mx.metal.is_nax_available() if hasattr(mx.metal,"is_nax_available") else "n/a")
# Qwen3.5-4B-ish shapes: hidden 2560, mlp 9216
shapes=[(9216,2560),(2560,9216),(4096,2560)]
NW=12
def chain(f,x,n=20):
    y=x
    mx.eval(y); t=time.perf_counter()
    for i in range(n):
        y=f(y,i); 
    mx.eval(y); return (time.perf_counter()-t)/n*1e3
for N,K in shapes:
    ws=[mx.quantize(mx.random.normal((N,K)).astype(mx.bfloat16),group_size=64,bits=4) for _ in range(NW)]
    mx.eval([t for w in ws for t in w])
    print(f"shape N={N} K={K}")
    for M in (1,2,4,5,8,12,16,17,24,32):
        x=mx.random.normal((M,K)).astype(mx.bfloat16)
        def stock(y,i):
            w,s,b=ws[i%NW]; o=mx.quantized_matmul(y,w,s,b,transpose=True,group_size=64,bits=4)
            return y+o[:, :K] if N>=K else y+mx.pad(o,[(0,0),(0,K-N)])
        stock(x,0); chain(stock,x,5)
        a=min(chain(stock,x) for _ in range(3))
        print(f"  M={M:3d} stock {a:.3f} ms")
