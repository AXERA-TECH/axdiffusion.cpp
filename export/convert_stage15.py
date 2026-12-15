#!/usr/bin/env python3
"""Pack the H3 latent upscaler and the H3->LTX adapter into refine/stage15.safetensors for axdiffusion.

Tensors stay BF16. 3x3x3 convolutions of the upscaler are stored as [kD,kH,kW,OC,IC]; the per-block
modulation of the upscaler (fixed scale 2) is folded into two [512] vectors, as the reference host code does.
usage: convert_stage15.py UPSCALER.safetensors ADAPTER.safetensors H3_LATENT_UPSCALER.py OUT.safetensors
"""
import json, re, struct, sys
import numpy as np

def read_st(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); h.pop('__metadata__', None)
    base = 8 + n; out = {}
    for k, v in h.items():
        assert v['dtype'] == 'BF16', (k, v['dtype'])
        f.seek(base + v['data_offsets'][0])
        out[k] = np.frombuffer(f.read(v['data_offsets'][1] - v['data_offsets'][0]), dtype=np.uint16).reshape(v['shape'])
    return out

def to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def to_bf16(x):  # round to nearest even, like torch
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)

def silu(x):
    return x / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)

def constants(path, name):
    src = open(path).read()
    m = re.search(name + r"[^=]*=\s*\(([^)]*)\)", src)
    return np.array([float(v) for v in m.group(1).replace('\n', ' ').split(',') if v.strip()], dtype=np.float32)

up, ad = read_st(sys.argv[1]), read_st(sys.argv[2])
out = {}
def put(name, a): out[name] = np.ascontiguousarray(a)
def prepack(w): return np.transpose(w, (2, 3, 4, 0, 1))

mean, std = constants(sys.argv[3], 'H3_LATENTS_MEAN'), constants(sys.argv[3], 'H3_LATENTS_STD')
assert mean.size == 24 and std.size == 24
put('up.mean', to_bf16(mean)); put('up.std', to_bf16(std))
put('up.conv_in.w', prepack(up['conv_in.weight'])); put('up.conv_in.b', up['conv_in.bias'])
put('up.conv_out.w', prepack(up['conv_out.weight'])); put('up.conv_out.b', up['conv_out.bias'])
put('up.norm_out.w', up['norm_out.weight']); put('up.norm_out.b', up['norm_out.bias'])
emb = to_f32(up['embed.0.weight']) @ np.array([[1.0]], dtype=np.float32) + to_f32(up['embed.0.bias'])[:, None]  # scale - 1 = 1
emb = to_f32(up['embed.2.weight']) @ silu(emb) + to_f32(up['embed.2.bias'])[:, None]
emb_act = silu(emb)
layout = {}
for prefix in ('in_blocks', 'out_blocks'):
    idx = sorted({int(k.split('.')[1]) for k in up if k.startswith(prefix + '.')})
    kinds = []
    for i in idx:
        p, d = '%s.%d.' % (prefix, i), 'up.%s.%d.' % (prefix[:-7], i)
        if p + 'emb_layers.1.weight' in up:
            kinds.append('res')
            mod = (to_f32(up[p + 'emb_layers.1.weight']) @ emb_act + to_f32(up[p + 'emb_layers.1.bias'])[:, None])[:, 0]
            put(d + 'mod_scale', to_bf16(mod[:512])); put(d + 'mod_shift', to_bf16(mod[512:]))
            put(d + 'in_norm.w', up[p + 'in_layers.0.weight']); put(d + 'in_norm.b', up[p + 'in_layers.0.bias'])
            put(d + 'in_conv.w', prepack(up[p + 'in_layers.2.weight'])); put(d + 'in_conv.b', up[p + 'in_layers.2.bias'])
            put(d + 'out_norm.w', up[p + 'out_norm.weight']); put(d + 'out_norm.b', up[p + 'out_norm.bias'])
            put(d + 'out_conv.w', prepack(up[p + 'out_layers.2.weight'])); put(d + 'out_conv.b', up[p + 'out_layers.2.bias'])
        else:
            kinds.append('temporal')
            put(d + 'norm.w', up[p + 'norm.weight']); put(d + 'norm.b', up[p + 'norm.bias'])
            put(d + 'dw.w', up[p + 'dwconv.weight']); put(d + 'dw.b', up[p + 'dwconv.bias'])
            put(d + 'pw.w', up[p + 'pwconv.weight'].reshape(512, 512)); put(d + 'pw.b', up[p + 'pwconv.bias'])
    layout[prefix[:-7]] = kinds
nb = len({int(k.split('.')[1]) for k in ad if k.startswith('blocks.')})
put('ad.skip.w', ad['skip.weight'].reshape(128, 384)); put('ad.skip.b', ad['skip.bias'])
put('ad.stem.w', ad['stem.weight']); put('ad.stem.b', ad['stem.bias'])
for i in range(nb):
    p, d = 'blocks.%d.' % i, 'ad.b.%d.' % i
    put(d + 'norm.w', ad[p + 'norm.weight']); put(d + 'norm.b', ad[p + 'norm.bias'])
    put(d + 'spatial.w', ad[p + 'spatial.weight']); put(d + 'spatial.b', ad[p + 'spatial.bias'])
    put(d + 'temporal.w', ad[p + 'temporal.weight']); put(d + 'temporal.b', ad[p + 'temporal.bias'])
    put(d + 'in_proj.w', ad[p + 'in_proj.weight'].reshape(3008, 752)); put(d + 'in_proj.b', ad[p + 'in_proj.bias'])
    put(d + 'out_proj.w', ad[p + 'out_proj.weight'].reshape(752, 1504)); put(d + 'out_proj.b', ad[p + 'out_proj.bias'])
put('ad.final_norm.w', ad['final_norm.weight']); put('ad.final_norm.b', ad['final_norm.bias'])
put('ad.head.w', ad['head.weight'].reshape(128, 752)); put('ad.head.b', ad['head.bias'])

hdr, off = {}, 0
for k, a in out.items():
    n = a.size * 2; pad = 0
    off += pad; hdr[k] = {'dtype': 'BF16', 'shape': list(a.shape), 'data_offsets': [off, off + n], '_pad': pad}; off += n
meta = {'__metadata__': {'format': 'axd_h3_stage15_v1', 'up_in': ','.join(layout['in']), 'up_out': ','.join(layout['out']), 'adapter_blocks': str(nb)}}
pads = {k: v.pop('_pad') for k, v in hdr.items()}
meta.update(hdr)
js = json.dumps(meta, separators=(',', ':')).encode(); js += b' ' * ((-(8 + len(js))) % 64)
with open(sys.argv[4], 'wb') as f:
    f.write(struct.pack('<Q', len(js))); f.write(js)
    for k, a in out.items():
        f.write(b'\0' * pads[k]); f.write(a.tobytes())
print('wrote', sys.argv[4], 'tensors', len(out), 'bytes', off, 'layout', {k: len(v) for k, v in layout.items()}, layout['in'])
