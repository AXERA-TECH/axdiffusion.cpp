#!/usr/bin/env python3
"""Repack the LTX FP8-block transformer pack for the axdiffusion refiner: only the tensors of the video path are
kept (the audio branch is not run). Tensors are stored back to back, those whose size is a multiple of 4096 first,
so the large ones all start on a 4096-byte boundary and the file stays a plain safetensors file.
usage: pack_ltx_refiner.py LTX_FP8BLOCK_DIR OUT_DIR   -> OUT_DIR/shared.safetensors, OUT_DIR/blockNN.safetensors
"""
import json, os, struct, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
def header(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); h.pop('__metadata__', None)
    return f, 8 + n, h
def repack(path, out, keep):
    f, base, h = header(path)
    missing = [k for k in keep if k not in h]
    assert not missing, (path, missing)
    size = lambda k: h[k]['data_offsets'][1] - h[k]['data_offsets'][0]
    order = [k for k in keep if size(k) % 4096 == 0] + [k for k in keep if size(k) % 4096]
    hdr, off = {}, 0
    for k in order:
        hdr[k] = {'dtype': h[k]['dtype'], 'shape': h[k]['shape'], 'data_offsets': [off, off + size(k)]}; off += size(k)
    js = json.dumps({'__metadata__': {'format': 'pt'}, **hdr}, separators=(',', ':')).encode()
    js += b' ' * ((-(8 + len(js))) % 4096)
    with open(out, 'wb') as o:
        o.write(struct.pack('<Q', len(js))); o.write(js)
        for k in order:
            f.seek(base + h[k]['data_offsets'][0]); o.write(f.read(size(k)))
    return off
block = []
for a in ('attn1', 'attn2'):
    for p in ('to_q', 'to_k', 'to_v', 'to_out.0'):
        block += ['%s.%s.%s' % (a, p, s) for s in ('weight', 'weight_scale', 'bias')]
    block += ['%s.%s' % (a, s) for s in ('q_norm.weight', 'k_norm.weight', 'to_gate_logits.weight', 'to_gate_logits.bias')]
block += ['ff.net.0.proj.weight', 'ff.net.0.proj.weight_scale', 'ff.net.2.weight', 'ff.net.2.weight_scale',
          'scale_shift_table', 'prompt_scale_shift_table']
shared = ['patchify_proj.weight', 'patchify_proj.bias', 'proj_out.weight', 'proj_out.bias', 'scale_shift_table']
for p in ('adaln_single', 'prompt_adaln_single'):
    shared += ['%s.%s' % (p, s) for s in ('emb.timestep_embedder.linear_1.weight', 'emb.timestep_embedder.linear_1.bias',
                                           'emb.timestep_embedder.linear_2.weight', 'emb.timestep_embedder.linear_2.bias',
                                           'linear.weight', 'linear.bias')]
meta = json.load(open(os.path.join(src, 'meta.json')))
total = repack(os.path.join(src, 'shared.pt'), os.path.join(dst, 'shared.safetensors'), shared)
for i in range(meta['num_blocks']):
    total += repack(os.path.join(src, 'blocks', 'block%d.pt' % i), os.path.join(dst, 'block%02d.safetensors' % i), block)
print('wrote', dst, 'blocks', meta['num_blocks'], 'bytes', total)
