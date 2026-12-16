#!/usr/bin/env python3
"""Pack the encoder of the LTX convolutional video VAE for encoding one first frame (image-to-video refinement) into
refine/ltx_vae_encoder.safetensors for axdiffusion.

A single frame with causal replicate padding sees the same frame in all three temporal taps, so each 3x3x3 conv is
stored as the 1x3x3 conv with its temporal taps summed (in float32), layout [1,kH,kW,OC,IC]. conv_in takes the 48
patch channels zero-padded to 64; conv_out keeps the 128 mean channels (the 129th is the unused log-variance).
Blocks are numbered as in the checkpoint; downsampling blocks carry their stride and residual group size.
usage: convert_ltx_vae_encoder.py LTX_VIDEO_VAE_CONV.safetensors OUT.safetensors
"""
import json, struct, sys
import numpy as np

f = open(sys.argv[1], 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); md = h.pop('__metadata__', {})
base = 8 + n
def get(k):
    v = h[k]; assert v['dtype'] == 'BF16', (k, v['dtype'])
    f.seek(base + v['data_offsets'][0])
    raw = np.frombuffer(f.read(v['data_offsets'][1] - v['data_offsets'][0]), dtype=np.uint16).reshape(v['shape'])
    return (raw.astype(np.uint32) << 16).view(np.float32)
def bf16(a):   # round to nearest even
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
cfg = json.loads(md['config'])['vae']
for key, want in (('norm_layer', 'pixel_norm'), ('patch_size', 4), ('latent_channels', 128), ('spatial_padding_mode', 'zeros'),
                  ('encoder_base_channels', 128)):
    assert cfg.get(key, want if key == 'latent_channels' else None) == want, 'unsupported VAE config: %s=%r' % (key, cfg.get(key))
strides = {'compress_space_res': (1, 2, 2), 'compress_time_res': (2, 1, 1), 'compress_all_res': (2, 2, 2)}
out = {}
def conv(dst, src, ic_pad=None, oc_keep=None):
    w = get(src + '.conv.weight').sum(axis=2, keepdims=True)      # [OC,IC,1,3,3]
    b = get(src + '.conv.bias')
    if oc_keep: w, b = w[:oc_keep], b[:oc_keep]
    if ic_pad and w.shape[1] < ic_pad: w = np.concatenate([w, np.zeros((w.shape[0], ic_pad - w.shape[1]) + w.shape[2:], np.float32)], 1)
    out[dst + '.w'] = bf16(np.transpose(w, (2, 3, 4, 0, 1))); out[dst + '.b'] = bf16(b)
out['enc.mean'] = bf16(get('per_channel_statistics.mean-of-means')); out['enc.std'] = bf16(get('per_channel_statistics.std-of-means'))
conv('enc.conv_in', 'encoder.conv_in', ic_pad=64)
conv('enc.conv_out', 'encoder.conv_out', oc_keep=128)
layout, ch = [], 128
for i, (name, args) in enumerate(cfg['encoder_blocks']):
    src, dst = 'encoder.down_blocks.%d.' % i, 'enc.d.%d.' % i
    if name == 'res_x':
        for l in range(args['num_layers']):
            conv(dst + 'r.%d.c1' % l, src + 'res_blocks.%d.conv1' % l); conv(dst + 'r.%d.c2' % l, src + 'res_blocks.%d.conv2' % l)
        layout.append('res%d' % args['num_layers'])
    else:
        assert name in strides, 'unsupported encoder block: %s %r' % (name, args)
        st = strides[name]; out_ch = ch * args['multiplier']
        oc = h[src + 'conv.conv.weight']['shape'][0]
        assert oc * st[0] * st[1] * st[2] == out_ch, (name, oc, out_ch)
        group = ch * st[0] * st[1] * st[2] // out_ch
        conv(dst + 'down', src + 'conv')
        layout.append('down%d%d%d_g%d' % (st + (group,))); ch = out_ch
used = sum(1 for k in h if k.startswith('encoder.'))
assert used == len(out) - 2, 'encoder has tensors this converter does not know: %d vs %d' % (used, len(out) - 2)

hdr, off = {'__metadata__': {'format': 'axd_ltx_vae_encoder_v1', 'blocks': ','.join(layout)}}, 0
for k, a in out.items():
    hdr[k] = {'dtype': 'BF16', 'shape': list(a.shape), 'data_offsets': [off, off + a.size * 2]}; off += a.size * 2
js = json.dumps(hdr, separators=(',', ':')).encode(); js += b' ' * ((-(8 + len(js))) % 64)
with open(sys.argv[2], 'wb') as o:
    o.write(struct.pack('<Q', len(js))); o.write(js)
    for a in out.values(): o.write(a.tobytes())
print('wrote', sys.argv[2], 'tensors', len(out), 'bytes', off, 'blocks', layout)
