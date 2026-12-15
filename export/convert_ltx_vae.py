#!/usr/bin/env python3
"""Pack the decoder of the LTX convolutional video VAE into refine/ltx_vae.safetensors for axdiffusion.

Tensors stay BF16; 3x3x3 convolutions are stored as [kD,kH,kW,OC,IC]. The decoder blocks are numbered in decoding
order and named by kind (r.N = residual layers, all/time/space = the convolution before a depth-to-space).
usage: convert_ltx_vae.py LTX_VIDEO_VAE_CONV.safetensors OUT.safetensors
"""
import json, struct, sys
import numpy as np

f = open(sys.argv[1], 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); md = h.pop('__metadata__', {})
base = 8 + n
def get(k):
    v = h[k]; assert v['dtype'] == 'BF16', (k, v['dtype'])
    f.seek(base + v['data_offsets'][0])
    return np.frombuffer(f.read(v['data_offsets'][1] - v['data_offsets'][0]), dtype=np.uint16).reshape(v['shape'])
cfg = json.loads(md['config'])['vae']
for key, want in (('causal_decoder', False), ('timestep_conditioning', False), ('norm_layer', 'pixel_norm'),
                  ('patch_size', 4), ('latent_channels', 128), ('spatial_padding_mode', 'zeros')):
    assert cfg.get(key) == want, 'unsupported VAE config: %s=%r' % (key, cfg.get(key))
kinds = {'compress_all': 'all', 'compress_time': 'time', 'compress_space': 'space'}
out = {}
def put(name, a): out[name] = np.ascontiguousarray(a)
def conv(dst, src):
    put(dst + '.w', np.transpose(get(src + '.conv.weight'), (2, 3, 4, 0, 1))); put(dst + '.b', get(src + '.conv.bias'))
put('vae.mean', get('per_channel_statistics.mean-of-means')); put('vae.std', get('per_channel_statistics.std-of-means'))
conv('vae.conv_in', 'decoder.conv_in'); conv('vae.conv_out', 'decoder.conv_out')
layout = []
for i, (name, args) in enumerate(reversed(cfg['decoder_blocks'])):
    src, dst = 'decoder.up_blocks.%d.' % i, 'vae.u.%d.' % i
    if name == 'res_x':
        for l in range(args['num_layers']):
            conv(dst + 'r.%d.c1' % l, src + 'res_blocks.%d.conv1' % l); conv(dst + 'r.%d.c2' % l, src + 'res_blocks.%d.conv2' % l)
        layout.append('res%d' % args['num_layers'])
    else:
        assert name in kinds and not args.get('residual', False), 'unsupported decoder block: %s %r' % (name, args)
        conv(dst + kinds[name], src + 'conv'); layout.append(kinds[name])
used = sum(1 for k in h if k.startswith('decoder.'))
assert used == len(out) - 2, 'decoder has tensors this converter does not know: %d vs %d' % (used, len(out) - 2)

hdr, off = {'__metadata__': {'format': 'axd_ltx_vae_v1', 'blocks': ','.join(layout)}}, 0
for k, a in out.items():
    hdr[k] = {'dtype': 'BF16', 'shape': list(a.shape), 'data_offsets': [off, off + a.size * 2]}; off += a.size * 2
js = json.dumps(hdr, separators=(',', ':')).encode(); js += b' ' * ((-(8 + len(js))) % 64)
with open(sys.argv[2], 'wb') as o:
    o.write(struct.pack('<Q', len(js))); o.write(js)
    for a in out.values(): o.write(a.tobytes())
print('wrote', sys.argv[2], 'tensors', len(out), 'bytes', off, 'blocks', layout)
