from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(56201)
root = Path('/build/data')

def make(base, n, detectors):
    for d in ['test', 'masks'] + ['maps/'+x for x in detectors]:
        (base/d).mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:128, :128]
    for i in range(n):
        noise = rng.normal(size=(128,128))
        texture = gaussian_filter(noise, 2.0)
        texture = np.clip(128 + 85*texture, 0,255)
        mask = np.zeros((128,128), dtype=bool)
        if i % 3 != 0:
            for j in range(1 + (i % 4)):
                cy, cx = rng.integers(8,120,size=2)
                ry, rx = rng.integers(2,12,size=2)
                mask |= ((yy-cy)/ry)**2 + ((xx-cx)/rx)**2 <= 1
            if i % 5 == 0:
                x, y = rng.integers(15,110,size=2)
                for k in range(12):
                    mask[y+k,x+k] = True
        image = np.clip(texture + mask*rng.choice([-55,55]), 0,255).astype('uint8')
        Image.fromarray(image).save(base/'test'/f'{i:03}.png')
        Image.fromarray(mask.astype('uint8')*255).save(base/'masks'/f'{i:03}.png')
        for index, name in enumerate(detectors):
            raw = gaussian_filter(rng.normal(size=(128,128)), 1.3+index*.7)
            raw = raw/(raw.std()+1e-9) + gaussian_filter(mask.astype(float), 1.2+index)* (1.4-index*.2)
            raw += (i % 7)*.17
            if index == 1: raw = raw[::2,::2]
            # Quantization creates ties both within and across images.
            raw = (np.rint(raw*32)/32).astype('float32')
            np.save(base/'maps'/name/f'{i:03}.npy',raw, allow_pickle=False)
    for j,name in enumerate(detectors):
        (base/'maps'/name/'meta.json').write_text('{"height": %d, "width": %d}\n' % ((128 if j==0 else 64), (128 if j==0 else 64)))
make(root,160,['atlas','boreal'])
make(root/'practice',12,['atlas'])
