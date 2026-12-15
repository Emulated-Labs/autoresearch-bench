import hashlib, pathlib, urllib.request
checks={
'v1.3.0.zip':'0a5fcc05ea492afeaca984a012485f6a15e2259b32f1206d6f36a88c88afc607',
'v1.5.0.zip':'668a7373c2590b9406de3c1652a564e292446fa39f3fbf6815f4c63d3c1a6585',
'v1.6.0.zip':'d0f02f377217f42702e259684e06441edbf5140dddcc34ba9bea56038b38a6ed',
'v1.3.0.mod':'73da47b6338b00a082fd451aa35a3273d3adc09b8e9bba98dab01091e402af6e',
'v1.5.0.mod':'73da47b6338b00a082fd451aa35a3273d3adc09b8e9bba98dab01091e402af6e',
'v1.6.0.mod':'73da47b6338b00a082fd451aa35a3273d3adc09b8e9bba98dab01091e402af6e',
'v1.3.0.info':'744b6a22c0b8ee99535954f8f3c07d43309dd8822fbbf8a9b2cd41318c8af92e',
'v1.5.0.info':'ff3097f266f98eceb9c3dc14eabdaf3b7869fe1aae792a1537deb48b619bd542',
'v1.6.0.info':'d87bbbc4753d56dc51be553f939421d2da5cdfd3c733c888cddbafaef56d7060',
}
d=pathlib.Path('/out/proxy/github.com/google/uuid/@v'); d.mkdir(parents=True)
for name,checksum in checks.items():
 data=urllib.request.urlopen('https://proxy.golang.org/github.com/google/uuid/@v/'+name).read()
 if hashlib.sha256(data).hexdigest()!=checksum: raise ValueError(name)
 (d/name).write_bytes(data)
(d/'list').write_text('v1.3.0\nv1.5.0\nv1.6.0\n')
import zipfile
notice=pathlib.Path('/out/licenses/uuid/LICENSE'); notice.parent.mkdir(parents=True)
with zipfile.ZipFile(d/'v1.6.0.zip') as z: notice.write_bytes(z.read('github.com/google/uuid@v1.6.0/LICENSE'))
