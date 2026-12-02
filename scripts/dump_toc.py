import sys, struct
from Crypto.Cipher import AES
key = bytes.fromhex(open(sys.argv[1]).read().strip())
f = open(sys.argv[2], 'rb'); hdr = f.read(16)
magic, n, nlen, enc = struct.unpack('>4sIII', hdr)
toc = AES.new(key, AES.MODE_ECB).decrypt(f.read(n*16 + nlen))
ents, names = toc[:n*16], toc[n*16:]
print(f'entries={n} nameslen={nlen:#x} enc={enc:#x}')
def nm(o): return names[o:names.index(b'\0', o)].decode('latin1')
for i in range(min(n, int(sys.argv[3]))):
    e = ents[i*16:(i+1)*16]
    print(i, e.hex(' ', 4))
print('names head:', names[:300])
