#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_tokenizer_pack.py — F2b parte 1: tokenizer.json → ming-tokenizer.bin

Compacta o tokenizer BPE do Ming (embutido no safetensors) para o binário
que o motor C carrega:
  [magic MINGTOK][u32 versão]
  [u32 n_vocab][vocab: id ordem crescente, cada = u32 len + utf8 bytes]
  [u32 n_merges][cada = u32 idA, u32 idB, u32 rank, u32 idMerged]
  [u32 n_added][cada = u32 id, u32 len, utf8 bytes]
  [u32 n_bytemap][cada = u32 len, utf8 bytes]   # 256 entradas byte→unicode

Uso:  <python do venv comfy> ming_tokenizer_pack.py <tokenizer.json> <saida.bin>
"""
import json, struct, sys

def bytes_to_unicode():
    bs = list(range(ord('!'), ord('~')+1)) + list(range(ord('¡'), ord('¬')+1)) + list(range(ord('®'), ord('ÿ')+1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

def main(tok_json_path, out_path):
    d = json.loads(open(tok_json_path, encoding='utf-8').read())
    m = d['model']
    assert m['type'] == 'BPE'
    vocab = m['vocab']            # str -> id
    merges = m['merges']          # [[a,b], ...] em ordem de rank
    added = d.get('added_tokens', [])
    bm = bytes_to_unicode()

    # merges -> (idA, idB, rank, idMerged); ambos os lados precisam existir no vocab
    triples = []
    for rank, pair in enumerate(merges):
        a, b = pair[0], pair[1]
        ia, ib = vocab.get(a), vocab.get(b)
        merged = a + b
        im = vocab.get(merged)
        if ia is None or ib is None or im is None:
            print(f"AVISO: merge rank {rank} sem vocab ({a!r}+{b!r}) — pulando")
            continue
        triples.append((ia, ib, rank, im))

    with open(out_path, 'wb') as f:
        f.write(b'MINGTOK')
        f.write(struct.pack('<I', 1))
        # vocab em ordem de id
        vocab_ordenado = sorted(vocab.items(), key=lambda kv: kv[1])
        f.write(struct.pack('<I', len(vocab_ordenado)))
        for s, i in vocab_ordenado:
            b = s.encode('utf-8')
            f.write(struct.pack('<I', len(b))); f.write(b)
        # merges
        f.write(struct.pack('<I', len(triples)))
        for ia, ib, rank, im in triples:
            f.write(struct.pack('<IIII', ia, ib, rank, im))
        # added tokens
        f.write(struct.pack('<I', len(added)))
        for t in added:
            b = t['content'].encode('utf-8')
            f.write(struct.pack('<II', t['id'], len(b))); f.write(b)
        # bytemap 256
        f.write(struct.pack('<I', 256))
        for i in range(256):
            b = bm[i].encode('utf-8')
            f.write(struct.pack('<I', len(b))); f.write(b)
    print(f"ok: {len(vocab_ordenado)} vocab | {len(triples)} merges | {len(added)} added → {out_path}")

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
