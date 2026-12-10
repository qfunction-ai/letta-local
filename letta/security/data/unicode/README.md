# Vendored Unicode data (hidden unicode normalization)

Loaded at import time by `letta/security/hidden_unicode.py`. Never fetched at
runtime. Each file keeps its upstream licence header; the Unicode licence text
is vendored alongside as `unicode-license.txt`.

| file | upstream | pinned version | sha256 (prefix) |
|---|---|---|---|
| `emoji-sequences.txt` | unicode.org/Public/emoji/16.0/emoji-sequences.txt | UTS #51, Emoji 16.0 (file header date 2024-05-01) | 3fe3c77e72e8f26d |
| `emoji-variation-sequences.txt` | unicode.org/Public/16.0.0/ucd/emoji/emoji-variation-sequences.txt | UCD 16.0.0 | 71d93ec015011371 |
| `IVD_Sequences.txt` | unicode.org/ivd/data/2025-07-14/IVD_Sequences.txt | IVD registration release 2025-07-14 (CAAPH combined registration) | 0052165369b6c878 |
| `unicode-license.txt` | unicode.org/license.txt | Unicode License v3 | e7a93b009565cfce |

The RGI subdivision-flag list is derived at import from the
`# EMOJI FLAG TAG SEQUENCES` / subdivision-flags section of
`emoji-sequences.txt`.
