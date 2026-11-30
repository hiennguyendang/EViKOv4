# Upstream attribution

- Repository: https://github.com/owlholy/PAdapter
- Pinned source revision: `e0084f4a9d86fca11e41bfc76bd1c64f5991bddd`
- Imported file: upstream `models/adapter.py`, vendored unchanged at
  `src/vendor/models/adapter.py`.
- The upstream README thanks Adaptformer. Cite both the PAdapter paper/repository
  and Adaptformer when discussing this implementation's lineage.

The 3DINO integration is in `src/model.py`. It uses the upstream PAdapter
module with the upstream image defaults (`x_p`, `add`, `p_a_m`, bottleneck 32),
and changes the token length/embedding width to the native 3DINO sequence.
