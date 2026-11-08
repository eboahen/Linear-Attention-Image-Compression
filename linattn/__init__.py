"""Linear attention for the Swin-ChARM (TCM) learned image compression model.

Submodules (imported explicitly so that `linattn.metrics` works without PyTorch):
  linattn.attention  LinearAttention, swap_attention, count_attention
  linattn.model      build_tcm, load_tcm, load_finetuned
  linattn.metrics    psnr, msssim_db, bd_rate, pad_to_multiple, crop_padding
"""
