"""GLM-4.6V-Flash for transformers 4.57.1.

The repo (zai-org/GLM-4.6V-Flash, 2025-12) is written for transformers >= 5.0.0rc0.  Its architecture is the
Glm4v of GLM-4.1V-9B-Thinking, which 4.57.1 has; only the file formats differ:
  * config.json: 5.x keeps the text rotary settings in text_config.rope_parameters {mrope_section, partial_rotary_factor,
    rope_theta, rope_type}; 4.57.1 reads text_config.rope_theta, .partial_rotary_factor and .rope_scaling
    {rope_type, mrope_section} (the format of GLM-4.1V-9B-Thinking's own config).  Same numbers, old keys.
  * preprocessor_config.json: image_processor_type Glm46VImageProcessor / processor_class Glm46VProcessor do not exist
    in 4.57.1 -> Glm4vImageProcessor / Glm4vProcessor; every value (size, mean, std, patch, merge) unchanged.
  * video_preprocessor_config.json: Glm46VVideoProcessor -> Glm4vVideoProcessor (the processor loads it; no video here).
  * tokenizer_config.json: tokenizer_class 'PreTrainedTokenizer' (5.x generic) -> PreTrainedTokenizerFast, which loads
    the same tokenizer.json; special tokens unchanged.
Weights, tokenizer.json, chat template and generation config are symlinked, not copied or changed.

python -I scripts/glm46v_tf457.py <src dir> <dst dir>
"""
import json
import os
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
dst.mkdir(parents=True, exist_ok=True)
TRANSLATED = {"config.json", "preprocessor_config.json", "tokenizer_config.json", "video_preprocessor_config.json"}
for nm in TRANSLATED:          # never write a translated file THROUGH a symlink left by an earlier run (into src)
    if (dst / nm).is_symlink():
        (dst / nm).unlink()
for p in sorted(src.iterdir()):
    if p.name.startswith(".") or p.name in TRANSLATED:
        continue
    link = dst / p.name
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(p, link)

cfg = json.loads((src / "config.json").read_text())
t = cfg["text_config"]
rp = t.pop("rope_parameters")
assert set(rp) == {"mrope_section", "partial_rotary_factor", "rope_theta", "rope_type"}, rp
t["rope_theta"] = rp["rope_theta"]
t["partial_rotary_factor"] = rp["partial_rotary_factor"]
t["rope_scaling"] = {"rope_type": rp["rope_type"], "mrope_section": rp["mrope_section"]}
cfg["transformers_version"] = "4.57.1"
cfg["_translated_from"] = "zai-org/GLM-4.6V-Flash config.json (transformers 5.0.0rc0 format), scripts/glm46v_tf457.py"
(dst / "config.json").write_text(json.dumps(cfg, indent=2))

pp = json.loads((src / "preprocessor_config.json").read_text())
assert pp["image_processor_type"] == "Glm46VImageProcessor" and pp["processor_class"] == "Glm46VProcessor", pp
pp["image_processor_type"], pp["processor_class"] = "Glm4vImageProcessor", "Glm4vProcessor"
(dst / "preprocessor_config.json").write_text(json.dumps(pp, indent=2))

vp = json.loads((src / "video_preprocessor_config.json").read_text())       # images only here; loaded by the processor
assert vp["video_processor_type"] == "Glm46VVideoProcessor" and vp["processor_class"] == "Glm46VProcessor", vp
vp["video_processor_type"], vp["processor_class"] = "Glm4vVideoProcessor", "Glm4vProcessor"
(dst / "video_preprocessor_config.json").write_text(json.dumps(vp, indent=2))

tc = json.loads((src / "tokenizer_config.json").read_text())
assert tc["tokenizer_class"] == "PreTrainedTokenizer", tc["tokenizer_class"]
tc["tokenizer_class"] = "PreTrainedTokenizerFast"
(dst / "tokenizer_config.json").write_text(json.dumps(tc, indent=2))
print("text rope:", {k: t[k] for k in ("rope_theta", "partial_rotary_factor", "rope_scaling")})
print("linked:", sorted(p.name for p in dst.iterdir() if p.is_symlink()))
