import json
from pathlib import Path

notebook_path = Path("kaggle_videoswin_wavlm_multimodal_training.ipynb")

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

modified = False

for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    
    source = cell["source"]
    source_str = "".join(source)
    
    # 1. Update CrossAttentionFusion forward
    old_fusion = (
        "    def forward(self, video_seq: torch.Tensor, audio_seq: torch.Tensor):\n"
        "        video_proj = self.video_proj(video_seq)\n"
        "        audio_proj = self.audio_proj(audio_seq)\n"
        "        video_ctx, video_attn_weights = self.cross_attn_video(video_proj, audio_proj, audio_proj)\n"
        "        audio_ctx, audio_attn_weights = self.cross_attn_audio(audio_proj, video_proj, video_proj)\n"
    )
    new_fusion = (
        "    def forward(self, video_seq: torch.Tensor, audio_seq: torch.Tensor):\n"
        "        video_proj = self.video_proj(video_seq)\n"
        "        audio_proj = self.audio_proj(audio_seq)\n"
        "        if audio_proj.size(1) == 1:\n"
        "            audio_proj = audio_proj.repeat(1, video_proj.size(1), 1)\n"
        "        elif video_proj.size(1) == 1:\n"
        "            video_proj = video_proj.repeat(1, audio_proj.size(1), 1)\n"
        "        video_ctx, video_attn_weights = self.cross_attn_video(video_proj, audio_proj, audio_proj)\n"
        "        audio_ctx, audio_attn_weights = self.cross_attn_audio(audio_proj, video_proj, video_proj)\n"
    )
    
    # 2. Update compute_aux_logits
    old_aux = (
        "    def compute_aux_logits(self, video_features: torch.Tensor, audio_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:\n"
        "        video_aux_logits = self.video_aux_head(video_features.mean(dim=1))\n"
        "        audio_aux_logits = self.audio_aux_head(audio_features.mean(dim=1))\n"
        "        return video_aux_logits, audio_aux_logits\n"
    )
    new_aux = (
        "    def compute_aux_logits(self, video_features: torch.Tensor, audio_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:\n"
        "        video_aux_logits = self.video_aux_head(video_features.detach().mean(dim=1))\n"
        "        audio_aux_logits = self.audio_aux_head(audio_features.detach().mean(dim=1))\n"
        "        return video_aux_logits, audio_aux_logits\n"
    )
    
    # 3. Update infonce_loss
    old_infonce = (
        "def infonce_loss(video_features: torch.Tensor, audio_features: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:\n"
        "    v = F.normalize(video_features, dim=1)\n"
        "    a = F.normalize(audio_features, dim=1)\n"
        "    sim = (v @ a.T) / temperature\n"
        "    labels = torch.arange(sim.size(0), device=sim.device)\n"
        "    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))\n"
    )
    new_infonce = (
        "def infonce_loss(video_features: torch.Tensor, audio_features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:\n"
        "    consistent_mask = (labels == 0) | (labels == 3)\n"
        "    if not consistent_mask.any():\n"
        "        return torch.tensor(0.0, device=video_features.device)\n"
        "    v = video_features[consistent_mask]\n",
        "    a = audio_features[consistent_mask]\n",
        "    v = F.normalize(v, dim=1)\n"
        "    a = F.normalize(a, dim=1)\n"
        "    sim = (v @ a.T) / temperature\n"
        "    targets = torch.arange(sim.size(0), device=sim.device)\n"
        "    return 0.5 * (F.cross_entropy(sim, targets) + F.cross_entropy(sim.T, targets))\n"
    )
    
    # Normalize potential carriage return variations
    source_str_norm = source_str.replace("\r\n", "\n")
    old_fusion_norm = old_fusion.replace("\r\n", "\n")
    new_fusion_norm = new_fusion.replace("\r\n", "\n")
    old_aux_norm = old_aux.replace("\r\n", "\n")
    new_aux_norm = new_aux.replace("\r\n", "\n")
    old_infonce_norm = old_infonce.replace("\r\n", "\n")
    new_infonce_norm = "".join(new_infonce).replace("\r\n", "\n")
    
    # 4. Update stage_0_contrastive call
    old_call = "loss = infonce_loss(vf.mean(dim=1), af.mean(dim=1))"
    new_call = "loss = infonce_loss(vf.mean(dim=1), af.mean(dim=1), batch['label'])"
    
    if old_fusion_norm in source_str_norm:
        source_str_norm = source_str_norm.replace(old_fusion_norm, new_fusion_norm)
        print("Updated CrossAttentionFusion")
        modified = True
        
    if old_aux_norm in source_str_norm:
        source_str_norm = source_str_norm.replace(old_aux_norm, new_aux_norm)
        print("Updated MultimodalDeepfakeModel compute_aux_logits")
        modified = True
        
    if old_infonce_norm in source_str_norm:
        source_str_norm = source_str_norm.replace(old_infonce_norm, new_infonce_norm)
        print("Updated infonce_loss")
        modified = True
        
    if old_call in source_str_norm:
        source_str_norm = source_str_norm.replace(old_call, new_call)
        print("Updated stage_0_contrastive infonce_loss call")
        modified = True
        
    if modified:
        # Re-split into lines for jupyter json format
        cell["source"] = [line + "\n" for line in source_str_norm.split("\n")][:-1]
        # Avoid empty last line issue if it didn't end with newline originally
        if not source_str_norm.endswith("\n"):
            cell["source"][-1] = cell["source"][-1].rstrip("\n")

if modified:
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Successfully wrote modified notebook.")
else:
    print("No matches found. Notebook was not modified.")
