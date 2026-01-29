#!/usr/bin/env python
import torch
from transformers import AutoModel, AutoProcessor


class SigLIP2Network:
    def __init__(self, device, model_size: str = "base"):
        """
        Initialize SigLIP2 Network for image and text encoding.
        
        Args:
            device: Device to load model on (cuda/cpu)
            model_size: Model size - "base" (768d), "large" (1024d), or "giant" (1536d)
        """
        siglip2_models = {
            "base": ("google/siglip2-base-patch16-224", 768),
            "large": ("google/siglip2-large-patch16-256", 1024),
            "giant": ("google/siglip2-giant-opt-patch16-256", 1536)
        }
        
        model_name, self.clip_n_dims = siglip2_models[model_size]
        self.model_size = model_size
        
        # Load SigLIP2 model and processor
        self.model = AutoModel.from_pretrained(model_name, device_map="auto").eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.device = device

        self.negatives = ("object", "things", "stuff", "texture")
        self.positives = (" ",)
        with torch.no_grad():
            pos_inputs = self.processor(
                text=list(self.positives),
                padding="max_length",
                max_length=64,
                return_tensors="pt"
            ).to(device)
            self.pos_embeds = self.model.get_text_features(**pos_inputs)
            
            neg_inputs = self.processor(
                text=list(self.negatives),
                padding="max_length",
                max_length=64,
                return_tensors="pt"
            ).to(device)
            self.neg_embeds = self.model.get_text_features(**neg_inputs)
        
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)
        self.neg_embeds /= self.neg_embeds.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def get_relevancy(self, embed: torch.Tensor, positive_id: int) -> torch.Tensor:
        """
        Calculate relevancy scores comparing embeddings to positive and negative phrases.
        
        Args:
            embed: Image embeddings of shape (N, D)
            positive_id: Index of the positive phrase to compare against
            
        Returns:
            Relevancy scores of shape (N, n_negatives, 2)
        """
        phrases_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(embed.dtype)
        output = torch.mm(embed, p.T)
        positive_vals = output[..., positive_id : positive_id + 1]
        negative_vals = output[..., len(self.positives) :]
        repeated_pos = positive_vals.repeat(1, len(self.negatives))

        sims = torch.stack((repeated_pos, negative_vals), dim=-1)
        softmax = torch.softmax(10 * sims, dim=-1)
        best_id = softmax[..., 0].argmin(dim=1)
        return torch.gather(softmax, 1, best_id[..., None, None].expand(best_id.shape[0], len(self.negatives), 2))[
            :, 0, :
        ]

    def encode_image(self, input):
        """
        Encode images using SigLIP2 model.
        
        Args:
            input: Tensor of shape (B, C, H, W) with values in [0, 1] or [0, 255]
            
        Returns:
            Image embeddings of shape (B, D) normalized
        """
        from PIL import Image
        
        # Convert torch tensor to PIL Images for processor
        if input.dim() == 4:
            images = []
            for i in range(input.shape[0]):
                img_tensor = input[i]  # (C, H, W)
                if img_tensor.max() <= 1.0:
                    img_tensor = (img_tensor * 255).to(torch.uint8)
                else:
                    img_tensor = img_tensor.to(torch.uint8)
                img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
                images.append(Image.fromarray(img_np))
            
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        else:
            # Single image tensor (C, H, W)
            if input.max() <= 1.0:
                input = (input * 255).to(torch.uint8)
            else:
                input = input.to(torch.uint8)
            img_np = input.permute(1, 2, 0).cpu().numpy()
            image = Image.fromarray(img_np)
            inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            embeddings = self.model.get_image_features(**inputs)
        
        return embeddings

    def encode_text(self, text_list, device):
        """
        Encode text phrases using SigLIP2 model.
        
        Args:
            text_list: List of text strings to encode
            device: Device to load text inputs on
            
        Returns:
            Text embeddings of shape (len(text_list), D)
        """
        text_inputs = self.processor(
            text=text_list,
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            embeddings = self.model.get_text_features(**text_inputs)
        
        return embeddings
    
    def set_positives(self, text_list):
        """
        Update the positive phrase embeddings.
        
        Args:
            text_list: List of positive text phrases
        """
        self.positives = text_list
        with torch.no_grad():
            pos_inputs = self.processor(
                text=text_list,
                padding="max_length",
                max_length=64,
                return_tensors="pt"
            ).to(self.device)
            self.pos_embeds = self.model.get_text_features(**pos_inputs)
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)
    
    def set_semantics(self, text_list):
        """
        Set semantic label embeddings.
        
        Args:
            text_list: List of semantic label text
        """
        self.semantic_labels = text_list
        with torch.no_grad():
            sem_inputs = self.processor(
                text=text_list,
                padding="max_length",
                max_length=64,
                return_tensors="pt"
            ).to(self.device)
            self.semantic_embeds = self.model.get_text_features(**sem_inputs)
        self.semantic_embeds /= self.semantic_embeds.norm(dim=-1, keepdim=True)
    
    def get_semantic_map(self, sem_map: torch.Tensor) -> torch.Tensor:
        """
        Get semantic predictions from embeddings.
        
        Args:
            sem_map: Multi-level semantic embeddings of shape (n_levels, h, w, D)
            
        Returns:
            Semantic predictions of shape (n_levels, h, w) with class indices
        """
        n_levels, h, w, c = sem_map.shape
        pos_num = self.semantic_embeds.shape[0]
        phrases_embeds = torch.cat([self.semantic_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(sem_map.dtype)
        sem_pred = torch.zeros(n_levels, h, w)
        for i in range(n_levels):
            output = torch.mm(sem_map[i].view(-1, c), p.T)
            softmax = torch.softmax(10 * output, dim=-1)
            sem_pred[i] = torch.argmax(softmax, dim=-1).view(h, w)
            sem_pred[i][sem_pred[i] >= pos_num] = -1
        return sem_pred.long()

    def get_max_across(self, sem_map):
        """
        Get maximum relevancy across all positive phrases at each location.
        (Slower version, kept for compatibility)
        
        Args:
            sem_map: Multi-level semantic embeddings of shape (n_levels, h, w, D)
            
        Returns:
            Relevancy map of shape (n_levels, n_phrases, h, w)
        """
        n_phrases = len(self.positives)
        n_phrases_sims = [None for _ in range(n_phrases)]
        
        n_levels, h, w, _ = sem_map.shape
        clip_output = sem_map.permute(1, 2, 0, 3).flatten(0, 1)

        n_levels_sims = [None for _ in range(n_levels)]
        for i in range(n_levels):
            for j in range(n_phrases):
                probs = self.get_relevancy(clip_output[..., i, :], j)
                pos_prob = probs[..., 0:1]
                n_phrases_sims[j] = pos_prob
            n_levels_sims[i] = torch.stack(n_phrases_sims)
        
        relev_map = torch.stack(n_levels_sims).view(n_levels, n_phrases, h, w)
        return relev_map
    
    def get_max_across_quick(self, sem_map):
        """
        Get maximum relevancy across all positive phrases at each location.
        (Optimized vectorized version)
        
        Args:
            sem_map: Multi-level semantic embeddings of shape (n_levels, H, W, D)
            
        Returns:
            Relevancy map of shape (n_levels, n_phrases, H, W)
        """
        device = sem_map.device
        n_levels, h, w, c = sem_map.shape
        n_phrases = len(self.positives)
        n_negatives = len(self.negatives)

        sem_map_flat = sem_map.permute(0, 3, 1, 2).reshape(n_levels, c, -1)  # [n_levels, D, H*W]
        sem_map_flat = sem_map_flat.permute(0, 2, 1).contiguous()  # [n_levels, H*W, D]

        phrase_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0).to(sem_map.dtype).to(device)  # [P+N, D]
        sim = torch.einsum('nqc,pc->nqp', sem_map_flat, phrase_embeds)  # [n_levels, H*W, P+N]
        pos_vals = sim[:, :, :n_phrases]  # [n_levels, H*W, P]
        neg_vals = sim[:, :, n_phrases:]  # [n_levels, H*W, N]

        repeated_pos = pos_vals.unsqueeze(-1).repeat(1, 1, 1, n_negatives)  # [n_levels, H*W, P, N]
        neg_vals_exp = neg_vals.unsqueeze(2).repeat(1, 1, n_phrases, 1)     # [n_levels, H*W, P, N]

        sims = torch.stack([repeated_pos, neg_vals_exp], dim=-1)  # [n_levels, H*W, P, N, 2]
        softmax = torch.softmax(10 * sims, dim=-1)  # [n_levels, H*W, P, N, 2]
        min_pos_prob, _ = softmax[..., 0].min(dim=-1)  # [n_levels, H*W, P]
        relev_map = min_pos_prob.permute(0, 2, 1).reshape(n_levels, n_phrases, h, w)  # [n_levels, P, H, W]
        return relev_map
