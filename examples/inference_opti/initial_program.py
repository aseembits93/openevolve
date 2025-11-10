
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet50
import math
import warnings
warnings.filterwarnings("ignore")


class DETR(nn.Module):
    """Detection Transformer (DETR) - End-to-End Object Detection with Transformers

    Complete single-class implementation including all transformer components.

    Args:
        num_classes: Number of object classes (excluding background)
        num_queries: Number of object queries (max detections per image)
        hidden_dim: Dimension of transformer
        nheads: Number of attention heads
        num_encoder_layers: Number of transformer encoder layers
        num_decoder_layers: Number of transformer decoder layers
        dim_feedforward: Dimension of feedforward network
        dropout: Dropout rate

    """

    def __init__(
        self,
        num_classes=91,
        num_queries=100,
        hidden_dim=256,
        nheads=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
    ):
        super().__init__()

        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.nheads = nheads
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout

        # Backbone: ResNet-50
        backbone = resnet50(weights=None)  # Use weights=None instead of deprecated pretrained=False
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])

        # Reduce backbone channels to hidden_dim
        self.conv = nn.Conv2d(2048, hidden_dim, 1)

        # === TRANSFORMER ENCODER LAYERS ===
        self.encoder_self_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden_dim, nheads, dropout=dropout, batch_first=True)
                for _ in range(num_encoder_layers)
            ]
        )
        self.encoder_linear1 = nn.ModuleList(
            [nn.Linear(hidden_dim, dim_feedforward) for _ in range(num_encoder_layers)]
        )
        self.encoder_linear2 = nn.ModuleList(
            [nn.Linear(dim_feedforward, hidden_dim) for _ in range(num_encoder_layers)]
        )
        self.encoder_norm1 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_encoder_layers)])
        self.encoder_norm2 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_encoder_layers)])
        self.encoder_dropout = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_encoder_layers)])

        # === TRANSFORMER DECODER LAYERS ===
        self.decoder_self_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden_dim, nheads, dropout=dropout, batch_first=True)
                for _ in range(num_decoder_layers)
            ]
        )
        self.decoder_cross_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden_dim, nheads, dropout=dropout, batch_first=True)
                for _ in range(num_decoder_layers)
            ]
        )
        self.decoder_linear1 = nn.ModuleList(
            [nn.Linear(hidden_dim, dim_feedforward) for _ in range(num_decoder_layers)]
        )
        self.decoder_linear2 = nn.ModuleList(
            [nn.Linear(dim_feedforward, hidden_dim) for _ in range(num_decoder_layers)]
        )
        self.decoder_norm1 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_decoder_layers)])
        self.decoder_norm2 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_decoder_layers)])
        self.decoder_norm3 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_decoder_layers)])
        self.decoder_dropout = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_decoder_layers)])

        # === PREDICTION HEADS (MLP for bbox) ===
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)

        # Bounding box MLP (3 layers)
        self.bbox_linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.bbox_linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.bbox_linear3 = nn.Linear(hidden_dim, 4)

        # Learnable query embeddings (object queries)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Fixed sinusoidal positional encoding parameters
        self.num_pos_feats = hidden_dim // 2
        self.temperature = 10000
        self.pos_scale = 2 * math.pi

        self._reset_parameters()

        # Dynamically load the forward method from the string definition
        self._load_forward_method()

    def _reset_parameters(self):
        """Initialize parameters"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _load_forward_method(self):
        """Dynamically load the forward method from the string definition"""
        # Create a local namespace with required imports
        local_namespace = {
            'torch': torch,
            'F': F,
            'nn': nn,
            'math': math
        }

        # Execute the forward method string to create the function
        exec(self.FORWARD_METHOD_CODE, local_namespace)

        # Bind the created function as a method to this instance
        import types
        self.forward = types.MethodType(local_namespace['forward'], self)

    @classmethod
    def from_pretrained(cls, model_name="detr-resnet50", num_classes=91):
        """Load a pretrained DETR model from PyTorch Hub

        Args:
            model_name: Name of the pretrained model
                - 'detr-resnet50': DETR with ResNet-50 backbone
                - 'detr-resnet50-dc5': DETR with ResNet-50 backbone (dilated C5)
                - 'detr-resnet101': DETR with ResNet-101 backbone
                - 'detr-resnet101-dc5': DETR with ResNet-101 backbone (dilated C5)
            num_classes: Number of classes (should be 91 for COCO pretrained models)

        Returns:
            model: DETR model with pretrained weights loaded

        """
        # print(f"Loading pretrained DETR model: {model_name}")

        # Map user-friendly names to torch hub model names
        model_name_map = {
            "detr-resnet50": "detr_resnet50",
            "detr-resnet50-dc5": "detr_resnet50_dc5",
            "detr-resnet101": "detr_resnet101",
            "detr-resnet101-dc5": "detr_resnet101_dc5",
        }

        hub_model_name = model_name_map.get(model_name, model_name)

        try:
            # Load pretrained model from torch hub
            pretrained_model = torch.hub.load("facebookresearch/detr:main", hub_model_name, pretrained=True)

            # Create our model instance
            model = cls(
                num_classes=num_classes,
                num_queries=100,
                hidden_dim=256,
                nheads=8,
                num_encoder_layers=6,
                num_decoder_layers=6,
                dim_feedforward=2048,
                dropout=0.1,
            )

            # Get pretrained state dict
            pretrained_dict = pretrained_model.state_dict()
            model_dict = model.state_dict()

            # Create comprehensive mapping
            mapped_dict = {}
            unmapped_keys = []  # Track keys we couldn't map

            for pretrained_key, pretrained_value in pretrained_dict.items():
                mapped_key = None

                # 1. Backbone mapping
                if pretrained_key.startswith("backbone.0.body"):
                    # Map backbone keys by removing the .0.body part
                    # backbone.0.body.conv1.weight -> backbone.0.weight (first conv)
                    # backbone.0.body.bn1.* -> backbone.1.* (first bn)
                    # backbone.0.body.layer1 -> backbone.4 (layer1)
                    # backbone.0.body.layer2 -> backbone.5 (layer2)
                    # backbone.0.body.layer3 -> backbone.6 (layer3)
                    # backbone.0.body.layer4 -> backbone.7 (layer4)

                    if pretrained_key == "backbone.0.body.conv1.weight":
                        mapped_key = "backbone.0.weight"
                    elif "bn1" in pretrained_key and "layer" not in pretrained_key:
                        mapped_key = pretrained_key.replace("backbone.0.body.bn1", "backbone.1")
                    elif "layer1" in pretrained_key:
                        mapped_key = pretrained_key.replace("backbone.0.body.layer1", "backbone.4")
                    elif "layer2" in pretrained_key:
                        mapped_key = pretrained_key.replace("backbone.0.body.layer2", "backbone.5")
                    elif "layer3" in pretrained_key:
                        mapped_key = pretrained_key.replace("backbone.0.body.layer3", "backbone.6")
                    elif "layer4" in pretrained_key:
                        mapped_key = pretrained_key.replace("backbone.0.body.layer4", "backbone.7")

                # 2. Input projection mapping
                elif pretrained_key.startswith("input_proj"):
                    mapped_key = pretrained_key.replace("input_proj", "conv")

                # 3. Transformer encoder mapping
                elif pretrained_key.startswith("transformer.encoder.layers"):
                    # Extract layer index and component
                    parts = pretrained_key.split(".")
                    layer_idx = parts[3]  # The layer index
                    remainder = ".".join(parts[4:])  # Rest of the key

                    # Map components
                    if "self_attn" in remainder:
                        mapped_key = f"encoder_self_attn.{layer_idx}.{remainder.replace('self_attn.', '')}"
                    elif "linear1" in remainder:
                        mapped_key = f"encoder_linear1.{layer_idx}.{remainder.replace('linear1.', '')}"
                    elif "linear2" in remainder:
                        mapped_key = f"encoder_linear2.{layer_idx}.{remainder.replace('linear2.', '')}"
                    elif "norm1" in remainder:
                        mapped_key = f"encoder_norm1.{layer_idx}.{remainder.replace('norm1.', '')}"
                    elif "norm2" in remainder:
                        mapped_key = f"encoder_norm2.{layer_idx}.{remainder.replace('norm2.', '')}"

                    # Handle dropout layers (we have encoder_dropout modules)
                    elif "dropout" in remainder:
                        # Skip dropout layers as they don't have learnable parameters
                        continue

                # 4. Transformer decoder mapping
                elif pretrained_key.startswith("transformer.decoder.layers"):
                    # Extract layer index and component
                    parts = pretrained_key.split(".")
                    layer_idx = parts[3]  # The layer index
                    remainder = ".".join(parts[4:])  # Rest of the key

                    # Map components
                    if "self_attn" in remainder:
                        mapped_key = f"decoder_self_attn.{layer_idx}.{remainder.replace('self_attn.', '')}"
                    elif "multihead_attn" in remainder:
                        # Cross attention in decoder
                        mapped_key = f"decoder_cross_attn.{layer_idx}.{remainder.replace('multihead_attn.', '')}"
                    elif "linear1" in remainder:
                        mapped_key = f"decoder_linear1.{layer_idx}.{remainder.replace('linear1.', '')}"
                    elif "linear2" in remainder:
                        mapped_key = f"decoder_linear2.{layer_idx}.{remainder.replace('linear2.', '')}"
                    elif "norm1" in remainder:
                        mapped_key = f"decoder_norm1.{layer_idx}.{remainder.replace('norm1.', '')}"
                    elif "norm2" in remainder:
                        mapped_key = f"decoder_norm2.{layer_idx}.{remainder.replace('norm2.', '')}"
                    elif "norm3" in remainder:
                        mapped_key = f"decoder_norm3.{layer_idx}.{remainder.replace('norm3.', '')}"

                    # Handle dropout layers
                    elif "dropout" in remainder:
                        continue

                # 5. Decoder norm mapping
                elif pretrained_key == "transformer.decoder.norm.weight":
                    # The final decoder norm isn't in our architecture, skip
                    continue
                elif pretrained_key == "transformer.decoder.norm.bias":
                    continue

                # 6. Classification head mapping
                elif pretrained_key.startswith("class_embed"):
                    mapped_key = pretrained_key

                # 7. Bounding box head mapping
                elif pretrained_key.startswith("bbox_embed.layers"):
                    # Map bbox MLP layers
                    # bbox_embed.layers.0 -> bbox_linear1
                    # bbox_embed.layers.1 -> bbox_linear2
                    # bbox_embed.layers.2 -> bbox_linear3
                    layer_map = {"0": "bbox_linear1", "1": "bbox_linear2", "2": "bbox_linear3"}
                    for orig_idx, new_name in layer_map.items():
                        if f"layers.{orig_idx}." in pretrained_key:
                            param_type = pretrained_key.split(".")[-1]  # weight or bias
                            mapped_key = f"{new_name}.{param_type}"
                            break

                # 8. Query embeddings (object queries)
                elif pretrained_key.startswith("query_embed"):
                    mapped_key = pretrained_key

                # 9. Position encoding-related keys (from pretrained model)
                # The pretrained model might have position_embedding or row/col embed
                elif "position_embedding" in pretrained_key or "row_embed" in pretrained_key or "col_embed" in pretrained_key:
                    # Skip these as we use inlined sinusoidal encoding
                    continue

                # 10. Transformer norm layers that might not be in our model
                elif "transformer.encoder.norm" in pretrained_key or "transformer.decoder.norm" in pretrained_key:
                    # Skip final norm layers if they don't exist in our architecture
                    continue

                # Add to mapped dict if we found a mapping
                if mapped_key:
                    if mapped_key in model_dict:
                        if pretrained_value.shape == model_dict[mapped_key].shape:
                            mapped_dict[mapped_key] = pretrained_value
                        else:
                            pass
                            # print(f"  Shape mismatch for {mapped_key}: "
                            #      f"pretrained {pretrained_value.shape} vs model {model_dict[mapped_key].shape}")
                    else:
                        # Key was mapped but doesn't exist in our model
                        unmapped_keys.append((pretrained_key, mapped_key, "mapped but not in model"))
                else:
                    # No mapping found for this key
                    unmapped_keys.append((pretrained_key, None, "no mapping found"))

            # Load the mapped weights
            missing_keys, unexpected_keys = model.load_state_dict(mapped_dict, strict=False)

            # Copy any remaining embeddings directly if shapes match
            if hasattr(pretrained_model, 'query_embed') and hasattr(model, 'query_embed'):
                if pretrained_model.query_embed.weight.shape == model.query_embed.weight.shape:
                    model.query_embed.weight.data = pretrained_model.query_embed.weight.data

            #print(f"✓ Successfully loaded pretrained weights for {model_name}")
            #print(f"  Loaded {len(mapped_dict)}/{len(pretrained_dict)} parameters from pretrained model")

            # Report on unmapped pretrained keys
            if unmapped_keys:
                pass #print(f"  Skipped {len(unmapped_keys)} pretrained keys (expected behavior):")
                # Group by reason
                no_mapping = [k for k in unmapped_keys if k[2] == "no mapping found"]
                not_in_model = [k for k in unmapped_keys if k[2] == "mapped but not in model"]

                if no_mapping and len(no_mapping) <= 5:
                    pass #print("    Keys with no mapping (likely architectural differences):")
                    for key, _, _ in no_mapping[:3]:
                        pass #print(f"      - {key}")

                if not_in_model:
                    pass #print("    Keys mapped but not in our model:")
                    for key, mapped, _ in not_in_model[:3]:
                        pass #print(f"      - {key} -> {mapped}")

            # Report on missing keys in our model
            if missing_keys:
                # Filter out expected missing keys
                important_missing = []
                for key in missing_keys:
                    # These are expected to be missing since we don't load them from pretrained
                    if "encoder_dropout" in key or "decoder_dropout" in key:
                        continue
                    # Position encoding params are expected to be missing (we use inlined computation)
                    if any(x in key for x in ["num_pos_feats", "temperature", "pos_scale"]):
                        continue
                    important_missing.append(key)

                if important_missing:
                    pass #print(f"  WARNING: {len(important_missing)} important keys missing in our model:")
                    for key in important_missing[:5]:
                        pass #print(f"    - {key}")
                else:
                    pass #print("  All essential weights loaded successfully!")
            else:
                pass #print("  All model parameters initialized!")

            # Final validation
            if unexpected_keys:
                pass #print(f"  ERROR: Unexpected keys in state dict: {unexpected_keys}")

            # Verify critical components are loaded
            critical_components = ["backbone", "conv", "encoder_self_attn", "decoder_self_attn",
                                 "class_embed", "bbox_linear", "query_embed"]
            loaded_components = set()
            for key in mapped_dict.keys():
                for component in critical_components:
                    if component in key:
                        loaded_components.add(component)
                        break

            if len(loaded_components) == len(critical_components):
                pass #print("  ✓ All critical components loaded successfully")
            else:
                missing_components = set(critical_components) - loaded_components
                if missing_components:
                    pass #print(f"  WARNING: Missing critical components: {missing_components}")

            return model

        except Exception as e:
            pass #print(f"Error loading pretrained model: {e}")
            import traceback
            traceback.print_exc()
            pass #print("Falling back to random initialization...")
            return cls(num_classes=num_classes)

    def load_checkpoint(self, checkpoint_path):
        """Load model weights from a checkpoint file"""
        pass #print(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        self.load_state_dict(state_dict, strict=False)
        pass #print("✓ Checkpoint loaded successfully")

# EVOLVE-BLOCK-START
    # Define forward method as a string to be loaded dynamically
    FORWARD_METHOD_CODE = '''def forward(self, x):
        """Args:
            x: Input images [batch_size, 3, H, W]

        Returns:
            pred_logits: Class predictions [batch_size, num_queries, num_classes+1]
            pred_boxes: Bounding box predictions [batch_size, num_queries, 4]

        """
        # ===== BACKBONE FEATURE EXTRACTION =====
        features = self.backbone(x)
        features = self.conv(features)  # [B, hidden_dim, H', W']

        B, C, H, W = features.shape

        # ===== POSITIONAL ENCODING GENERATION (INLINED) =====
        # Generate sinusoidal positional encoding directly
        device = features.device

        # Create position grid
        y_embed = torch.arange(H, dtype=torch.float32, device=device)
        x_embed = torch.arange(W, dtype=torch.float32, device=device)

        # Normalize to [0, scale]
        y_embed = y_embed / (H - 1) * self.pos_scale if H > 1 else y_embed * 0
        x_embed = x_embed / (W - 1) * self.pos_scale if W > 1 else x_embed * 0

        # Create 2D grid
        y_embed = y_embed.unsqueeze(1).repeat(1, W)
        x_embed = x_embed.unsqueeze(0).repeat(H, 1)

        # Generate dimension values for sin/cos encoding
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        # Apply sinusoidal encoding
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = x_embed[:, :, None] / dim_t

        # Alternate between sin and cos
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)

        # Combine and reshape
        pos_embed = torch.cat((pos_y, pos_x), dim=2).permute(2, 0, 1)  # [hidden_dim, H, W]

        # Add batch dimension
        pos_embed = pos_embed.unsqueeze(0).repeat(B, 1, 1, 1)  # [B, hidden_dim, H, W]

        # Flatten spatial dimensions and permute to match transformer input
        pos = pos_embed.flatten(2).permute(0, 2, 1)  # [B, H*W, hidden_dim]

        # Flatten spatial dimensions
        src = features.flatten(2).permute(0, 2, 1)  # [B, H*W, hidden_dim]

        # ===== TRANSFORMER ENCODER =====
        encoder_output = src

        for i in range(self.num_encoder_layers):
            # Self-attention with positional encoding
            q = k = encoder_output + pos
            attn_output = self.encoder_self_attn[i](q, k, value=encoder_output)[0]
            encoder_output = encoder_output + self.encoder_dropout[i](attn_output)
            encoder_output = self.encoder_norm1[i](encoder_output)

            # Feedforward network
            ffn_output = self.encoder_linear1[i](encoder_output)
            ffn_output = F.relu(ffn_output)
            ffn_output = self.encoder_dropout[i](ffn_output)
            ffn_output = self.encoder_linear2[i](ffn_output)
            encoder_output = encoder_output + self.encoder_dropout[i](ffn_output)
            encoder_output = self.encoder_norm2[i](encoder_output)

        memory = encoder_output  # [B, H*W, hidden_dim]

        # ===== OBJECT QUERIES =====
        query_embed = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)  # [B, num_queries, hidden_dim]

        # ===== TRANSFORMER DECODER =====
        decoder_output = torch.zeros_like(query_embed)  # [B, num_queries, hidden_dim]

        for i in range(self.num_decoder_layers):
            # Self-attention on object queries
            q = k = decoder_output + query_embed
            self_attn_output = self.decoder_self_attn[i](q, k, value=decoder_output)[0]
            decoder_output = decoder_output + self.decoder_dropout[i](self_attn_output)
            decoder_output = self.decoder_norm1[i](decoder_output)

            # Cross-attention: queries attend to encoder output
            cross_attn_output = self.decoder_cross_attn[i](
                query=decoder_output + query_embed, key=memory + pos, value=memory
            )[0]
            decoder_output = decoder_output + self.decoder_dropout[i](cross_attn_output)
            decoder_output = self.decoder_norm2[i](decoder_output)

            # Feedforward network
            ffn_output = self.decoder_linear1[i](decoder_output)
            ffn_output = F.relu(ffn_output)
            ffn_output = self.decoder_dropout[i](ffn_output)
            ffn_output = self.decoder_linear2[i](ffn_output)
            decoder_output = decoder_output + self.decoder_dropout[i](ffn_output)
            decoder_output = self.decoder_norm3[i](decoder_output)

        hs = decoder_output  # [B, num_queries, hidden_dim]

        # ===== PREDICTION HEADS =====
        # Classification head
        outputs_class = self.class_embed(hs)  # [B, num_queries, num_classes+1]

        # Bounding box regression head (MLP with 3 layers)
        bbox_output = hs
        bbox_output = F.relu(self.bbox_linear1(bbox_output))
        bbox_output = F.relu(self.bbox_linear2(bbox_output))
        bbox_output = self.bbox_linear3(bbox_output)
        outputs_coord = bbox_output.sigmoid()  # [B, num_queries, 4]

        return {"pred_logits": outputs_class, "pred_boxes": outputs_coord}
'''
# EVOLVE-BLOCK-END

# Example usage and testing
if __name__ == "__main__":
    pass


