import torch
from torch import nn
import torch.nn.functional as F


class GRUCaptioner(nn.Module):
    """视觉条件 GRU，支持 Teacher Forcing 与 Greedy Search。"""

    def __init__(
        self,
        visual_channels,
        vocab_size,
        embed_dim=96,
        hidden_dim=192,
        mask_guided=False,
        guidance_strength=1.0,
    ):
        super().__init__()
        self.mask_guided = mask_guided
        self.guidance_strength = guidance_strength
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.visual_projection = nn.Linear(visual_channels, embed_dim)
        self.hidden_projection = nn.Linear(visual_channels, hidden_dim)
        self.gru = nn.GRU(embed_dim * 2, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def pool_visual(self, feature, mask_logits=None):
        if self.mask_guided and mask_logits is not None:
            probability = torch.sigmoid(mask_logits)
            probability = F.interpolate(
                probability, size=feature.shape[-2:], mode="bilinear", align_corners=False
            )
            feature = (1.0 + self.guidance_strength * probability) * feature
        return feature.mean(dim=(2, 3))

    def _initial_state(self, visual):
        return torch.tanh(self.hidden_projection(visual)).unsqueeze(0)

    def forward(self, visual, caption_ids):
        # 输入 <START>...，预测下一个词直至 <END>，PAD 不参与损失。
        inputs = caption_ids[:, :-1]
        embedded = self.embedding(inputs)
        projected = self.visual_projection(visual).unsqueeze(1).expand(-1, inputs.shape[1], -1)
        decoder_input = torch.cat([embedded, projected], dim=-1)
        output, _ = self.gru(decoder_input, self._initial_state(visual))
        return self.output(output)

    @torch.no_grad()
    def greedy_search(self, visual, start_id, end_id, max_length=30):
        batch_size = visual.shape[0]
        current = torch.full(
            (batch_size,), start_id, dtype=torch.long, device=visual.device
        )
        hidden = self._initial_state(visual)
        projected = self.visual_projection(visual).unsqueeze(1)
        generated = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=visual.device)
        for _ in range(max_length - 1):
            embedded = self.embedding(current).unsqueeze(1)
            output, hidden = self.gru(torch.cat([embedded, projected], dim=-1), hidden)
            current = self.output(output[:, -1]).argmax(dim=-1)
            current = current.masked_fill(finished, end_id)
            generated.append(current)
            finished |= current.eq(end_id)
            if bool(finished.all()):
                break
        return torch.stack(generated, dim=1) if generated else current.new_empty((batch_size, 0))
