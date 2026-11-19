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
            # detach：Caption 分支不反向改写检测分支梯度
            probability = torch.sigmoid(mask_logits).detach()
            probability = F.interpolate(
                probability, size=feature.shape[-2:], mode="bilinear", align_corners=False
            )
            # mask 加权空间池化：变化区域权重更高，且归一化保证特征量级稳定
            weights = probability / (probability.sum(dim=(2, 3), keepdim=True) + 1e-6)
            return (feature * weights).sum(dim=(2, 3))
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


class MultiScaleGRUCaptioner(nn.Module):
    """多尺度变化区域 token + 注意力解码的 Caption 分支。

    与 GRUCaptioner 的区别：
    1. 不再把整张特征图压成单一向量，而是对多个尺度的特征做 mask 加权 cell 池化，
       得到带位置编码与尺度覆盖率编码的 token 序列；
    2. 解码每一步用 GRU 隐状态对 token 做注意力，动态聚焦需要描述的变化区域。
    """

    def __init__(
        self,
        visual_channels,
        vocab_size,
        embed_dim=96,
        hidden_dim=192,
        mask_guided=True,
        scale_grids=(4, 2, 2),
    ):
        super().__init__()
        channels = list(visual_channels)[-len(scale_grids):]
        self.mask_guided = mask_guided
        self.scale_grids = list(scale_grids)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.projections = nn.ModuleList([nn.Conv2d(c, hidden_dim, 1) for c in channels])
        self.coverage_projection = nn.ModuleList(
            [nn.Linear(1, hidden_dim) for _ in channels]
        )
        total_tokens = sum(grid * grid for grid in self.scale_grids)
        self.position_embedding = nn.Parameter(torch.zeros(1, total_tokens, hidden_dim))
        self.pool_query = nn.Parameter(torch.zeros(hidden_dim))
        self.hidden_projection = nn.Linear(hidden_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.gru = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.pool_query, std=0.02)

    def build_tokens(self, features, mask_logits=None):
        """多尺度 mask 加权池化：每个 cell 一个 token，并编码该 cell 的变化覆盖率。"""
        probability = None
        if self.mask_guided and mask_logits is not None:
            # detach：Caption 分支不反向改写检测分支梯度
            probability = torch.sigmoid(mask_logits).detach()
        tokens = []
        for projection, coverage_projection, grid, feature in zip(
            self.projections,
            self.coverage_projection,
            self.scale_grids,
            features[-len(self.scale_grids):],
        ):
            height, width = feature.shape[-2:]
            projected = projection(feature)
            if probability is None:
                weight = projected.new_ones(1, 1, height, width)
            else:
                weight = F.interpolate(
                    probability, size=(height, width), mode="bilinear", align_corners=False
                )
            # 局部 mask 覆盖率归一化，避免大变化区域仅凭面积占优
            pooled = F.adaptive_avg_pool2d(projected * weight, grid)
            covered = F.adaptive_avg_pool2d(weight, grid)
            cells = pooled / covered.clamp_min(1e-3)
            # 覆盖率作为额外通道，告诉解码器该 token 是否真的有变化
            coverage = coverage_projection(covered.flatten(2).transpose(1, 2))
            tokens.append((cells.flatten(2).transpose(1, 2) + coverage))
        return torch.cat(tokens, dim=1) + self.position_embedding

    def _attention(self, query, tokens):
        scores = torch.matmul(query, self.key(tokens).transpose(1, 2))
        scores = scores / (tokens.shape[-1] ** 0.5)
        weights = scores.softmax(dim=-1)
        return torch.matmul(weights, self.value(tokens)), weights

    def _initial_state(self, tokens):
        pooled, _ = self._attention(self.pool_query.view(1, 1, -1), tokens)
        return torch.tanh(self.hidden_projection(pooled)).transpose(0, 1)

    def forward(self, tokens, caption_ids):
        inputs = caption_ids[:, :-1]
        hidden = self._initial_state(tokens)
        outputs = []
        for step in range(inputs.shape[1]):
            embedded = self.embedding(inputs[:, step])
            context, _ = self._attention(self.query(hidden[-1]).unsqueeze(1), tokens)
            step_input = torch.cat([embedded, context.squeeze(1)], dim=-1).unsqueeze(1)
            output, hidden = self.gru(step_input, hidden)
            outputs.append(self.output(output[:, 0]))
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def greedy_search(self, tokens, start_id, end_id, max_length=30):
        batch_size = tokens.shape[0]
        current = torch.full((batch_size,), start_id, dtype=torch.long, device=tokens.device)
        hidden = self._initial_state(tokens)
        generated = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=tokens.device)
        for _ in range(max_length - 1):
            embedded = self.embedding(current)
            context, _ = self._attention(self.query(hidden[-1]).unsqueeze(1), tokens)
            step_input = torch.cat([embedded, context.squeeze(1)], dim=-1).unsqueeze(1)
            output, hidden = self.gru(step_input, hidden)
            current = self.output(output[:, 0]).argmax(dim=-1)
            current = current.masked_fill(finished, end_id)
            generated.append(current)
            finished |= current.eq(end_id)
            if bool(finished.all()):
                break
        return torch.stack(generated, dim=1) if generated else current.new_empty((batch_size, 0))
