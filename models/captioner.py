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
        change_pool=False,
        semantic_dim=None,
    ):
        super().__init__()
        self.mask_guided = mask_guided
        self.guidance_strength = guidance_strength
        # change_pool：新增可学习参数，控制「全局平均」与「变化区域加权」两路池化的混合比例。
        # 默认关闭，保证 v2~v10 的旧 checkpoint 仍能严格加载。
        self.change_pool = change_pool
        if change_pool:
            self.pool_mix = nn.Parameter(torch.tensor(0.0))
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.visual_projection = nn.Linear(visual_channels, embed_dim)
        self.hidden_projection = nn.Linear(visual_channels, hidden_dim)
        # FiLM 语义向量的维度可能和 GRU 隐维度不同（例如隐层 512、语义 256），单独投影
        self.semantic_projection = (
            nn.Linear(visual_channels, semantic_dim)
            if semantic_dim is not None and semantic_dim != hidden_dim
            else None
        )
        self.gru = nn.GRU(embed_dim * 2, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def pool_visual(self, feature, mask_logits=None, change_prob=None):
        """单尺度空间池化：整张特征图压成一个向量（v9 做法）。

        change_prob 给出检测分支预测的变化概率图（0~1）时，用可学习权重把
        「全局平均」与「变化区域加权平均」混合，既有上下文又不被大面积背景稀释。
        """
        averaged = feature.mean(dim=(2, 3))
        if not self.mask_guided:
            return averaged
        if change_prob is not None:
            probability = change_prob.detach()
        elif mask_logits is not None:
            probability = torch.sigmoid(mask_logits).detach()
        else:
            return averaged
        probability = F.interpolate(
            probability, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        weights = probability / (probability.sum(dim=(2, 3), keepdim=True) + 1e-6)
        guided = (feature * weights).sum(dim=(2, 3))
        if not self.change_pool:
            return guided
        mix = torch.sigmoid(self.pool_mix)
        return (1.0 - mix) * averaged + mix * guided

    def semantic_vector(self, visual):
        """供 FiLM 使用的语义向量；detach 保证检测梯度不回写 Caption 分支。"""
        projection = (
            self.semantic_projection if self.semantic_projection is not None else self.hidden_projection
        )
        return torch.tanh(projection(visual)).detach()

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


    @torch.no_grad()
    def beam_search(self, visual, start_id, end_id, max_length=30, beam=3, length_alpha=1.0):
        """单尺度分支的 beam search，可选长度归一化。

        length_alpha>0 时用 score/len^alpha 排序：短句的累计对数概率天然更高，
        不做归一化时 beam 会系统性偏向「no change has occurred」这类短句，
        直接拉低 BLEU-4 的 brevity penalty。
        """
        if beam <= 1:
            return self.greedy_search(visual, start_id, end_id, max_length)
        batch_size = visual.shape[0]
        vocab_size = self.output.out_features
        device = visual.device
        visual = visual.repeat_interleave(beam, dim=0)
        projected = self.visual_projection(visual).unsqueeze(1)
        hidden = self._initial_state(visual)
        sequences = torch.full((batch_size * beam, 1), start_id, dtype=torch.long, device=device)
        scores = torch.full((batch_size * beam,), -1e9, dtype=torch.float32, device=device)
        lengths = torch.ones(batch_size * beam, dtype=torch.float32, device=device)
        # 每组只让第 0 条候选先活着，其余由后续 top-k 产生
        scores[::beam] = 0.0
        finished = torch.zeros(batch_size * beam, dtype=torch.bool, device=device)
        group_base = (torch.arange(batch_size, device=device) * beam).unsqueeze(1)

        for _ in range(max_length - 1):
            embedded = self.embedding(sequences[:, -1]).unsqueeze(1)
            output, hidden = self.gru(torch.cat([embedded, projected], dim=-1), hidden)
            log_prob = F.log_softmax(self.output(output[:, -1]).float(), dim=-1)
            candidates = scores.unsqueeze(1) + log_prob
            cand_lengths = (lengths + 1.0).unsqueeze(1).expand_as(candidates).contiguous()
            candidates = candidates.masked_fill(finished.unsqueeze(1), -1e9)
            # 已结束的候选保持原分数与长度，避免被强制续写
            candidates[finished, end_id] = scores[finished]
            cand_lengths[finished, end_id] = lengths[finished]
            adjusted = candidates / cand_lengths.clamp_min(1.0).pow(length_alpha)

            adjusted = adjusted.view(batch_size, beam * vocab_size)
            _, top_indices = adjusted.topk(beam, dim=1)
            beam_index = torch.div(top_indices, vocab_size, rounding_mode="floor")
            next_tokens = top_indices % vocab_size
            flat_index = (group_base + beam_index).reshape(-1)

            hidden = hidden.index_select(1, flat_index)
            projected = projected.index_select(0, flat_index)
            sequences = torch.cat(
                [sequences.index_select(0, flat_index), next_tokens.reshape(-1, 1)], dim=1
            )
            lengths = cand_lengths.view(batch_size, -1).gather(1, top_indices).reshape(-1)
            scores = candidates.view(batch_size, -1).gather(1, top_indices).reshape(-1)
            finished = finished.index_select(0, flat_index) | next_tokens.reshape(-1).eq(end_id)
            if bool(finished.all()):
                break

        final = scores.view(batch_size, beam) / lengths.view(batch_size, beam).clamp_min(
            1.0
        ).pow(length_alpha)
        best = final.argmax(dim=1)
        rows = torch.arange(batch_size, device=device) * beam + best
        return sequences.index_select(0, rows)[:, 1:]


class MultiScaleGRUCaptioner(nn.Module):
    """多尺度变化区域 token + 注意力解码的 Caption 分支。

    与 GRUCaptioner 的区别：
    1. 不再把整张特征图压成单一向量，而是对多个尺度的特征做 mask 加权 cell 池化，
       得到带位置编码与尺度覆盖率编码的 token 序列；
    2. 解码每一步用 GRU 隐状态对 token 做注意力，动态聚焦需要描述的变化区域；
    3. 对外提供 semantic_vector() 供 FiLM 等双向交互模块使用，向量本身是 token 的
       平均池化结果并 **detach**，保证检测分支的梯度不会反向修改 Caption 分支。
       吸取方向4 软引导早期版本反向污染检测器的教训。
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
        self.hidden_dim = hidden_dim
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

    def build_tokens(self, features, mask_logits=None, change_prob=None):
        """多尺度 mask 加权池化：每个 cell 一个 token，并编码该 cell 的变化覆盖率。"""
        probability = None
        if self.mask_guided:
            if change_prob is not None:
                # 直接用检测分支输出的变化概率（0~1），避免再套一次 sigmoid
                probability = change_prob.detach()
            elif mask_logits is not None:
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

    def semantic_vector(self, tokens):
        """从 token 序列池化出全局语义向量，作为 FiLM 条件。

        强制 detach：检测分支读取语义、但不反向修改 Caption 分支，避免两任务梯度耦合。
        这点吸取了方向4 软引导早期版本反向污染检测的教训。detector 侧 FiLMLayer 自带
        Linear 投影以适配不同通道维度，不需要 captioner 做额外变换。
        """
        return tokens.mean(dim=1).detach()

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

    @torch.no_grad()
    def beam_search(self, tokens, start_id, end_id, max_length=30, beam=3, length_alpha=0.0):
        """逐组维护 beam 条候选，用累计对数概率打分；返回每组得分最高的一条序列。

        length_alpha>0 时按 score/len^alpha 排名，抵消 beam 对短句的偏好。
        """
        if beam <= 1:
            return self.greedy_search(tokens, start_id, end_id, max_length)
        batch_size = tokens.shape[0]
        vocab_size = self.output.out_features
        tokens = tokens.repeat_interleave(beam, dim=0)
        hidden = self._initial_state(tokens)
        sequences = torch.full(
            (batch_size * beam, 1), start_id, dtype=torch.long, device=tokens.device
        )
        scores = torch.full(
            (batch_size * beam,), -1e9, dtype=torch.float32, device=tokens.device
        )
        lengths = torch.ones(batch_size * beam, dtype=torch.float32, device=tokens.device)
        # 每组只让第 0 条候选先活着，其余由后续 top-k 产生
        scores[::beam] = 0.0
        finished = torch.zeros(batch_size * beam, dtype=torch.bool, device=tokens.device)
        group_base = (torch.arange(batch_size, device=tokens.device) * beam).unsqueeze(1)

        for _ in range(max_length - 1):
            embedded = self.embedding(sequences[:, -1])
            context, _ = self._attention(self.query(hidden[-1]).unsqueeze(1), tokens)
            step_input = torch.cat([embedded, context.squeeze(1)], dim=-1).unsqueeze(1)
            output, hidden = self.gru(step_input, hidden)
            log_prob = F.log_softmax(self.output(output[:, 0]).float(), dim=-1)
            candidates = scores.unsqueeze(1) + log_prob
            cand_lengths = (lengths + 1.0).unsqueeze(1).expand_as(candidates).contiguous()
            candidates = candidates.masked_fill(finished.unsqueeze(1), -1e9)
            # 已结束的候选保持分数不变，避免被强制续写
            candidates[finished, end_id] = scores[finished]
            cand_lengths[finished, end_id] = lengths[finished]
            adjusted = candidates / cand_lengths.clamp_min(1.0).pow(length_alpha)

            adjusted = adjusted.view(batch_size, beam * vocab_size)
            _, top_indices = adjusted.topk(beam, dim=1)
            beam_index = torch.div(top_indices, vocab_size, rounding_mode="floor")
            next_tokens = top_indices % vocab_size
            flat_index = (group_base + beam_index).reshape(-1)

            hidden = hidden.index_select(1, flat_index)
            tokens = tokens.index_select(0, flat_index)
            sequences = torch.cat(
                [sequences.index_select(0, flat_index), next_tokens.reshape(-1, 1)], dim=1
            )
            lengths = cand_lengths.view(batch_size, -1).gather(1, top_indices).reshape(-1)
            scores = candidates.view(batch_size, -1).gather(1, top_indices).reshape(-1)
            finished = finished.index_select(0, flat_index) | next_tokens.reshape(-1).eq(end_id)
            if bool(finished.all()):
                break

        final = scores.view(batch_size, beam) / lengths.view(batch_size, beam).clamp_min(
            1.0
        ).pow(length_alpha)
        best = final.argmax(dim=1)
        rows = (torch.arange(batch_size, device=tokens.device) * beam + best)
        return sequences.index_select(0, rows)[:, 1:]
