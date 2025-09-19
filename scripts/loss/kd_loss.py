import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from .aam_softmax import AAMSoftmax

class ProjectionHead(nn.Module):
    """Simple MLP head: Linear -> GELU -> Linear."""
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ClassificationLossHead(nn.Module):
    """Stat-pool (mean, std) -> BN -> FC -> AAM-Softmax."""
    def __init__(
        self,
        hidden_size: int,
        embedding_size: int,
        num_class: int,
        margin: float,
        scale: float,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.bn = nn.BatchNorm1d(hidden_size * 2)
        self.fc = nn.Linear(hidden_size * 2, embedding_size)
        self.aam = AAMSoftmax(embedding_size, num_class, margin, scale)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        x = x.transpose(1, 2)                           # [B, H, T]
        m = x.mean(dim=2)                               # [B, H]
        s = x.var(dim=2).clamp(min=self.eps).sqrt()     # [B, H]
        x = torch.cat((m, s), dim=1)                    # [B, 2H]
        x = self.bn(x)
        x = self.fc(x)
        x = self.aam(x, labels)
        return x

class CustomKDLoss(nn.Module):
    def __init__(
        self,
        num_segments: int,
        student_dim: int,
        teacher_dim: int,
        num_t_layers: int,
        num_s_layers: int,
        num_class: int,
        embedding_size: int,
        margin: float,
        scale: float,
        logit_dropout: float,
        hint_dropout: float
    ) -> None:
        super().__init__()
        
        # split intermediate teacher layers into segments (exclude first and last)
        layers = torch.arange(1, num_t_layers - 1)
        parts = torch.tensor_split(layers, num_segments)
        self.segments: List[Tuple[int, int]] = [(int(p[0]), int(p[-1]) + 1) for p in parts]
        
        # distance function
        self.l1 = nn.L1Loss()
        self.log_sigmoid = nn.LogSigmoid()
        self.cos_sim = nn.CosineSimilarity(dim=2)  # will be used on [N, H] pairs

        # One prediction head per distilled teacher layer
        self.s_proj_head_for_t_seg = nn.ModuleList(
            [ProjectionHead(student_dim, teacher_dim)
             for _ in range(num_segments)]
        )
        self.s_proj_head_for_t_last = ProjectionHead(student_dim, teacher_dim)
        self.s_proj_head_for_hint = nn.ModuleList(
            [ProjectionHead(student_dim, teacher_dim)
             for _ in range(num_s_layers - 1)]
        )

        # per-segment classification heads (teacher-supervised)
        self.teacher_classifier = nn.ModuleList(
            ClassificationLossHead(teacher_dim, embedding_size, num_class, margin, scale)
            for _ in range(num_segments + 1)
        )
        
        # weight
        self.t_weight = nn.ParameterList(
            nn.Parameter(torch.ones(end - start)) for (start, end) in self.segments
        )
        self.t_hint_weight = nn.Parameter(torch.ones(num_t_layers))
        self.hint_weight = nn.Parameter(torch.ones(num_s_layers - 1))

        self.logit_dropout = nn.Dropout(logit_dropout)
        self.hint_dropout = nn.Dropout(hint_dropout)

    def _correlation_loss(self, K: torch.Tensor, x: torch.Tensor, temp=4) -> torch.Tensor:
        K = F.normalize(K, p=2, dim=-1)
        x = F.normalize(x, p=2, dim=-1)
        K_sim = torch.matmul(K, K.transpose(-1, -2))
        x_sim = torch.matmul(x, x.transpose(-1, -2))
        t_prob = F.softmax(K_sim / temp, dim=-1)
        s_logprob = F.log_softmax(x_sim / temp, dim=-1)
        return F.kl_div(s_logprob, t_prob, reduction="batchmean")

    def forward(self, s_output: torch.Tensor, t_output: torch.Tensor, labels: torch.Tensor):
        # -------- hint_loss --------
        hint_losses = []
        grads = []
        t_feat_wsum: List[torch.Tensor] = []

        t_feat = (t_output[:, 1:] * self.t_hint_weight.view(1, -1, 1, 1)).mean(dim=1)
        t_feat_wsum.append(t_feat)
        t_feat_detached = t_feat.detach()

        for i in range(len(self.s_proj_head_for_hint)):
            s_feat = s_output[:, i]              # [B, T, D_s]
            s_proj = self.s_proj_head_for_hint[i](s_feat)                       # [B, T, D_t]

            loss = self._correlation_loss(t_feat_detached, s_proj)
            hint_losses.append(loss)

            grad = torch.autograd.grad(loss, s_proj, retain_graph=True, create_graph=True)[0]
            grads.append(grad)

        hint_weight = self.hint_dropout(self.hint_weight)
        hint_loss = (torch.stack(hint_losses) * hint_weight.detach()).sum()

        # 4) proxy update
        eta = 0.1
        s_last_feat_prime = s_output[:, -1]
        for i, g in enumerate(grads):
            s_last_feat_prime = s_last_feat_prime - hint_weight[i] * g.detach() * eta

        # -------- L1 + Cosine similarity term --------
        l1_loss = 0.0
        cos_loss = 0.0
        t_w_map: List[torch.Tensor] = []

        # learn from teacher last layer
        s_proj = self.s_proj_head_for_t_last(s_last_feat_prime)
        t_feat = t_output[:, -1]
        l1_loss += self.l1(s_proj, t_feat)
        cos_loss += self.log_sigmoid(self.cos_sim(t_feat, s_proj))

        # learn from teacher middle layer
        for (start, end), proj_head, weight in zip(self.segments, self.s_proj_head_for_t_seg, self.t_weight):
            t_w_map.append(F.softmax(weight, dim=0))
            w = F.softmax(self.logit_dropout(weight), dim=0)
            s_proj = proj_head(s_last_feat_prime)
            t_feat = t_output[:, start:end]
            t_feat = torch.einsum("l,bltd->btd", w, t_feat)
            t_feat_detached = t_feat.detach()
            t_feat_wsum.append(t_feat)

            l1_loss += self.l1(s_proj, t_feat_detached)
            cos_loss += self.log_sigmoid(self.cos_sim(s_proj, t_feat_detached))

        cos_loss = -cos_loss.sum(dim=1).mean()
        t_w_map = torch.cat(t_w_map, dim=0).unsqueeze(0)


        # -------- teacher w learning --------
        tsv_loss = 0.0
        for classifier, feat in zip(self.teacher_classifier, t_feat_wsum):
            tsv_loss += classifier(feat, labels)

        return (
            l1_loss,
            cos_loss,
            tsv_loss,
            t_w_map,
            hint_loss,
            self.hint_weight.unsqueeze(0)       
        )