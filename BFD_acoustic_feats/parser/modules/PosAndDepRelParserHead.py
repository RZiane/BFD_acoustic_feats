import torch
from torch import Tensor
from torch.nn import Linear, Module, ReLU

from ..utils.ud_dataset import SequencePredictionBatch_T
from .BertForDepRelOutput import BertForDeprelBatchOutput
from .FixedClassDeepBiAffineClassifier import FixedClassDeepBiAffineClassifier


class PosAndDeprelParserHead(Module):
    """Parsing head with optional prosodic feature injection.

    Architecture (when n_prosodic > 0):
        LLM hidden states  (B, T, hidden_size)
            ⊕ prosodic features projected to hidden_size and broadcast per token
        → Linear projection → d_model
        → biaffine arc + deprel scorers
        → POS / feats / lemma linear classifiers (on raw LLM states)

    When n_prosodic == 0 the prosodic projection is absent and the head is
    identical to the original BertForDeprel head.
    """

    def __init__(
        self,
        n_uposs: int,
        n_deprels: int,
        n_feats: int,
        n_lemma_scripts: int,
        n_xposs: int,
        llm_output_size: int,
        n_prosodic: int = 0,
    ):
        super().__init__()
        self.n_prosodic = n_prosodic

        # Prosodic projection: scalar features → same size as LLM hidden state,
        # so they can be added directly (residual-style injection).
        if n_prosodic > 0:
            self.prosodic_proj = Linear(n_prosodic, llm_output_size)
            self.prosodic_act = ReLU()

        # Combined representation size after optional prosodic injection
        combined_size = llm_output_size

        # Arc and label
        self.down_dim = combined_size // 4
        self.down_projection = Linear(combined_size, self.down_dim)
        self.arc = FixedClassDeepBiAffineClassifier(
            self.down_dim, self.down_dim, self.down_dim, 1
        )
        self.deprel = FixedClassDeepBiAffineClassifier(
            self.down_dim, self.down_dim, self.down_dim, n_deprels
        )

        # Label POS (applied on raw LLM states, without prosodic injection,
        # so they remain purely text-based classifiers)
        self.uposs_ffn = Linear(llm_output_size, n_uposs)
        self.xposs_ffn = Linear(llm_output_size, n_xposs)
        self.feats_ffn = Linear(llm_output_size, n_feats)
        self.lemma_scripts_ffn = Linear(llm_output_size, n_lemma_scripts)

    def forward(
        self, x: Tensor, batch: SequencePredictionBatch_T
    ) -> BertForDeprelBatchOutput:
        # POS / feats / lemma classifiers use pure LLM representations
        uposs = self.uposs_ffn(x)
        xposs = self.xposs_ffn(x)
        feats = self.feats_ffn(x)
        lemma_scripts = self.lemma_scripts_ffn(x)

        if self.n_prosodic > 0:
            x = self._inject_prosodic(x, batch)

        down = self.down_projection(x)
        arc_scores = self.arc(down, down)
        deprel_scores = self.deprel(down, down)
        heads = arc_scores.squeeze(3)
        deprels = deprel_scores.permute(0, 3, 2, 1)

        return BertForDeprelBatchOutput(
            uposs=uposs,
            xposs=xposs,
            feats=feats,
            lemma_scripts=lemma_scripts,
            deprels=deprels,
            heads=heads,
            tok_starts_word=batch.tok_starts_word,
            idx_converter=batch.idx_converter,
        )

    def _inject_prosodic(self, x: Tensor, batch: SequencePredictionBatch_T) -> Tensor:
        """Add the prosodic signal to each word-initial subword token.

        x: (B, T, hidden_size) — token-level LLM representations
        batch.prosodic_features: (B, W, n_prosodic) — word-level prosodic vectors
        batch.tok_starts_word: (B, T) bool — True for the first subword of each word

        We project the prosodic vectors to hidden_size, then scatter-add them
        into the token positions that start a word. Non-word-initial positions
        receive no prosodic signal, which is correct because the head prediction
        already uses only word-initial representations.
        """
        pros = batch.prosodic_features  # (B, W, n_prosodic)
        proj = self.prosodic_act(self.prosodic_proj(pros))  # (B, W, hidden_size)

        # Build a (B, T, hidden_size) zero tensor and scatter the projected
        # word-level vectors into the word-initial token positions.
        B, T, H = x.shape
        delta = torch.zeros_like(x)

        tok_starts = batch.tok_starts_word.to(x.device)  # (B, T) bool

        for b in range(B):
            word_positions = tok_starts[b].nonzero(as_tuple=True)[0]  # (W,)
            n_words = min(word_positions.shape[0], proj.shape[1])
            delta[b, word_positions[:n_words]] = proj[b, :n_words]

        return x + delta
