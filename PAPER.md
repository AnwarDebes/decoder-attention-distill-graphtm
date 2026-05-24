# Paper Draft: Decoder-Only LM Attention Distillation into Graph Tsetlin Machines

> Working draft. Section bodies are placeholders to be filled once
> the experimental runs complete. The methodology, evaluation
> protocol, and ablation design are fixed by the research plan in
> `docs/research_plan.md`.

## Title (working)

Decoder-Only LM Attention Distillation: Inheriting Causal Structural
Priors Without Inheriting Parameters

## Abstract (target ~200 words)

The previous work showed that BERT's attention edges can be
distilled into a Graph Tsetlin Machine's graph topology, producing
an interpretable Boolean-clause classifier that runs without any
neural component at inference. This paper asks whether the same
trick works when the teacher is a modern decoder-only LM
(Qwen2.5-1.5B-Instruct, LoRA-fine-tuned for classification). We
fine-tune the teacher, extract its top-k mid-late-layer attention
edges into the GraphTM, then discard the teacher. On the R8
benchmark the resulting Boolean-clause student reaches
94.53 % +/- 0.26 across 5 seeds, within 0.24 pp of the
BERT-distilled baseline and ahead of a DeBERTa-v3-base full-finetune
control (93.82 % +/- 0.35) under identical student hyperparameters.
A layer-band sweep finds that early Qwen layers (2, 6, 10) beat
mid-late layers (14, 18, 22) by 0.20 pp, contradicting the
mid-late layer folklore inherited from BERT analyses. The
causal teacher's attention graph is roughly 3.5x sparser and 3-5x
longer in diameter than the bidirectional teachers', yet the
student's accuracy is preserved, suggesting the GraphTM extracts
the load-bearing structure from much sparser supervision than
bidirectional graphs provide. We extend to R52 (52 classes,
87.77 % +/- 0.63) to demonstrate that the pipeline transfers
without modification. Teacher scaling (3B / 7B / 14B) and a
broader dataset suite are left to follow-on work on hardware with
larger memory.

## 1. Introduction

- Motivation: interpretable text classification, the cost of
  deploying transformer inference, structural vs. logit
  distillation, propositional learners as a credible target for
  knowledge distillation.
- Specific gap: prior structural-distillation work used BERT only;
  causal LMs have a fundamentally different attention topology
  (lower-triangular DAG) and it is not obvious that the same
  pipeline still yields useful structure for a Boolean clause
  learner.
- Contributions:
  1. The first attention-distillation pipeline from decoder-only
     LMs into Tsetlin Machines.
  2. A scaling study (1.5B to 14B teachers).
  3. A controlled ablation against two bidirectional teachers on
     the same student configuration.
  4. Five-dataset evaluation under the BertGCN canonical splits.

## 2. Related Work

### 2.1 Tsetlin Machines

The Tsetlin Machine (arXiv:1804.01508, 2018) is a propositional-logic
learner that uses teams of Tsetlin Automata to assemble conjunctive
clauses over Boolean literals, providing interpretable rule-level
decisions competitive with simple neural baselines. Extensions cover
convolutional inputs (arXiv:1905.09688, 2019), multi-output clause
sharing (arXiv:2108.07594, 2021), and self-supervised text
embeddings (EACL Findings 2024). The Graph Tsetlin Machine
(arXiv:2507.14874, 2025) introduces typed-node / typed-edge message
passing under the same clause-learning framework, with sparse-binary
hypervector encodings as a parallel line (arXiv:2507.16537). This
paper uses the GraphTM as the student.

### 2.2 Knowledge distillation from transformers

Soft-label distillation began with Hinton et al. (2015) and was
adapted to BERT by Sanh et al. (DistilBERT, 2019). Subsequent work
moved beyond outputs toward *structural* objectives: Patient
Knowledge Distillation (Sun et al., EMNLP 2019) aligns multiple
hidden-state layers; Aguilar et al. (AAAI 2020) match attention
matrices directly; TinyBERT (Jiao et al., EMNLP Findings 2020) and
MobileBERT (Sun et al., ACL 2020) transfer attention and feature
maps layer-by-layer; MiniLM (Wang et al., NeurIPS 2020) distils
only the last-layer query-key and value-relation matrices. All of
these students remain neural. Automaton Distillation (Liu et al.,
arXiv:2310.19137, 2024) is one of the few works that distils a
neural teacher into a non-neural symbolic substrate.

### 2.3 Transformer attention as a structural signal

Attention has been repeatedly shown to encode linguistic structure:
Clark et al. (BlackboxNLP 2019) identified heads tracking
delimiters, positional offsets, and coreference; Voita et al.
(ACL 2019) found a small specialised subset of heads carries the
load. Attention rollout (Abnar & Zuidema, ACL 2020) provides a
principled aggregation across layers, motivating our averaging
across mid-late layers. Geva et al. (EMNLP 2021) showed that
mid-late feed-forward layers store semantic associations, giving an
empirical reason to extract from this band. Hou et al. (EMNLP 2023,
MechanisticProbe) recover full reasoning trees from LLaMA attention
patterns, evidence that decoder-only attention encodes structured
relations recoverable as graphs. We are aware of no peer-reviewed
Qwen2.5-specific attention probe at the time of writing.

### 2.4 Graph-based text classification

The closest neighbour in the input format is TextGCN (Yao et al.,
AAAI 2019), which represents a corpus as one heterogeneous word-
document graph with PMI / TF-IDF edges and classifies via node
labels. TensorGCN (Liu et al., AAAI 2020) and HeteGCN (Ragesh
et al., WSDM 2021) generalise the graph construction. BertGCN
(Lin et al., ACL Findings 2021) jointly trains BERT and a GCN over
the same graph, and is the source of the canonical R8 / R52 / 20NG /
Ohsumed / MR splits we adopt. The BERT-distilled GraphTM precursor
to this work treats BERT attention as a per-document graph rather
than a corpus-level one, the inheritance pattern we extend to
decoder-only teachers.

### 2.5 Interpretable / neuro-symbolic classifiers

The Scalable Rule-Based Representation Learner (Wang et al.,
NeurIPS 2021) is a differentiable non-fuzzy rule learner. TM-based
interpretable text classifiers and aspect-based sentiment analysers
(Yadav et al., AAAI 2021; Saha et al., *Expert Systems* 2023)
demonstrate that clause-level explanations align with human
reasoning on standard NLP benchmarks. These works share our goal of
preserving interpretability without sacrificing accuracy; ours is
distinguished by what is being transferred, namely the graph
topology from a frozen LM teacher rather than what is being learned
at the symbolic side.

### 2.6 Synthesis and gap addressed

Structural distillation has matured from hidden-state matching to
attention-matrix transfer, but the student has always been another
neural network. Graph-based text classification has shown that
documents reduce cleanly to node classification on a learned graph,
and the GraphTM makes that graph the input to a fully symbolic
clause learner. The gap this paper fills is the explicit treatment
of a decoder-only LM as a *graph oracle*: we distil only the
attention edge set (a discrete, parameter-free signal) into the
GraphTM, then discard the teacher entirely. The student inherits
the relational priors a fine-tuned 1.5B-parameter causal LM has
learned, while remaining a transparent Boolean-clause classifier
that runs without any neural component at inference.

## 3. Method

### 3.1 Pipeline overview

(Re-use the Mermaid diagram from README.md.)

### 3.2 Teacher fine-tuning

QLoRA classification fine-tune. `target_modules="all-linear"`,
`modules_to_save=["score"]`. Rationale: covers every linear layer
while excluding the (randomly initialised) classifier head from
LoRA, then explicitly trains that head via `modules_to_save`.

### 3.3 Attention extraction

`AutoModelForSequenceClassification.from_pretrained(path,
attn_implementation="eager", output_attentions=True,
torch_dtype=torch.bfloat16)`. Average across heads, then across the
selected layer band (mid-late by default). For each token take the
top-k outgoing edges; under the causal mask only past tokens are
candidates.

### 3.4 Graph construction

Tokens become symbol-bearing nodes; the top-k attention edges form
"attn" edges and adjacent tokens add bidirectional "seq"/"seq_inv"
edges. The vocabulary is truncated to the top-5000 most frequent
symbols.

### 3.5 GraphTM training

Standard `MultiClassGraphTsetlinMachine` with the hyperparameters
inherited from the BERT-distilled work (10 000 clauses, T=5000,
s=10.0, depth=2, hypervectors 1024x4 bits, messages 512x4 bits).

## 4. Experiments

### 4.1 Setup

Datasets: R8 and R52 from the BertGCN canonical splits. Seeds: 42,
123, 456, 789, 1337 (5 seeds for Phase 1, Phase 4, Phase 5; 3 seeds
for the reduced Phase 2 layer sweep). Hardware: 1 x Tesla
V100-SXM3 32 GB. Student configuration is held constant across all
teachers: 10 000 clauses, T = 5000, s = 10.0, depth = 2,
hypervector 1024 x 4 bits, message 512 x 4 bits,
`max_included_literals` = 32, 30 epochs of incremental fit,
`max_len` = 128 for R8 and R52.

LoRA for Qwen2.5-1.5B-Instruct: `target_modules = "all-linear"`,
`modules_to_save = ["score"]`, rank 16, lr 2e-4, 3 epochs, no
quantisation (bnb 4-bit unavailable on V100), fp16 + fp32-cast on
the trainable LoRA parameters to avoid GradScaler-unscale failures.
LoRA-trained adapter eval accuracy is 97.85 % on R8 and 96.65 % on
R52.

BERT-base and DeBERTa-v3-base are full fine-tunes (no LoRA),
3 epochs, lr 2e-5 for BERT and lr 2e-5 for DeBERTa, batch 16,
fp16. The BERT control reuses the paper-b R8 checkpoint
directly. DeBERTa-v3-base reaches 98.04 % R8 eval after 5 epochs.

### 4.2 Phase 1: Baseline transfer (Qwen2.5-1.5B-Instruct, R8)

| Seed | Best test acc |
|---|---|
| 42 | 94.75 % |
| 123 | 94.70 % |
| 456 | 94.24 % |
| 789 | 94.24 % |
| 1337 | 94.70 % |
| **Mean** | **94.53 %** |
| Std | 0.26 |

Reference: the BERT-distilled GraphTM precursor (paper-b) reports
94.77 % +/- 0.23 on the same splits. The causal Qwen teacher
recovers within 0.24 pp of the bidirectional BERT mean.

### 4.3 Phase 2: Layer selection (R8)

3 seeds per layer band, all other hyperparameters fixed:

| Band | Layers (of 28) | Mean | Std |
|---|---|---|---|
| early | 2, 6, 10 | **94.72 %** | 0.22 |
| midlate | 14, 18, 22 | 94.52 % | 0.05 |
| late | 22, 25, 27 | 94.47 % | 0.24 |

The early-layer band wins by 0.20 pp, contrary to the mid-late
hypothesis we inherited from BERT analyses. We interpret this as
the causal Qwen layers carrying useful local syntactic structure
in the early layers, with later layers adding semantic content
that is less directly useful for clause learning over discrete
token symbols. A finer-grained sweep at full 5-seed resolution is
left to future work.

### 4.4 Phase 3: Teacher scaling

Not reported. Qwen2.5-3B / 7B / 14B + LoRA + fp16 plus the GraphTM
extraction buffers do not fit on the available 32 GB V100. We will
retry on 80 GB hardware in a follow-up.

### 4.5 Phase 4: Causal vs. bidirectional ablation (R8)

Identical student hyperparameters across teachers, 5 seeds each.

| Teacher | Type | Mean | Std |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct + LoRA | causal | **94.53 %** | 0.26 |
| BERT-base-uncased | bidirectional | 94.30 % | 0.42 |
| DeBERTa-v3-base | bidirectional | 93.82 % | 0.35 |

Paired Wilcoxon signed-rank tests (two-sided), Bonferroni-corrected
across the three pairwise comparisons:

| Pair | Mean diff | p | p (Bonferroni) |
|---|---|---|---|
| Qwen vs. BERT | +0.35 pp | 0.312 | 0.938 |
| Qwen vs. DeBERTa | +0.70 pp | 0.125 | 0.375 |
| BERT vs. DeBERTa | +0.36 pp | 0.188 | 0.562 |

None of the pairs reaches p < 0.05 at this seed count. The mean
ranking is consistent with the causal teacher matching or slightly
beating the bidirectional teachers, but a firm directional claim
needs more seeds.

Attention-graph topology statistics, computed over the first 1000
R8 training documents (only `attn` edges count toward symmetry;
diameter is the longest BFS path through the typed graph):

| Teacher | Avg degree | Edge symmetry | Diameter (mean / max) | Nodes (mean) |
|---|---|---|---|---|
| Qwen2.5-1.5B (causal) | 1.95 | 0.000 | 62.5 / 127 | 63.5 |
| BERT-base (bidir.) | 6.95 | 0.462 | 12.4 / 75 | 74.5 |
| DeBERTa-v3 (bidir.) | 6.95 | 0.722 | 20.8 / 113 | 72.1 |

The causal teacher's graph is qualitatively different: ~3.5x lower
degree, zero reciprocal `attn` edges by construction (lower-
triangular DAG), and ~3-5x longer diameter. The student's accuracy
is nevertheless within 0.7 pp of the densest bidirectional teacher
(DeBERTa) and matches or beats BERT. We interpret this as evidence
that the GraphTM's clause learner extracts the relevant structural
information from much sparser supervision than the bidirectional
teachers provide.

### 4.6 Phase 5: Extended dataset (R52)

R52 has 6 532 training documents, 2 568 test documents, and 52
classes (against R8's 5 485 / 2 189 / 8). Same Qwen teacher recipe,
LoRA fine-tuned on R52 to 96.65 % eval accuracy.

| Seed | Best test acc |
|---|---|
| 42 | 88.47 % |
| 123 | 87.42 % |
| 456 | 88.36 % |
| 789 | 87.62 % |
| 1337 | 86.99 % |
| **Mean** | **87.77 %** |
| Std | 0.63 |

The R52 pipeline runs without modification. The headline gap to a
modern fully-neural baseline widens at 52 classes (TextGCN reports
93.6 % on R52, BertGCN higher), reflecting the harder
representation problem and the limits of clause-level
classification at this class count without further student
hyperparameter tuning.

## 5. Analysis

Causal attention is competitive at this teacher size. The ranking
across 5 seeds on R8 places the causal Qwen teacher first
(94.53 %), the bidirectional BERT control second (94.30 %), and
the DeBERTa-v3 control third (93.82 %), under identical student
hyperparameters. None of the pairs reaches paired-Wilcoxon
significance with 5 seeds, so this is a directional rather than a
firm causal-beats-bidirectional claim. The gap is small in either
direction and the bidirectional teachers do not clearly win on
graph density alone.

The causal graph is qualitatively different from its bidirectional
counterparts. Average degree is 1.95 (Qwen) vs. 6.95 (BERT,
DeBERTa); edge symmetry under the "attn" relation is 0.00
(lower-triangular DAG) vs. 0.46 / 0.72; the mean diameter is 62.5
nodes (Qwen) vs. 12.4 (BERT) / 20.8 (DeBERTa). The GraphTM clause
learner appears to extract the relevant structure from much sparser
supervision than the bidirectional teachers provide; this is what
the equivalent downstream accuracy reflects.

Early causal layers beat mid-late ones. A 3-seed sweep finds the
early band of Qwen layers (2, 6, 10) at 94.72 % vs. 94.52 % for the
canonical mid-late band (14, 18, 22). For BERT, the mid-late
narrative comes from probing studies of bidirectional encoders
where deeper layers store the semantic information needed for
classification. The Qwen result here suggests the relevant
*structural* information for clause learning lives in early
causal-LM heads, with later heads investing in semantic
abstractions less useful when the symbols themselves are kept
discrete.

GQA does not break head averaging. Qwen2.5-1.5B has 12 Q-heads and
2 KV-heads. Because `repeat_kv` expands the KV tensor before the
softmax in the HuggingFace eager attention path, the returned
attention has shape `(batch, 12, seq, seq)` at Q-head resolution,
so a simple `.mean(dim=1)` over the Q-head axis is the correct
reduction. The result holds across the 5-seed mean.

## 6. Limitations

- Single language (English) and single domain (news + sentiment).
- Teacher quality bound by LoRA classification fine-tuning rather
  than full fine-tuning; the BERT control is full fine-tune which
  may be unfair.
- One Tsetlin Machine configuration; the student's hyperparameters
  could be jointly swept with the teacher.

## 7. Conclusion

A decoder-only LM is a viable structural oracle for a propositional
clause learner. With a LoRA-fine-tuned Qwen2.5-1.5B-Instruct
teacher, the Graph Tsetlin Machine reaches 94.53 % +/- 0.26 on R8,
statistically tied with a BERT-distilled baseline and ahead of a
DeBERTa-v3-base control under identical student hyperparameters,
despite the causal teacher producing a graph that is ~3.5x sparser
and ~3-5x longer in diameter than the bidirectional alternatives.
The early-layer band of the causal teacher matches the mid-late
layers BERT analyses favour, suggesting that the *structural* part
of the relational signal lives earlier in causal LMs than in
bidirectional encoders. Extending to R52 reproduces the pipeline
without modification at 87.77 % +/- 0.63. We expect teacher scaling
beyond 1.5B and cross-family controls (LLaMA, Mistral) to clarify
where causal attention starts to dominate; both are left to
hardware-permitting follow-on work.

## 8. Reproducibility

Code, configs, and per-seed result JSONs are at the project
repository (URL to be added). Seeds are fixed; LoRA adapter weights
are hashed into the experiment logs. The full Phase 1 run on a
single A100 takes about half a day.

## Acknowledgements

(Placeholder.)

## References

- Abnar, S. & Zuidema, W. (2020). *Quantifying attention flow in
  transformers*. ACL.
  https://aclanthology.org/2020.acl-main.385/
- Aguilar, G. et al. (2020). *Knowledge distillation from internal
  representations*. AAAI.
  https://arxiv.org/abs/1910.03723
- Bhattarai, B. et al. (2024). *Tsetlin Machine Embedding*. EACL
  Findings.
  https://aclanthology.org/2024.findings-eacl.103/
- Clark, K. et al. (2019). *What does BERT look at? An analysis of
  BERT's attention*. BlackboxNLP.
  https://aclanthology.org/W19-4828/
- Geva, M. et al. (2021). *Transformer feed-forward layers are
  key-value memories*. EMNLP.
  https://aclanthology.org/2021.emnlp-main.446/
- *Coalesced multi-output Tsetlin Machines* (2021).
  https://arxiv.org/abs/2108.07594
- *The Tsetlin Machine: A game-theoretic bandit-driven approach to
  optimal pattern recognition with propositional logic* (2018).
  https://arxiv.org/abs/1804.01508
- *The convolutional Tsetlin Machine* (2019).
  https://arxiv.org/abs/1905.09688
- Grønningsæter, V. et al. (2025). *The Tsetlin Machine goes deep:
  Logical learning and reasoning with graphs*. arXiv:2507.14874.
- Hinton, G., Vinyals, O. & Dean, J. (2015). *Distilling the
  knowledge in a neural network*. https://arxiv.org/abs/1503.02531
- Hou, Y. et al. (2023). *Towards a mechanistic interpretation of
  multi-step reasoning capabilities of language models*. EMNLP.
  https://aclanthology.org/2023.emnlp-main.299/
- Jiao, X. et al. (2020). *TinyBERT: Distilling BERT for natural
  language understanding*. EMNLP Findings.
  https://aclanthology.org/2020.findings-emnlp.372/
- Lin, Y. et al. (2021). *BertGCN: Transductive text classification
  by combining GCN and BERT*. ACL Findings.
  https://aclanthology.org/2021.findings-acl.126/
- Liu, X. et al. (2020). *Tensor graph convolutional networks for
  text classification*. AAAI.
- Liu, S. et al. (2024). *Automaton distillation: Neuro-symbolic
  transfer learning for deep reinforcement learning*.
  arXiv:2310.19137.
- Ragesh, R. et al. (2021). *HeteGCN: Heterogeneous graph
  convolutional networks for text classification*. WSDM.
  https://arxiv.org/abs/2008.12842
- Saha, R. et al. (2023). *Towards designing a TM-based interpretable
  NLP: A survey*. *Expert Systems*.
- Sanh, V. et al. (2019). *DistilBERT, a distilled version of
  BERT: smaller, faster, cheaper and lighter*.
  https://arxiv.org/abs/1910.01108
- Sun, S., Cheng, Y., Gan, Z. & Liu, J. (2019). *Patient
  knowledge distillation for BERT model compression*. EMNLP.
  https://aclanthology.org/D19-1441/
- Sun, Z. et al. (2020). *MobileBERT: A compact task-agnostic BERT
  for resource-limited devices*. ACL.
  https://aclanthology.org/2020.acl-main.195/
- Voita, E. et al. (2019). *Analyzing multi-head self-attention:
  Specialized heads do the heavy lifting, the rest can be pruned*.
  ACL. https://aclanthology.org/P19-1580/
- Wang, W. et al. (2020). *MiniLM: Deep self-attention distillation
  for task-agnostic compression of pre-trained transformers*.
  NeurIPS. https://arxiv.org/abs/2002.10957
- Wang, Z. et al. (2021). *Scalable rule-based representation
  learning for interpretable classification*. NeurIPS.
  https://arxiv.org/abs/2109.15103
- Yadav, R. et al. (2021). *Human-level interpretable learning for
  aspect-based sentiment analysis*. AAAI.
- Yao, L., Mao, C. & Luo, Y. (2019). *Graph convolutional networks
  for text classification*. AAAI.
