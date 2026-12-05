"""Writes tiny random encoders and what transformers computes with them, for
tests/tiny_encoders.rs. Each folder holds a 2-layer checkpoint, its
tokenizer.json and expected.json.

    python make.py   # in this folder, with torch, transformers 4.57 and tokenizers

The tokenizers split on whitespace over a word-level vocabulary, with the
special tokens and templates of the real model family, so both sides see the
same token ids. Every batch mixes lengths, so padding and attention masks are
exercised, and `long` is 16 texts of about 70 tokens: over 1,000 tokens in
one batch, where the encoder changes path.
"""
import json
import os
import random

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (BertConfig, BertForSequenceClassification,
                          BertForTokenClassification, BertModel,
                          DistilBertConfig, DistilBertForSequenceClassification,
                          DistilBertForTokenClassification, DistilBertModel,
                          MPNetConfig, MPNetModel, RobertaConfig,
                          RobertaForSequenceClassification, RobertaModel,
                          XLMRobertaConfig, XLMRobertaModel)

WORDS = [f"w{i}" for i in range(200)]
random.seed(0)
SHORT = ["w1 w2 w3", "w10 w20 w30 w40 w50 w60 w70", "w199", "w5 w6 w7 w8 w9"]
LONG = [" ".join(random.choice(WORDS) for _ in range(random.randint(60, 75)))
        for _ in range(16)]
PAIRS = [("w1 w2 w3", "w4 w5 w6 w7"), ("w100", "w101 w102"),
         ("w7 w8 w9 w10 w11 w12", "w13")]

BERT_SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
ROBERTA_SPECIAL = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
SIZE = dict(hidden=64, layers=2, heads=4, ffn=128)


def tokenizer(style):
    special = BERT_SPECIAL if style == "bert" else ROBERTA_SPECIAL
    vocab = {t: i for i, t in enumerate(special + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token=special[1] if style == "bert" else "<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if style == "bert":
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    else:
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
            special_tokens=[("<s>", 0), ("</s>", 2)])
    for t in special:
        tok.add_special_tokens([t])
    return tok, len(vocab)


def batch(tok, texts, pad_id):
    enc = [tok.encode(*t) if isinstance(t, tuple) else tok.encode(t) for t in texts]
    n = max(len(e.ids) for e in enc)
    ids = torch.full((len(enc), n), pad_id)
    mask = torch.zeros((len(enc), n), dtype=torch.long)
    types = torch.zeros((len(enc), n), dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, :len(e.ids)] = torch.tensor(e.ids)
        mask[i, :len(e.ids)] = 1
        types[i, :len(e.ids)] = torch.tensor(e.type_ids)
    return enc, ids, mask, types


def randomize(model):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("LayerNorm.weight") or name.endswith("layer_norm.weight"):
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.2)
    return model.eval()


def run(model, tok, texts, pad_id, style):
    enc, ids, mask, types = batch(tok, texts, pad_id)
    kw = dict(input_ids=ids, attention_mask=mask)
    if style == "bert" and not isinstance(model, (DistilBertModel, DistilBertForSequenceClassification,
                                                   DistilBertForTokenClassification)):
        kw["token_type_ids"] = types
    with torch.no_grad():
        out = model(**kw)
    return enc, mask, out


def encoder_expected(model, tok, pad_id, style):
    exp = {}
    for key, texts in [("short", SHORT), ("long", LONG)]:
        enc, mask, out = run(model, tok, texts, pad_id, style)
        h = out.last_hidden_state
        m = mask.unsqueeze(-1).float()
        exp[key] = {
            "texts": texts,
            "ids": [e.ids for e in enc],
            # each text's own tokens only, padding left out; in the long batch
            # the first and last texts, which keeps the file small
            "hidden": {i: r(h[i, :len(e.ids)]) for i, e in enumerate(enc)
                       if key == "short" or i in (0, len(enc) - 1)},
            "mean": r((h * m).sum(1) / m.sum(1)),
            "cls": r(h[:, 0]),
        }
    return exp


def r(t):
    """A tensor as nested lists, rounded to 6 decimals."""
    return torch.round(t, decimals=6).tolist()


def save(folder, model, tok, expected):
    os.makedirs(folder, exist_ok=True)
    model.save_pretrained(folder, safe_serialization=True)
    tok.save(os.path.join(folder, "tokenizer.json"))
    with open(os.path.join(folder, "expected.json"), "w") as f:
        json.dump(expected, f)


def bert_config(cls, vocab, **kw):
    return cls(vocab_size=vocab, hidden_size=SIZE["hidden"], num_hidden_layers=SIZE["layers"],
               num_attention_heads=SIZE["heads"], intermediate_size=SIZE["ffn"],
               max_position_embeddings=130, **kw)


def main():
    bert_tok, bert_vocab = tokenizer("bert")
    rob_tok, rob_vocab = tokenizer("roberta")

    # Sentence encoders: every hidden state, mean and CLS pooling.
    encoders = {
        "bert": (BertModel(bert_config(BertConfig, bert_vocab, pad_token_id=0)), bert_tok, 0, "bert"),
        "roberta": (RobertaModel(bert_config(RobertaConfig, rob_vocab, pad_token_id=1,
                                             bos_token_id=0, eos_token_id=2)), rob_tok, 1, "roberta"),
        "xlm-roberta": (XLMRobertaModel(bert_config(XLMRobertaConfig, rob_vocab, pad_token_id=1,
                                                    bos_token_id=0, eos_token_id=2)), rob_tok, 1, "roberta"),
        "distilbert": (DistilBertModel(DistilBertConfig(
            vocab_size=bert_vocab, dim=SIZE["hidden"], n_layers=SIZE["layers"], n_heads=SIZE["heads"],
            hidden_dim=SIZE["ffn"], max_position_embeddings=130, pad_token_id=0)), bert_tok, 0, "bert"),
        "mpnet": (MPNetModel(MPNetConfig(
            vocab_size=rob_vocab, hidden_size=SIZE["hidden"], num_hidden_layers=SIZE["layers"],
            num_attention_heads=SIZE["heads"], intermediate_size=SIZE["ffn"],
            max_position_embeddings=130, pad_token_id=1, bos_token_id=0, eos_token_id=2)),
            rob_tok, 1, "roberta"),
    }
    for name, (model, tok, pad, style) in encoders.items():
        model = randomize(model)
        save(name, model, tok, encoder_expected(model, tok, pad, style))

    def head_expected(model, tok, pad, style, inputs):
        exp = {}
        for key, texts in inputs:
            enc, mask, out = run(model, tok, texts, pad, style)
            exp[key] = {"texts": texts, "ids": [e.ids for e in enc], "logits": r(out.logits)}
        return exp

    labels3 = {0: "contradiction", 1: "entailment", 2: "neutral"}
    heads = {
        "cross-encoder": (BertForSequenceClassification(bert_config(
            BertConfig, bert_vocab, pad_token_id=0, num_labels=1)), bert_tok, 0, "bert",
            [("pairs", PAIRS)]),
        "roberta-classifier": (RobertaForSequenceClassification(bert_config(
            RobertaConfig, rob_vocab, pad_token_id=1, bos_token_id=0, eos_token_id=2,
            id2label=labels3, label2id={v: k for k, v in labels3.items()})), rob_tok, 1, "roberta",
            [("short", SHORT), ("long", LONG), ("pairs", PAIRS)]),
        "distilbert-classifier": (DistilBertForSequenceClassification(DistilBertConfig(
            vocab_size=bert_vocab, dim=SIZE["hidden"], n_layers=SIZE["layers"], n_heads=SIZE["heads"],
            hidden_dim=SIZE["ffn"], max_position_embeddings=130, pad_token_id=0,
            id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1})),
            bert_tok, 0, "bert", [("short", SHORT), ("long", LONG)]),
    }
    for name, (model, tok, pad, style, inputs) in heads.items():
        model = randomize(model)
        save(name, model, tok, head_expected(model, tok, pad, style, inputs))

    ner = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG"}
    token_heads = {
        "bert-ner": BertForTokenClassification(bert_config(
            BertConfig, bert_vocab, pad_token_id=0, id2label=ner,
            label2id={v: k for k, v in ner.items()})),
        "distilbert-ner": DistilBertForTokenClassification(DistilBertConfig(
            vocab_size=bert_vocab, dim=SIZE["hidden"], n_layers=SIZE["layers"], n_heads=SIZE["heads"],
            hidden_dim=SIZE["ffn"], max_position_embeddings=130, pad_token_id=0, id2label=ner,
            label2id={v: k for k, v in ner.items()})),
    }
    for name, model in token_heads.items():
        model = randomize(model)
        exp = {}
        for key, texts in [("short", SHORT), ("long", LONG)]:
            enc, mask, out = run(model, bert_tok, texts, 0, "bert")
            probs = out.logits.softmax(-1)
            rows = []
            for i, e in enumerate(enc):
                # the text's tokens, special tokens left out
                keep = [j for j, s in enumerate(e.special_tokens_mask) if not s]
                rows.append([{"token": e.tokens[j], "label": ner[int(probs[i, j].argmax())],
                              "score": round(float(probs[i, j].max()), 6)} for j in keep])
            exp[key] = {"texts": texts, "tokens": rows}
        save(name, model, bert_tok, exp)


if __name__ == "__main__":
    main()
