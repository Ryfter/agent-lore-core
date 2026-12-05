"""Fine-tune a local judge on `agent-lore distill dataset` output with Unsloth (QLoRA), then export a GGUF.

Run with a Python that has Unsloth and a transformers new enough for the base model (Gemma 4's
`gemma4_unified` needs > 5.5; a separate venv keeps Unsloth Studio's own untouched):

    python scripts/distill_train.py --data <data dir>/distill --out <data dir>/distill/run1

The result is <out>/gguf/*.gguf, to import into LM Studio (`lms import`) and score with `eval-sweep` on the
gold set like any other judge. The weights are trained on private transcripts: never publish them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with train.jsonl and val.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="unsloth/gemma-4-12b-it")
    ap.add_argument("--max-seq", type=int, default=6144)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early (a smoke test); -1 runs every epoch")
    ap.add_argument("--quant", default="q4_k_m", help="GGUF quantization; \"none\" skips the export")
    # Where the chat template starts each turn (Gemma 4 shown); change them with --model.
    ap.add_argument("--user-marker", default="<|turn>user\n")
    ap.add_argument("--model-marker", default="<|turn>model\n")
    args = ap.parse_args()

    from unsloth import FastModel  # imported first so Unsloth can patch transformers
    from unsloth.chat_templates import train_on_responses_only
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastModel.from_pretrained(args.model, max_seq_length=args.max_seq, load_in_4bit=True,
                                                 full_finetuning=False)
    model = FastModel.get_peft_model(model, r=args.rank, lora_alpha=args.rank, lora_dropout=0.0,
                                     finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True,
                                     use_gradient_checkpointing="unsloth", random_state=11)
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def render(batch):
        return {"text": [text_tokenizer.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}

    files = {"train": str(args.data / "train.jsonl"), "validation": str(args.data / "val.jsonl")}
    data = load_dataset("json", data_files=files).map(render, batched=True, remove_columns=["messages"])
    # Windows longer than max_seq are dropped rather than cut: a cut window would lose the answer.
    data = data.filter(lambda row: len(text_tokenizer(row["text"]).input_ids) <= args.max_seq)

    trainer = SFTTrainer(
        model=model, tokenizer=text_tokenizer, train_dataset=data["train"], eval_dataset=data["validation"],
        args=SFTConfig(dataset_text_field="text", max_length=args.max_seq, per_device_train_batch_size=1,
                       gradient_accumulation_steps=8, num_train_epochs=args.epochs, max_steps=args.max_steps,
                       learning_rate=args.lr,
                       warmup_ratio=0.05, lr_scheduler_type="cosine", logging_steps=5, eval_strategy="epoch",
                       save_strategy="epoch", output_dir=str(args.out / "checkpoints"), optim="adamw_8bit",
                       weight_decay=0.01, seed=11, report_to="none"),
    )
    # Learn only the JSON answer, not to reproduce the excerpt.
    trainer = train_on_responses_only(trainer, instruction_part=args.user_marker, response_part=args.model_marker)
    stats = trainer.train()
    metrics = trainer.evaluate()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train-metrics.json").write_text(json.dumps({"train": stats.metrics, "eval": metrics}, indent=1))
    model.save_pretrained(str(args.out / "lora"))
    text_tokenizer.save_pretrained(str(args.out / "lora"))
    if args.quant and args.quant != "none":
        model.save_pretrained_gguf(str(args.out / "gguf"), tokenizer, quantization_method=args.quant)


if __name__ == "__main__":
    main()
