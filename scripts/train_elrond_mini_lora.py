#!/usr/bin/env python3
"""
QLoRA SFT (r=32, alpha=64) + LoRA merge + optional dual-path abliteration hook
for LiquidAI/LFM2.5-2.6B (Elrond-mini-test-llm).
Supports Unsloth when installed, with automatic fallback to PEFT + TRL.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "in_proj",
    "w1",
    "w2",
    "w3",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_jsonl_texts(path: Path, tokenizer) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj["messages"]
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
            else:
                text = "".join(
                    f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                    for m in msgs
                )
            rows.append({"text": text})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description="QLoRA SFT + merge + abliteration hook for LiquidAI/LFM2.5-2.6B"
    )
    ap.add_argument("--model", default="LiquidAI/LFM2.5-2.6B")
    ap.add_argument("--dataset", default="./data/elrond_mini/elrond_mini_sft.jsonl")
    ap.add_argument("--output", default="./build/elrond-mini-merged")
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--abliterate", action="store_true", help="Run scripts/abliterate_lfm2_5.py after merge")
    ap.add_argument("--abliterate-alpha", type=float, default=0.9)
    ap.add_argument("--abliterate-output", default="./build/elrond-mini-fp16")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    use_unsloth = False
    try:
        from unsloth import FastLanguageModel

        use_unsloth = True
    except ImportError:
        pass

    if use_unsloth:
        print(f"Loading {args.model} via Unsloth (4-bit QLoRA, r={args.r}, alpha={args.alpha})...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_seq_len,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            bias="none",
            use_gradient_checkpointing="unsloth",
        )
    else:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"Loading {args.model} via PEFT + BitsAndBytes (4-bit QLoRA, r={args.r}, alpha={args.alpha})...")
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = load_jsonl_texts(Path(args.dataset), tokenizer)
    train_ds = Dataset.from_list(records)

    sft_cfg = SFTConfig(
        output_dir=f"{args.output}_ckpt",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        logging_steps=5,
        save_strategy="no",
        max_length=args.max_seq_len,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=sft_cfg,
    )
    trainer.train()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Merging LoRA adapters -> {out_dir}...")
    if use_unsloth:
        model.save_pretrained_merged(str(out_dir), tokenizer, save_method="merged_16bit")
    else:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(out_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(out_dir))

    if args.abliterate:
        abliterate_script = Path(__file__).resolve().parent / "abliterate_lfm2_5.py"
        print(f"Running dual-path abliteration via {abliterate_script}...")
        subprocess.run(
            [
                sys.executable,
                str(abliterate_script),
                "--model",
                str(out_dir),
                "--output",
                args.abliterate_output,
                "--alpha",
                str(args.abliterate_alpha),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
